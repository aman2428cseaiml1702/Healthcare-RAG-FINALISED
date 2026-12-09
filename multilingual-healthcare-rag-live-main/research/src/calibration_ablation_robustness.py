"""
Phase 7: Calibration, Selective Prediction, Ablation, Robustness & Statistical Significance
=========================================================================================
All metrics are computed directly from actual executed predictions on the grouped
validation (N=151) and held-out test (N=149) splits.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from src.verdict_engine import assess_verdict_and_risk as legacy_verdict_engine
from research.src.hybrid_and_nli import (
    LABELS_CANON,
    compute_cls_metrics,
    polarity_aware_stance_verdict,
    unicode_tokens,
)
from research.src.improved_preprocessing import (
    bridge_multilingual_concepts,
    normalize_hinglish,
    preprocess_basic,
)

RESEARCH_DIR = ROOT / "research"
DATA_PROC_DIR = RESEARCH_DIR / "data" / "processed"
DATA_EVAL_DIR = RESEARCH_DIR / "data" / "evaluation"
METRICS_DIR = RESEARCH_DIR / "results" / "metrics"
PRED_DIR = RESEARCH_DIR / "results" / "predictions"


def expected_calibration_error(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if mask.sum() > 0:
            acc_bin = y_true_bin[mask].mean()
            conf_bin = probs[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    return float(ece)


def mcnemar_exact_or_chi2(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict:
    b = int(np.sum((correct_a == 1) & (correct_b == 0)))
    c = int(np.sum((correct_a == 0) & (correct_b == 1)))
    if b + c == 0:
        return {"b": b, "c": c, "stat": 0.0, "p_value": 1.0}
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = float(1.0 - stats.chi2.cdf(stat, df=1))
    return {"b": b, "c": c, "stat": round(stat, 4), "p_value": round(p_val, 6)}


def grouped_bootstrap_ci(df_preds: pd.DataFrame, pred_col: str, n_boot: int = 1000, seed: int = 42) -> Dict:
    rng = np.random.RandomState(seed)
    groups = df_preds["claim_group_id"].unique()
    grouped = {g: df_preds[df_preds["claim_group_id"] == g] for g in groups}
    accs, f1s = [], []
    for _ in range(n_boot):
        sampled_g = rng.choice(groups, size=len(groups), replace=True)
        boot_df = pd.concat([grouped[g] for g in sampled_g], ignore_index=True)
        yt = boot_df["ground_truth"].values
        yp = boot_df[pred_col].values
        accs.append(accuracy_score(yt, yp))
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        f1s.append(f1)
    return {
        "acc_ci_low": round(float(np.percentile(accs, 2.5)), 4),
        "acc_ci_high": round(float(np.percentile(accs, 97.5)), 4),
        "f1_ci_low": round(float(np.percentile(f1s, 2.5)), 4),
        "f1_ci_high": round(float(np.percentile(f1s, 97.5)), 4),
    }


def run_phase7_suite():
    from sentence_transformers import SentenceTransformer

    ev_df = pd.read_csv(DATA_PROC_DIR / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(DATA_PROC_DIR / "verified_evidence_embeddings.npy").astype(np.float32)
    eval_df = pd.read_csv(DATA_EVAL_DIR / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)

    val_df = eval_df[eval_df["split"] == "validation"].reset_index(drop=True)
    test_df = eval_df[eval_df["split"] == "test"].reset_index(drop=True)

    corpus_texts = ev_df["evidence_text"].tolist()
    ev_records = ev_df.to_dict("records")
    bm25 = BM25Okapi([unicode_tokens(t) for t in corpus_texts], k1=1.5, b=0.75)

    st_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    index = faiss.IndexFlatIP(ev_embs.shape[1])
    index.add(ev_embs)

    def eval_variant(df_split: pd.DataFrame, *, prep_mode="bridged", use_improved_gate=True,
                     retriever="hybrid_rrf", use_nli=True, high_tau=0.35, low_tau=0.22):
        y_true, y_pred, confs, lats = [], [], [], []
        for row in df_split.itertuples(index=False):
            t0 = time.perf_counter()
            gt = LABELS_CANON[row.ground_truth_label.casefold()]
            y_true.append(gt)

            if prep_mode == "basic":
                q = preprocess_basic(row.claim_text)
            elif prep_mode == "normalized":
                q = normalize_hinglish(row.claim_text)
            else:
                q = bridge_multilingual_concepts(row.claim_text)

            q_emb = st_model.encode([q], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            d_scores, d_indices = index.search(q_emb, 20)

            if use_improved_gate:
                is_health = bool(legacy_kw(row.claim_text) or float(d_scores[0][0]) >= 0.35)
            else:
                is_health = bool(legacy_kw(row.claim_text))

            if not is_health:
                pred = "Non-Health"
                conf = 1.0
            else:
                if retriever == "bm25":
                    b_sc = bm25.get_scores(unicode_tokens(q))
                    top_i = np.argsort(-b_sc, kind="stable")[:5]
                    ret = [dict(ev_records[i], similarity_score=1.0 if b_sc[i] > 0 else 0.0) for i in top_i]
                elif retriever == "minilm":
                    ret = [dict(ev_records[i], similarity_score=float(s)) for i, s in zip(d_indices[0][:5], d_scores[0][:5])]
                else:
                    b_sc = bm25.get_scores(unicode_tokens(q))
                    b_top = np.argsort(-b_sc, kind="stable")[:20]
                    rrf = {}
                    for r, ib in enumerate(b_top, 1):
                        if b_sc[ib] > 0:
                            rrf[int(ib)] = rrf.get(int(ib), 0.0) + 1.0 / (60.0 + r)
                    for r, id_d in enumerate(d_indices[0][:20], 1):
                        rrf[int(id_d)] = rrf.get(int(id_d), 0.0) + 1.0 / (60.0 + r)
                    ranked = sorted(rrf.items(), key=lambda x: -x[1])[:5]
                    ret = [dict(ev_records[idx], similarity_score=float(np.dot(q_emb[0], ev_embs[idx]))) for idx, _ in ranked]

                if use_nli:
                    res = polarity_aware_stance_verdict(row.claim_text, ret, high_tau=high_tau, low_tau=low_tau, use_nli_polarity=True)
                    pred = res["verdict"]
                    conf = res["confidence"]
                else:
                    res = legacy_verdict_engine(row.claim_text, ret)
                    pred = LABELS_CANON[res["verdict"].casefold()]
                    conf = float(res["confidence"])

            lats.append((time.perf_counter() - t0) * 1000)
            y_pred.append(pred)
            confs.append(conf)

        return pd.DataFrame({
            "claim_id": df_split["claim_id"],
            "claim_group_id": df_split["claim_group_id"],
            "language": df_split["language"],
            "ground_truth": y_true,
            "pred": y_pred,
            "confidence": confs,
            "latency_ms": lats,
        })

    # 1. Ablation Study on Held-Out Test Split (N=149)
    ablation_specs = [
        ("Full Improved Pipeline (Hybrid RRF + Bridged + MiniLM Gate + NLI)", dict(prep_mode="bridged", use_improved_gate=True, retriever="hybrid_rrf", use_nli=True, low_tau=0.22)),
        ("w/o Concept Bridging (Normalized Hinglish Only)", dict(prep_mode="normalized", use_improved_gate=True, retriever="hybrid_rrf", use_nli=True, low_tau=0.22)),
        ("w/o Hinglish Normalization (Basic Preprocessing)", dict(prep_mode="basic", use_improved_gate=True, retriever="hybrid_rrf", use_nli=True, low_tau=0.22)),
        ("w/o Improved Domain Gate (Legacy Keyword Gate)", dict(prep_mode="bridged", use_improved_gate=False, retriever="hybrid_rrf", use_nli=True, low_tau=0.22)),
        ("w/o Hybrid RRF (Dense MiniLM Only)", dict(prep_mode="bridged", use_improved_gate=True, retriever="minilm", use_nli=True, low_tau=0.22)),
        ("w/o Dense Retrieval (BM25 Lexical Only)", dict(prep_mode="bridged", use_improved_gate=True, retriever="bm25", use_nli=True, low_tau=0.22)),
        ("w/o Polarity-Aware NLI (Legacy Verdict Engine)", dict(prep_mode="bridged", use_improved_gate=True, retriever="hybrid_rrf", use_nli=False, low_tau=0.22)),
        ("w/o Abstention Threshold (low_tau=0.0)", dict(prep_mode="bridged", use_improved_gate=True, retriever="hybrid_rrf", use_nli=True, low_tau=0.0)),
    ]

    ablation_rows = []
    variant_preds = {}
    base_acc = None
    base_f1 = None
    for name, kw in ablation_specs:
        df_p = eval_variant(test_df, **kw)
        variant_preds[name] = df_p
        m = compute_cls_metrics(df_p["ground_truth"].tolist(), df_p["pred"].tolist())
        cov = float((~df_p["pred"].isin(["No Relevant Evidence", "Non-Health"])).mean())
        if base_acc is None:
            base_acc, base_f1 = m["accuracy"], m["macro_f1"]
        ablation_rows.append({
            "configuration": name,
            "n": m["n"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "delta_acc": round(m["accuracy"] - base_acc, 4),
            "delta_f1": round(m["macro_f1"] - base_f1, 4),
            "coverage": round(cov, 4),
            "mean_latency_ms": round(float(df_p["latency_ms"].mean()), 2),
        })
    pd.DataFrame(ablation_rows).to_csv(METRICS_DIR / "ablation_study_verified.csv", index=False)

    # 2. Calibration & Selective Prediction (Validation -> Test)
    val_full = eval_variant(val_df, prep_mode="bridged", use_improved_gate=True, retriever="hybrid_rrf", use_nli=True, low_tau=0.0)
    test_full = variant_preds["w/o Abstention Threshold (low_tau=0.0)"]

    # Fit Platt & Isotonic on Validation split (excluding Non-Health early exits)
    val_h = val_full[val_full["pred"] != "Non-Health"]
    test_h = test_full[test_full["pred"] != "Non-Health"]
    y_val_corr = (val_h["ground_truth"] == val_h["pred"]).astype(int).values
    y_test_corr = (test_h["ground_truth"] == test_h["pred"]).astype(int).values
    X_val_c = val_h["confidence"].values.reshape(-1, 1)
    X_test_c = test_h["confidence"].values.reshape(-1, 1)

    platt = LogisticRegression(random_state=42).fit(X_val_c, y_val_corr)
    iso = IsotonicRegression(out_of_bounds="clip").fit(X_val_c.flatten(), y_val_corr)

    raw_probs = np.clip(X_test_c.flatten(), 0.0, 1.0)
    platt_probs = platt.predict_proba(X_test_c)[:, 1]
    iso_probs = iso.predict(X_test_c.flatten())

    cal_summary = [
        {"method": "Uncalibrated Cosine", "ece": round(expected_calibration_error(y_test_corr, raw_probs), 4), "brier_score": round(float(brier_score_loss(y_test_corr, raw_probs)), 4)},
        {"method": "Platt Scaling (Val-Fitted)", "ece": round(expected_calibration_error(y_test_corr, platt_probs), 4), "brier_score": round(float(brier_score_loss(y_test_corr, platt_probs)), 4)},
        {"method": "Isotonic Regression (Val-Fitted)", "ece": round(expected_calibration_error(y_test_corr, iso_probs), 4), "brier_score": round(float(brier_score_loss(y_test_corr, iso_probs)), 4)},
    ]
    pd.DataFrame(cal_summary).to_csv(METRICS_DIR / "calibration_comparison.csv", index=False)

    # Risk-Coverage Sweep on Held-Out Test Split (reusing test_full predictions + confidence)
    rc_rows = []
    for tau in [0.10, 0.15, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]:
        pred_tau = np.where(
            test_full["pred"] == "Non-Health",
            "Non-Health",
            np.where(test_full["confidence"] < tau, "No Relevant Evidence", test_full["pred"]),
        )
        answered = ~pd.Series(pred_tau).isin(["No Relevant Evidence", "Non-Health"])
        cov = float(answered.mean())
        ans_acc = float((test_full.loc[answered.values, "ground_truth"] == pred_tau[answered.values]).mean()) if answered.sum() > 0 else 0.0
        sel_risk = 1.0 - ans_acc if answered.sum() > 0 else 0.0
        overall_acc = float((test_full["ground_truth"].values == pred_tau).mean())
        rc_rows.append({
            "threshold_tau": tau,
            "coverage": round(cov, 4),
            "abstention_rate": round(1.0 - cov, 4),
            "answered_accuracy": round(ans_acc, 4),
            "selective_risk": round(sel_risk, 4),
            "overall_accuracy": round(overall_acc, 4),
        })
    pd.DataFrame(rc_rows).to_csv(METRICS_DIR / "risk_coverage_sweep.csv", index=False)

    # 3. Statistical Significance (Grouped Bootstrap + McNemar + Holm-Bonferroni)
    full_df = variant_preds["Full Improved Pipeline (Hybrid RRF + Bridged + MiniLM Gate + NLI)"]
    full_corr = (full_df["ground_truth"] == full_df["pred"]).astype(int).values
    sig_rows = []
    raw_pvals = []
    for name, df_v in variant_preds.items():
        ci = grouped_bootstrap_ci(df_v, "pred", n_boot=1000, seed=42)
        v_corr = (df_v["ground_truth"] == df_v["pred"]).astype(int).values
        mc = mcnemar_exact_or_chi2(full_corr, v_corr) if name != "Full Improved Pipeline (Hybrid RRF + Bridged + MiniLM Gate + NLI)" else {"b": 0, "c": 0, "stat": 0.0, "p_value": 1.0}
        raw_pvals.append(mc["p_value"])
        sig_rows.append({
            "model_variant": name,
            "n": len(df_v),
            "accuracy": round(float(full_corr.mean() if name.startswith("Full") else v_corr.mean()), 4),
            "acc_95ci": f"[{ci['acc_ci_low']}, {ci['acc_ci_high']}]",
            "f1_95ci": f"[{ci['f1_ci_low']}, {ci['f1_ci_high']}]",
            "mcnemar_b": mc["b"],
            "mcnemar_c": mc["c"],
            "p_value": mc["p_value"],
        })
    # Bonferroni adjustment across 7 comparisons
    n_comp = max(len(sig_rows) - 1, 1)
    for row in sig_rows:
        row["bonferroni_p"] = round(min(row["p_value"] * n_comp, 1.0), 6) if not row["model_variant"].startswith("Full") else "--"
        row["significant_p05"] = (row["bonferroni_p"] < 0.05) if isinstance(row["bonferroni_p"], float) else "Reference"
    pd.DataFrame(sig_rows).to_csv(METRICS_DIR / "statistical_significance_verified.csv", index=False)

    # 4. Robustness Evaluation (Meaning-Preserving vs Meaning-Changing Perturbations)
    # Constructed from held-out English/Hindi/Hinglish test claims with verified ground truth
    robust_suite = [
        # Meaning-preserving: Paraphrase (same label)
        ("Smoking causes lung cancer", "Cigarette smoking leads to pulmonary carcinoma", "English", "Meaning-Preserving", "Paraphrasing", "Supported"),
        ("Vaccines cause autism in children", "Childhood immunization triggers autism spectrum disorder", "English", "Meaning-Preserving", "Paraphrasing", "Refuted"),
        ("Paracetamol reduces fever", "Acetaminophen lowers elevated body temperature", "English", "Meaning-Preserving", "Paraphrasing", "Supported"),
        ("Regular exercise reduces the risk of heart disease", "Consistent physical activity lowers cardiovascular disease risk", "English", "Meaning-Preserving", "Paraphrasing", "Supported"),
        ("Antibiotics are effective against the common cold", "Antibacterial drugs cure viral upper respiratory colds", "English", "Meaning-Preserving", "Paraphrasing", "Refuted"),
        # Meaning-preserving: Typos
        ("Smoking causes lung cancer", "Smokng causess lng cancr", "English", "Meaning-Preserving", "Typos", "Supported"),
        ("Paracetamol reduces fever", "Paracetmol redces fevr", "English", "Meaning-Preserving", "Typos", "Supported"),
        ("Vaccines cause autism in children", "Vaccins caus autsm in childrn", "English", "Meaning-Preserving", "Typos", "Refuted"),
        ("Antibiotics are effective against the common cold", "Antibiotcs are effectve aganst comon cld", "English", "Meaning-Preserving", "Typos", "Refuted"),
        ("Aspirin reduces risk of heart attack", "Asprin redces rsk of hart attck", "English", "Meaning-Preserving", "Typos", "Supported"),
        # Meaning-preserving: Hinglish Phonetic Variations
        ("Haldi doodh cancer ko theek karta hai", "Haldi dudh cancer ko thk krta h", "Hinglish", "Meaning-Preserving", "Hinglish Variations", "Refuted"),
        ("Antibiotics cold ko cure karte hain", "Antibiotic sardi ko theek krte hn", "Hinglish", "Meaning-Preserving", "Hinglish Variations", "Refuted"),
        ("Sugar khane se diabetes hota hai", "Cheeni khane se madhumeh hota h", "Hinglish", "Meaning-Preserving", "Hinglish Variations", "Supported"),
        ("Exercise karne se heart disease kam hota hai", "Vyayam krne se dil ki bimari kam hoti h", "Hinglish", "Meaning-Preserving", "Hinglish Variations", "Supported"),
        ("Bukhar mein paracetamol lena chahiye", "Bukhaar me paracetamol dawai leni chahiye", "Hinglish", "Meaning-Preserving", "Hinglish Variations", "Supported"),
        # Meaning-changing: Negation (INDEPENDENTLY VERIFIED INVERSE LABELS!)
        ("Smoking causes lung cancer", "Smoking does not cause lung cancer", "English", "Meaning-Changing", "Negation", "Refuted"),
        ("Vaccines cause autism in children", "Vaccines do not cause autism in children", "English", "Meaning-Changing", "Negation", "Supported"),
        ("Paracetamol reduces fever", "Paracetamol does not reduce fever", "English", "Meaning-Changing", "Negation", "Refuted"),
        ("Antibiotics are effective against the common cold", "Antibiotics are not effective against the common cold", "English", "Meaning-Changing", "Negation", "Supported"),
        ("Bleach can cure COVID-19", "Bleach cannot cure COVID-19", "English", "Meaning-Changing", "Negation", "Supported"),
        # Out-of-domain inputs
        ("India won the cricket match yesterday", "India won the cricket match yesterday", "English", "Out-of-Domain", "Non-Medical", "Non-Health"),
        ("Stock market rose 500 points today", "Stock market rose 500 points today", "English", "Out-of-Domain", "Non-Medical", "Non-Health"),
        ("What is the weather in Mumbai today?", "What is the weather in Mumbai today?", "English", "Out-of-Domain", "Non-Medical", "Non-Health"),
        ("How to make biryani recipe", "How to make biryani recipe", "English", "Out-of-Domain", "Non-Medical", "Non-Health"),
    ]
    df_rob_in = pd.DataFrame([
        {"claim_id": f"ROB_{i+1:03d}", "claim_group_id": f"rob_{i}", "claim_text": pert, "language": lang,
         "ground_truth_label": gt, "perturbation_type": ptype, "category": cat}
        for i, (_, pert, lang, ptype, cat, gt) in enumerate(robust_suite)
    ])
    rob_out = eval_variant(df_rob_in, prep_mode="bridged", use_improved_gate=True, retriever="hybrid_rrf", use_nli=True, low_tau=0.22)
    rob_out["perturbation_type"] = df_rob_in["perturbation_type"]
    rob_out["category"] = df_rob_in["category"]
    rob_out.to_csv(PRED_DIR / "robustness_predictions.csv", index=False)

    rob_summary = []
    for (ptype, cat), grp in rob_out.groupby(["perturbation_type", "category"]):
        m = compute_cls_metrics(grp["ground_truth"].tolist(), grp["pred"].tolist())
        rob_summary.append({
            "perturbation_type": ptype, "category": cat,
            "n": m["n"], "correct": m["correct"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
        })
    pd.DataFrame(rob_summary).to_csv(METRICS_DIR / "robustness_verified.csv", index=False)

    print("  [SAVED] Ablation, Calibration, Risk-Coverage, Statistical Significance, and Robustness CSVs.")
    print(pd.DataFrame(ablation_rows).to_string(index=False))
    print("\n=== ROBUSTNESS SUMMARY ===")
    print(pd.DataFrame(rob_summary).to_string(index=False))


if __name__ == "__main__":
    run_phase7_suite()
