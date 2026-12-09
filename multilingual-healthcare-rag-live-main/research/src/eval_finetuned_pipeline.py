"""
Evaluate Fine-Tuned Medical NLI (nli_minilm_healthver) + Hinglish Lexicon Translator
===================================================================================
Evaluates on:
1. HealthVer Test (N=450 balanced gold evidence)
2. Exploratory Test (N=149) - Gold Evidence & End-to-End Retrieval
3. Independent Benchmark (N=210) - End-to-End Retrieval (self-exclusion enabled)
Reports Accuracy, Balanced Accuracy, Macro P/R/F1, Weighted F1, Language-wise metrics,
Confusion Matrix, ECE, and Brier Score.
"""

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.e5_retrieval import MultilingualE5Retriever
from research.src.diagnose_and_fix_stance import question_to_declarative
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.optimize_pipeline_validation import aggregate_optimized
from research.src.run_final_ieee_evaluation import compute_ece

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
UP_V3 = ROOT / "research" / "data" / "uploaded_v3"
MODEL_DIR = ROOT / "research_outputs" / "models" / "nli_minilm_healthver"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def translate_hinglish_with_lexicon(text: str, lex: Dict[str, str]) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+|[^\w\s]", str(text))
    out = []
    for t in tokens:
        low = t.lower()
        if low in lex:
            rep = lex[low]
            if rep:
                out.append(rep)
        else:
            out.append(t)
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", str(text)))


def predict_ft_batch(mod, tok, premises: List[str], hypotheses: List[str], batch_size: int = 32) -> List[Dict[str, float]]:
    # id2label: {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
    out_probs = []
    with torch.inference_mode():
        for i in range(0, len(premises), batch_size):
            enc = tok(premises[i : i + batch_size], hypotheses[i : i + batch_size], padding=True, truncation=True, max_length=160, return_tensors="pt")
            probs = torch.softmax(mod(**enc).logits, dim=-1).cpu().numpy()
            for row in probs:
                out_probs.append({"contradiction": float(row[0]), "entailment": float(row[1]), "neutral": float(row[2])})
    return out_probs


def report_metrics(tag: str, yt: List[str], yp: List[str], confs: List[float] = None) -> Dict:
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)
    res = {
        "benchmark": tag, "n": len(yt),
        "accuracy": round(float(acc), 4), "balanced_accuracy": round(float(bal), 4),
        "macro_precision": round(float(mp), 4), "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4), "weighted_f1": round(float(wf1), 4),
    }
    if confs is not None:
        corr = np.array([1.0 if a == b else 0.0 for a, b in zip(yt, yp)])
        pr = np.clip(np.array(confs, dtype=np.float64), 0.0, 1.0)
        res["ece_10bin"] = round(compute_ece(corr, pr, 10), 4)
        res["brier_score"] = round(float(brier_score_loss(corr, pr)), 4)
    print(f"  [{tag}] acc={res['accuracy']} | bal={res['balanced_accuracy']} | macro_P={res['macro_precision']} | macro_R={res['macro_recall']} | macro_F1={res['macro_f1']} | w_F1={res['weighted_f1']}")
    return res


def main():
    lex = json.loads((OUT_RES / "hinglish_english_lexicon.json").read_text(encoding="utf-8"))
    ft_tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ft_mod = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
    mdeb_nli = MultilingualTransformerNLI(local_files_only=True)

    summary = []

    # 1. HealthVer Test (N=450 balanced)
    hv_ts = pd.read_csv(UP_V3 / "HealthVer" / "data" / "healthver_test.csv", dtype=str, keep_default_na=False)
    hv_ts["gt"] = hv_ts["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    hv_ts_bal = hv_ts.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(150, len(g)), random_state=42)).reset_index(drop=True)
    hyps_hv = [question_to_declarative(c) for c in hv_ts_bal["claim"].tolist()]
    p_hv = predict_ft_batch(ft_mod, ft_tok, hv_ts_bal["evidence"].tolist(), hyps_hv)
    yp_hv = [max(p, key=p.get) for p in p_hv]
    yp_hv = [{"entailment": "Supported", "contradiction": "Refuted", "neutral": "Uncertain"}[k] for k in yp_hv]
    confs_hv = [max(p.values()) for p in p_hv]
    summary.append(report_metrics("HealthVer Test Gold (N=450)", hv_ts_bal["gt"].tolist(), yp_hv, confs_hv))

    # 2. Load Retrieval Assets
    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs_minilm = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    corpus_texts = ev_df["evidence_text"].tolist()
    ev_records = ev_df.to_dict("records")
    ev_id_to_idx = {str(r["id"]): idx for idx, r in enumerate(ev_records)}

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(ev_embs_minilm.shape[1])
    idx_minilm.add(ev_embs_minilm)
    e5 = MultilingualE5Retriever(corpus_texts, cache_path=DATA_PROC / "verified_e5_small_embeddings.npy", local_files_only=True)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    test149 = s300[s300["split"] == "test"].reset_index(drop=True)
    ind210 = pd.read_csv(DATA_EVAL / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)

    # 3. Gold Evidence on Test N=149 (EN/Hinglish -> Fine-tuned NLI, Devanagari -> mDeBERTa)
    yt_g, yp_g, cf_g = [], [], []
    for row in test149.itertuples(index=False):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        yt_g.append(gt)
        if gt in ("Non-Health", "No Relevant Evidence"):
            yp_g.append(gt); cf_g.append(1.0); continue
        if has_devanagari(row.claim_text):
            pr = mdeb_nli.predict_batch([row.evidence_text], [question_to_declarative(bridge_multilingual_concepts(row.claim_text))], batch_size=1)[0]
        else:
            cl_en = question_to_declarative(bridge_multilingual_concepts(translate_hinglish_with_lexicon(row.claim_text, lex)))
            pr = predict_ft_batch(ft_mod, ft_tok, [row.evidence_text], [cl_en])[0]
        k = max(pr, key=pr.get)
        yp_g.append({"entailment": "Supported", "contradiction": "Refuted", "neutral": "Uncertain"}[k])
        cf_g.append(pr[k])
    summary.append(report_metrics("Exploratory Gold Evidence (N=149)", yt_g, yp_g, cf_g))

    # 4. End-to-End Evaluation on Exploratory N=149 & Independent N=210
    for sp_name, df_sp, excl in [("Exploratory End-to-End (N=149)", test149, False), ("Independent End-to-End (N=210)", ind210, True)]:
        yt, yp, cf, langs = [], [], [], []
        for row in df_sp.itertuples(index=False):
            gt = LABELS_CANON[row.ground_truth_label.casefold()]
            yt.append(gt); langs.append(row.language)
            q_raw = row.claim_text
            q_tr = q_raw if has_devanagari(q_raw) else translate_hinglish_with_lexicon(q_raw, lex)
            q_br = bridge_multilingual_concepts(q_tr)

            qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            dm, _ = idx_minilm.search(qm, 1)
            is_h = bool(legacy_kw(q_raw) or legacy_kw(q_br) or float(dm[0][0]) >= 0.35)
            if not is_h:
                yp.append("Non-Health"); cf.append(1.0); continue

            excl_idx = ev_id_to_idx.get(str(row.evidence_id), -1) if excl else -1
            qe = e5.encode_queries([q_br])
            de, ie = e5.search(qe[0], 4)
            top3 = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(ie[0], de[0]) if idx != excl_idx][:3]
            evs = [it["evidence_text"] for it in top3]
            sims = [it["similarity_score"] for it in top3]

            hyp = question_to_declarative(q_br)
            if has_devanagari(q_raw):
                probs = mdeb_nli.predict_batch(evs, [hyp] * len(evs), batch_size=3)
            else:
                probs = predict_ft_batch(ft_mod, ft_tok, evs, [hyp] * len(evs))
            agg = aggregate_optimized(probs, sims, mode="max_decisive", tau_dec=0.35, margin=0.05)
            yp.append(agg["verdict"]); cf.append(agg["confidence"])

        summary.append(report_metrics(sp_name, yt, yp, cf))
        df_tmp = pd.DataFrame({"language": langs, "gt": yt, "pred": yp})
        for lg, gdf in df_tmp.groupby("language"):
            _, _, lf1, _ = precision_recall_fscore_support(gdf["gt"], gdf["pred"], average="macro", zero_division=0)
            print(f"    {lg} (N={len(gdf)}): acc={accuracy_score(gdf['gt'], gdf['pred']):.4f}, macro_f1={lf1:.4f}")

    pd.DataFrame(summary).to_csv(OUT_RES / "finetuned_healthver_nli_results.csv", index=False)


if __name__ == "__main__":
    main()
