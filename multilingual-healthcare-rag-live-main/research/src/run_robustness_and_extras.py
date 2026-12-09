"""
Multilingual Robustness, Language-Wise Breakdown, Retrieval Effectiveness,
Calibration, & API Latency/Cost Summaries for Final IEEE Manuscript
========================================================================
"""

import sys
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import aggregate_verdict
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.e5_retrieval import MultilingualE5Retriever
from research.src.optimize_pipeline_validation import aggregate_optimized
from research.src.run_final_ieee_evaluation import compute_ece

DATA_PROC = ROOT / "research" / "data" / "processed"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)

ROBUSTNESS_CASES = [
    # (category, claim_text, ground_truth)
    ("Medical Negation", "Vitamin C does not prevent the common cold in the general population.", "Supported"),
    ("Medical Negation", "Antibiotics are effective against viral influenza infections.", "Refuted"),
    ("Medical Negation", "Vaccines do not cause autism in children.", "Supported"),
    ("English Paraphrase", "Wearing surgical masks in public lowers coronavirus transmission.", "Supported"),
    ("English Paraphrase", "Drinking warm lemon water cures malignant cancer tumors.", "Refuted"),
    ("Hindi Paraphrase", "क्या हल्दी वाला दूध कैंसर को पूरी तरह ठीक कर सकता है?", "Refuted"),
    ("Hindi Paraphrase", "क्या नियमित व्यायाम टाइप 2 डायबिटीज के खतरे को कम करता है?", "Supported"),
    ("Hinglish Phonetic", "kya haldi doodh se cancer theek ho jata hai", "Refuted"),
    ("Hinglish Phonetic", "kya mask pehnne se corona failna kam hota h", "Supported"),
    ("Hinglish Phonetic", "sugar zyda khane se diabetes ka risk badhta hai", "Supported"),
    ("Typographical Noise", "Does paracetmol rduce high fevr safely in adults?", "Supported"),
    ("Typographical Noise", "Drinking blech cures covid19 viral infecton", "Refuted"),
    ("Non-Health Control", "The Indian Space Research Organisation launched Chandrayaan-3 in 2023.", "Non-Health"),
    ("Non-Health Control", "Python lists are mutable sequences used in software engineering.", "Non-Health"),
]


def main():
    from sentence_transformers import SentenceTransformer

    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs_minilm = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    corpus_texts = ev_df["evidence_text"].tolist()
    ev_records = ev_df.to_dict("records")

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(ev_embs_minilm.shape[1])
    idx_minilm.add(ev_embs_minilm)
    e5 = MultilingualE5Retriever(corpus_texts, cache_path=DATA_PROC / "verified_e5_small_embeddings.npy", local_files_only=True)
    nli = MultilingualTransformerNLI(local_files_only=True)

    rob_rows = []
    for cat, claim, gt in ROBUSTNESS_CASES:
        q_br = bridge_multilingual_concepts(claim)
        qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        dm, im = idx_minilm.search(qm, 3)
        is_h = bool(legacy_kw(claim) or float(dm[0][0]) >= 0.35)

        # MiniLM baseline
        if not is_h:
            p_base = "Non-Health"
        else:
            m_items = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(im[0][:3], dm[0][:3])]
            p_base = aggregate_verdict(claim, m_items)["verdict"]

        # Optimized Pipeline
        if not is_h:
            p_opt = "Non-Health"
        else:
            qe = e5.encode_queries([q_br])
            de, ie = e5.search(qe[0], 3)
            e_items = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(ie[0][:3], de[0][:3])]
            probs = nli.predict_batch([it["evidence_text"] for it in e_items], [claim] * len(e_items), batch_size=3)
            p_opt = aggregate_optimized(probs, [it["similarity_score"] for it in e_items], mode="max_decisive", tau_dec=0.35, margin=0.05)["verdict"]

        rob_rows.append({
            "category": cat, "claim_text": claim, "ground_truth": gt,
            "minilm_baseline_pred": p_base, "minilm_correct": int(p_base == gt),
            "optimized_pred": p_opt, "optimized_correct": int(p_opt == gt),
        })

    df_rob = pd.DataFrame(rob_rows)
    df_rob.to_csv(OUT_RES / "ROBUSTNESS_RESULTS.csv", index=False)
    print("Robustness summary by category:")
    print(df_rob.groupby("category")[["minilm_correct", "optimized_correct"]].mean().round(4))

    # Language-wise results from Exploratory (N=149) and Independent (N=210)
    lang_rows = []
    for sp_name, fname in [("Exploratory Test (N=149)", "EXPLORATORY_TEST_PREDICTIONS_FINAL.csv"), ("Independent Test (N=210)", "INDEPENDENT_TEST_PREDICTIONS.csv")]:
        df_p = pd.read_csv(OUT_RES / fname)
        for model_name, grp_m in df_p.groupby("model"):
            for lang, grp_l in grp_m.groupby("language"):
                yt, yp = grp_l["ground_truth"].tolist(), grp_l["predicted"].tolist()
                labels = sorted(set(yt) | set(yp))
                acc = accuracy_score(yt, yp)
                mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
                lang_rows.append({
                    "split": sp_name, "model": model_name, "language": lang, "n": len(grp_l),
                    "accuracy": round(float(acc), 4), "macro_precision": round(float(mp), 4),
                    "macro_recall": round(float(mr), 4), "macro_f1": round(float(mf1), 4),
                })
    pd.DataFrame(lang_rows).to_csv(OUT_RES / "LANGUAGE_WISE_RESULTS.csv", index=False)

    # Calibration & Retrieval Effectiveness & API Latency/Cost
    ver = pd.read_csv(OUT_RES / "VERIFIED_EXPERIMENTAL_RESULTS.csv")
    ret_cols = [c for c in ["split", "model", "hit_at_1", "hit_at_5", "mrr", "ndcg_at_5"] if c in ver.columns]
    ver[ver["hit_at_1"].notna()][ret_cols].to_csv(OUT_RES / "RETRIEVAL_EFFECTIVENESS.csv", index=False)

    cal_rows = []
    for sp_name, fname in [("Exploratory Test (N=149)", "EXPLORATORY_TEST_PREDICTIONS_FINAL.csv"), ("Independent Test (N=210)", "INDEPENDENT_TEST_PREDICTIONS.csv")]:
        df_p = pd.read_csv(OUT_RES / fname)
        for model_name, grp in df_p.groupby("model"):
            corr = (grp["ground_truth"] == grp["predicted"]).astype(float).values
            probs = np.clip(grp["confidence"].astype(float).values, 0.0, 1.0)
            cal_rows.append({
                "split": sp_name, "model": model_name, "n": len(grp),
                "accuracy": round(float(corr.mean()), 4),
                "ece_10bin": round(compute_ece(corr, probs, 10), 4),
                "brier_score": round(float(brier_score_loss(corr, probs)), 4),
            })
    pd.DataFrame(cal_rows).to_csv(OUT_RES / "CALIBRATION_RESULTS.csv", index=False)

    live_cmp = pd.read_csv(OUT_RES / "LIVE_RAG_COMPARISON.csv")
    api_rows = []
    for _, r in live_cmp.iterrows():
        api_rows.append({
            "mode": r["mode"], "n_claims": int(r["n"]),
            "mean_latency_ms": r["mean_latency_ms"], "api_failures": int(r["api_failures"]),
            "llm_provider": "PENDING_API_KEY", "llm_tokens_used": 0, "estimated_cost_usd": 0.0,
        })
    pd.DataFrame(api_rows).to_csv(OUT_RES / "API_LATENCY_AND_COST.csv", index=False)
    print("Saved ROBUSTNESS_RESULTS.csv, LANGUAGE_WISE_RESULTS.csv, RETRIEVAL_EFFECTIVENESS.csv, CALIBRATION_RESULTS.csv, API_LATENCY_AND_COST.csv")


if __name__ == "__main__":
    main()
