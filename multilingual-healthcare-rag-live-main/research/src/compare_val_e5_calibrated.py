"""
Quick Validation Check (N=151): Pure E5-Small (Expanded Corpus) + Declarative + HealthVer Calibrator
"""

import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.e5_retrieval import MultilingualE5Retriever
from research.src.diagnose_and_fix_stance import extract_stance_features, question_to_declarative
from research.src.improved_deterministic_pipeline import aggregate_calibrated_evidence
from research.src.optimize_pipeline_validation import aggregate_optimized

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT_RES = ROOT / "research_outputs" / "results"


def main():
    exp_df = pd.read_csv(DATA_PROC / "expanded_verified_corpus.csv", dtype=str, keep_default_na=False)
    minilm_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_df = s300[s300["split"] == "validation"].reset_index(drop=True)

    corpus_texts = exp_df["evidence_text"].tolist()
    exp_records = exp_df.to_dict("records")

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(minilm_embs.shape[1])
    idx_minilm.add(minilm_embs)
    e5 = MultilingualE5Retriever(corpus_texts, cache_path=DATA_PROC / "expanded_e5_small_embeddings.npy", local_files_only=True)
    nli = MultilingualTransformerNLI(local_files_only=True)
    with open(OUT_RES / "medical_stance_calibrator.pkl", "rb") as f:
        cal_clf = pickle.load(f)

    nli_pairs_p, nli_pairs_h, nli_keys = [], [], []
    val_recs = []
    for row in val_df.itertuples(index=False):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text
        q_br = bridge_multilingual_concepts(q_raw)
        q_decl = question_to_declarative(q_br)

        qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        dm, _ = idx_minilm.search(qm, 1)
        is_h = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)
        if not is_h:
            val_recs.append((gt, False, q_raw, q_decl, []))
            continue
        qe = e5.encode_queries([q_br])
        de, ie = e5.search(qe[0], 3)
        top3 = [dict(exp_records[idx], similarity_score=float(s)) for idx, s in zip(ie[0][:3], de[0][:3])]
        for c in top3:
            k = (c["evidence_text"][:220], q_decl)
            if k not in nli_keys:
                nli_keys.append(k)
                nli_pairs_p.append(c["evidence_text"])
                nli_pairs_h.append(q_decl)
        val_recs.append((gt, True, q_raw, q_decl, top3))

    nli_out = nli.predict_batch(nli_pairs_p, nli_pairs_h, batch_size=8)
    nli_map = dict(zip(nli_keys, nli_out))
    classes = list(cal_clf.classes_)

    # 1. E5 + Declarative + HealthVer Calibrator
    for tau_cal in (0.38, 0.42, 0.46):
        yt, yp = [], []
        for gt, is_h, q_raw, q_decl, top3 in val_recs:
            yt.append(gt)
            if not is_h:
                yp.append("Non-Health")
            else:
                feats = [extract_stance_features(nli_map[(c["evidence_text"][:220], q_decl)], q_raw, c["evidence_text"]) for c in top3]
                cprobs = cal_clf.predict_proba(np.array(feats))
                agg = aggregate_calibrated_evidence(cprobs, classes, [c["similarity_score"] * 10.0 for c in top3], tau_cal=tau_cal)
                yp.append(agg["verdict"])
        labels = sorted(set(yt) | set(yp))
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
        print(f"E5-Expanded + Decl + Calibrator (tau={tau_cal}): acc={accuracy_score(yt, yp):.4f}, bal={balanced_accuracy_score(yt, yp):.4f}, macro_f1={mf1:.4f}")

    # 2. E5 + Declarative + max_decisive
    yt, yp = [], []
    for gt, is_h, q_raw, q_decl, top3 in val_recs:
        yt.append(gt)
        if not is_h:
            yp.append("Non-Health")
        else:
            probs = [nli_map[(c["evidence_text"][:220], q_decl)] for c in top3]
            agg = aggregate_optimized(probs, [c["similarity_score"] for c in top3], mode="max_decisive", tau_dec=0.35, margin=0.05)
            yp.append(agg["verdict"])
    labels = sorted(set(yt) | set(yp))
    _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    print(f"E5-Expanded + Decl + max_decisive: acc={accuracy_score(yt, yp):.4f}, bal={balanced_accuracy_score(yt, yp):.4f}, macro_f1={mf1:.4f}")


if __name__ == "__main__":
    main()
