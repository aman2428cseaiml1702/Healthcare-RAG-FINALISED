"""
Direct Comparison: Original MiniLM Pipeline vs. Configuration B (Validation N=151)
=================================================================================
Evaluates Original MiniLM Retrieval + Rule Stance Engine under identical labels,
identical 151-claim validation split, and identical leakage controls against Config B
(already saved in research_outputs/step3_contextual_ai/raw_predictions.csv & model_comparison.csv).
"""

import sys
import time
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
from research.src.improved_preprocessing import preprocess_basic
from research.src.improved_stance_and_hybrid import LABELS_CANON, aggregate_verdict

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
STEP3_DIR = ROOT / "research_outputs" / "step3_contextual_ai"


def main():
    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    idx_m = faiss.IndexFlatIP(ev_embs.shape[1])
    idx_m.add(ev_embs)
    recs = ev_df.to_dict("records")

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_df = s300[s300["split"] == "validation"].reset_index(drop=True)

    yt, yp, langs, lats = [], [], [], []
    for row in val_df.itertuples(index=False):
        t0 = time.perf_counter()
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text
        q_prep = preprocess_basic(q_raw)
        qe = minilm.encode([q_prep], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        ds, di = idx_m.search(qe, 3)
        is_h = bool(legacy_kw(q_raw) or float(ds[0][0]) >= 0.35)
        if not is_h:
            pred = "Non-Health"
        else:
            items = [dict(recs[ix], similarity_score=float(sc)) for ix, sc in zip(di[0][:3], ds[0][:3])]
            pred = aggregate_verdict(q_raw, items)["verdict"]
        yt.append(gt); yp.append(pred); langs.append(row.language)
        lats.append((time.perf_counter() - t0) * 1000)

    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)

    print(f"Original MiniLM + Rule Stance (Val N={len(yt)}): acc={acc:.4f} | bal={bal:.4f} | macro_P={mp:.4f} | macro_R={mr:.4f} | macro_F1={mf1:.4f} | w_F1={wf1:.4f} | lat={np.mean(lats):.2f} ms")
    for lg in ("English", "Hindi", "Hinglish"):
        mask = [l == lg for l in langs]
        yt_l = [y for y, m in zip(yt, mask) if m]
        yp_l = [y for y, m in zip(yp, mask) if m]
        _, _, lf1, _ = precision_recall_fscore_support(yt_l, yp_l, average="macro", zero_division=0)
        print(f"  {lg} (N={len(yt_l)}): acc={accuracy_score(yt_l, yp_l):.4f}, macro_f1={lf1:.4f}")

    # Print Config B from Step 3 for direct side-by-side
    mc = pd.read_csv(STEP3_DIR / "model_comparison.csv")
    b_row = mc[(mc["configuration"].str.startswith("B.")) & (mc["n"] == 151)]
    print("\nConfig B (from Step 3):")
    print(b_row[["configuration", "n", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mean_latency_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
