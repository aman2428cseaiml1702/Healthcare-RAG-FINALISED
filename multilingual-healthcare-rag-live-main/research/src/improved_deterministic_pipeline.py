"""
Improved Deterministic Pipeline:
  MiniLM Semantic Domain Gate (tau=0.35)
  -> Hybrid Retrieval (BM25 + Multilingual E5-Small RRF, top-10 deduplicated)
  -> Multilingual Cross-Encoder Reranking (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
  -> Declarative Hypothesis Normalization + mDeBERTa-v3 NLI
  -> HealthVer-Fit Medical Stance Calibrator + Reranker-Weighted Multi-Passage Aggregation
"""

import pickle
import sys
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON, unicode_tokens
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.e5_retrieval import MultilingualE5Retriever
from research.src.diagnose_and_fix_stance import extract_stance_features, question_to_declarative

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def aggregate_calibrated_evidence(
    cal_probs: np.ndarray,
    classes: List[str],
    rerank_scores: List[float],
    tau_cal: float = 0.40,
    conflict_th: float = 0.36,
) -> Dict:
    """
    Aggregates calibrated per-passage probabilities [Refuted, Supported, Uncertain]
    weighted by softmax of cross-encoder reranker logits.
    """
    if len(cal_probs) == 0:
        return {"verdict": "Uncertain", "confidence": 0.0}

    w = softmax(np.array(rerank_scores, dtype=np.float64))
    avg_p = np.sum(w[:, None] * cal_probs, axis=0)
    idx_map = {c: i for i, c in enumerate(classes)}
    p_sup = float(avg_p[idx_map["Supported"]])
    p_ref = float(avg_p[idx_map["Refuted"]])
    p_unc = float(avg_p[idx_map["Uncertain"]])

    if p_sup >= conflict_th and p_ref >= conflict_th:
        return {"verdict": "Uncertain", "confidence": round(max(p_sup, p_ref), 4), "p_sup": p_sup, "p_ref": p_ref, "p_unc": p_unc}

    if p_sup >= p_ref and p_sup >= p_unc and p_sup >= tau_cal:
        return {"verdict": "Supported", "confidence": round(p_sup, 4), "p_sup": p_sup, "p_ref": p_ref, "p_unc": p_unc}
    if p_ref >= p_sup and p_ref >= p_unc and p_ref >= tau_cal:
        return {"verdict": "Refuted", "confidence": round(p_ref, 4), "p_sup": p_sup, "p_ref": p_ref, "p_unc": p_unc}
    return {"verdict": "Uncertain", "confidence": round(p_unc, 4), "p_sup": p_sup, "p_ref": p_ref, "p_unc": p_unc}


def eval_m(yt: List[str], yp: List[str]) -> Dict:
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)
    return {"accuracy": round(float(acc), 4), "balanced_accuracy": round(float(bal), 4), "macro_f1": round(float(mf1), 4), "weighted_f1": round(float(wf1), 4)}


def main():
    exp_df = pd.read_csv(DATA_PROC / "expanded_verified_corpus.csv", dtype=str, keep_default_na=False)
    exp_embs = np.load(DATA_PROC / "expanded_e5_small_embeddings.npy").astype(np.float32)
    minilm_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_df = s300[s300["split"] == "validation"].reset_index(drop=True)

    corpus_texts = exp_df["evidence_text"].tolist()
    exp_records = exp_df.to_dict("records")

    print("[1/3] Loading BM25, MiniLM Gate, E5-Small, CrossEncoder, mDeBERTa & Calibrator...", flush=True)
    bm25 = BM25Okapi([unicode_tokens(t) for t in corpus_texts], k1=1.5, b=0.75)
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(minilm_embs.shape[1])
    idx_minilm.add(minilm_embs)

    e5 = MultilingualE5Retriever(corpus_texts, cache_path=DATA_PROC / "expanded_e5_small_embeddings.npy", local_files_only=True)
    reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", max_length=256, local_files_only=True)
    nli = MultilingualTransformerNLI(local_files_only=True)
    with open(OUT_RES / "medical_stance_calibrator.pkl", "rb") as f:
        cal_clf = pickle.load(f)

    print("[2/3] Running Hybrid RRF + CrossEncoder Reranking on Validation (N=151)...", flush=True)
    val_candidates = []
    nli_pairs_p, nli_pairs_h = [], []
    nli_keys = []

    for row in val_df.itertuples(index=False):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text
        q_br = bridge_multilingual_concepts(q_raw)
        q_decl = question_to_declarative(q_br)

        qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        dm, _ = idx_minilm.search(qm, 1)
        is_h = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)

        if not is_h:
            val_candidates.append((gt, False, q_raw, q_decl, []))
            continue

        # Hybrid RRF: top-15 BM25 + top-15 E5-Small, deduplicated -> top-10 -> CrossEncoder -> top-5
        b_sc = bm25.get_scores(unicode_tokens(q_br))
        b_top = np.argsort(-b_sc, kind="stable")[:15]
        qe = e5.encode_queries([q_br])
        de, ie = e5.search(qe[0], 15)

        rrf = {}
        for r, ib in enumerate(b_top, 1):
            if b_sc[ib] > 0:
                rrf[int(ib)] = rrf.get(int(ib), 0.0) + 1.0 / (60.0 + r)
        for r, id_e in enumerate(ie[0], 1):
            rrf[int(id_e)] = rrf.get(int(id_e), 0.0) + 1.0 / (60.0 + r)

        seen_txt = set()
        dedup_cands = []
        for idx_doc, r_val in sorted(rrf.items(), key=lambda x: -x[1]):
            ev_txt = exp_records[idx_doc]["evidence_text"]
            key_t = ev_txt[:150].lower().strip()
            if key_t not in seen_txt:
                seen_txt.add(key_t)
                dedup_cands.append(dict(exp_records[idx_doc], rrf_score=r_val))
            if len(dedup_cands) >= 10:
                break

        ce_scores = reranker.predict([(q_br, c["evidence_text"][:450]) for c in dedup_cands], batch_size=10, show_progress_bar=False)
        for c, cs in zip(dedup_cands, ce_scores):
            c["rerank_score"] = float(cs)
        dedup_cands.sort(key=lambda x: -x["rerank_score"])
        top5 = dedup_cands[:5]

        for c in top5:
            k = (c["evidence_text"][:220], q_decl)
            if k not in nli_keys:
                nli_keys.append(k)
                nli_pairs_p.append(c["evidence_text"])
                nli_pairs_h.append(q_decl)
        val_candidates.append((gt, True, q_raw, q_decl, top5))

    print(f"  Scoring {len(nli_pairs_p)} unique reranked pairs with mDeBERTa...", flush=True)
    nli_out = nli.predict_batch(nli_pairs_p, nli_pairs_h, batch_size=8)
    nli_map = dict(zip(nli_keys, nli_out))

    print("[3/3] Tuning top-k (3 vs 5) and tau_cal on Validation (N=151)...", flush=True)
    classes = list(cal_clf.classes_)
    best_cfg, best_f1 = None, -1.0
    sweep = []
    for top_k in (3, 5):
        for tau_cal in (0.34, 0.38, 0.42, 0.46):
            yt, yp = [], []
            for gt, is_h, q_raw, q_decl, top5 in val_candidates:
                yt.append(gt)
                if not is_h:
                    yp.append("Non-Health")
                else:
                    sub = top5[:top_k]
                    feats = [extract_stance_features(nli_map[(c["evidence_text"][:220], q_decl)], q_raw, c["evidence_text"]) for c in sub]
                    cprobs = cal_clf.predict_proba(np.array(feats))
                    agg = aggregate_calibrated_evidence(cprobs, classes, [c["rerank_score"] for c in sub], tau_cal=tau_cal)
                    yp.append(agg["verdict"])
            m = eval_m(yt, yp)
            sweep.append({"top_k": top_k, "tau_cal": tau_cal, **m})
            if m["macro_f1"] > best_f1:
                best_f1 = m["macro_f1"]
                best_cfg = {"top_k": top_k, "tau_cal": tau_cal, **m}

    df_sw = pd.DataFrame(sweep).sort_values(["macro_f1", "accuracy"], ascending=False)
    df_sw.to_csv(OUT_RES / "improved_deterministic_val_sweep.csv", index=False)
    print(df_sw.to_string(index=False))
    print("BEST VALIDATION CONFIG:", best_cfg)


if __name__ == "__main__":
    main()
