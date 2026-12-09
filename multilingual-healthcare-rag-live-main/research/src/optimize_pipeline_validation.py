"""
Validation-Only Pipeline Optimization (Zero Test Leakage)
=========================================================
Investigates and optimizes on Validation (N=151) ONLY:
1. MiniLM semantic domain gate (tau=0.35) vs E5 gate
2. Top-k (k=1, 3, 5) retrieval with E5-Small (Original vs Bridged)
3. NLI aggregation:
   - weighted_avg (baseline)
   - max_decisive (top-k passage with highest retrieval-weighted max(p_ent, p_con))
   - neutral_calibrated (mitigates mDeBERTa neutral-prior bias on abstracts)
"""

import sys
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts, preprocess_basic
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.e5_retrieval import MultilingualE5Retriever

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def aggregate_optimized(
    evidence_probs: List[Dict[str, float]],
    retrieval_scores: List[float],
    mode: str = "neutral_calibrated",
    tau_dec: float = 0.25,
    margin: float = 0.08,
    conflict_th: float = 0.35,
    min_sim: float = 0.65,
) -> Dict:
    if not evidence_probs:
        return {"verdict": "No Relevant Evidence", "confidence": 0.0}
    if retrieval_scores and max(retrieval_scores) < min_sim:
        return {"verdict": "No Relevant Evidence", "confidence": float(max(retrieval_scores))}

    if mode == "weighted_avg":
        w = np.maximum(np.array(retrieval_scores, dtype=np.float64), 0.0)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(evidence_probs)) / len(evidence_probs)
        p_ent = float(sum(wi * p["entailment"] for wi, p in zip(w, evidence_probs)))
        p_con = float(sum(wi * p["contradiction"] for wi, p in zip(w, evidence_probs)))
        p_neu = float(sum(wi * p["neutral"] for wi, p in zip(w, evidence_probs)))
        if p_ent >= conflict_th and p_con >= conflict_th:
            return {"verdict": "Uncertain", "confidence": max(p_ent, p_con), "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}
        mx = max(p_ent, p_con, p_neu)
        if p_ent == mx and p_ent >= tau_dec:
            return {"verdict": "Supported", "confidence": p_ent, "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}
        if p_con == mx and p_con >= tau_dec:
            return {"verdict": "Refuted", "confidence": p_con, "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}
        return {"verdict": "Uncertain", "confidence": p_neu, "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}

    if mode == "max_decisive":
        # Pick the passage with highest retrieval-weighted decisive signal
        best_idx = int(np.argmax([s * max(p["entailment"], p["contradiction"]) for s, p in zip(retrieval_scores, evidence_probs)]))
        p = evidence_probs[best_idx]
        p_ent, p_con, p_neu = p["entailment"], p["contradiction"], p["neutral"]
    else:
        # neutral_calibrated: retrieval-weighted average over top-k, then decisive vs margin rule
        w = np.maximum(np.array(retrieval_scores, dtype=np.float64), 0.0)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(evidence_probs)) / len(evidence_probs)
        p_ent = float(sum(wi * p["entailment"] for wi, p in zip(w, evidence_probs)))
        p_con = float(sum(wi * p["contradiction"] for wi, p in zip(w, evidence_probs)))
        p_neu = float(sum(wi * p["neutral"] for wi, p in zip(w, evidence_probs)))

    if p_ent >= conflict_th and p_con >= conflict_th:
        return {"verdict": "Uncertain", "confidence": max(p_ent, p_con), "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}

    if p_ent >= tau_dec and (p_ent - p_con) >= margin:
        return {"verdict": "Supported", "confidence": p_ent, "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}
    if p_con >= tau_dec and (p_con - p_ent) >= margin:
        return {"verdict": "Refuted", "confidence": p_con, "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}
    return {"verdict": "Uncertain", "confidence": p_neu, "p_ent": p_ent, "p_con": p_con, "p_neu": p_neu}


def eval_metrics(yt: List[str], yp: List[str]) -> Dict:
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)
    unc_rate = float(np.mean([y == "Uncertain" for y in yp]))
    return {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
        "weighted_f1": round(float(wf1), 4),
        "uncertain_rate": round(unc_rate, 4),
    }


def main():
    from sentence_transformers import SentenceTransformer

    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs_minilm = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    eval_df = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_df = eval_df[eval_df["split"] == "validation"].reset_index(drop=True)

    corpus_texts = ev_df["evidence_text"].tolist()
    ev_records = ev_df.to_dict("records")

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(ev_embs_minilm.shape[1])
    idx_minilm.add(ev_embs_minilm)

    e5 = MultilingualE5Retriever(corpus_texts, cache_path=DATA_PROC / "verified_e5_small_embeddings.npy", local_files_only=True)
    nli = MultilingualTransformerNLI(local_files_only=True)

    # Precompute MiniLM domain gate & E5 top-5 retrieval on validation
    nli_cache = {}
    val_items = {}
    for prep_mode in ("basic", "bridged"):
        rows_cache = []
        pairs_p, pairs_h = [], []
        for row in val_df.itertuples(index=False):
            gt = LABELS_CANON[row.ground_truth_label.casefold()]
            q_raw = row.claim_text
            q_prep = preprocess_basic(q_raw) if prep_mode == "basic" else bridge_multilingual_concepts(q_raw)

            # MiniLM semantic domain gate (tau=0.35)
            qm = minilm.encode([q_prep], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            dm, _ = idx_minilm.search(qm, 1)
            is_health_minilm = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)

            qe = e5.encode_queries([q_prep])
            de, ie = e5.search(qe[0], 5)
            top5 = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(ie[0][:5], de[0][:5])]
            for it in top5:
                k = (it["evidence_text"][:220], q_raw)
                if k not in nli_cache:
                    pairs_p.append(it["evidence_text"])
                    pairs_h.append(q_raw)
                    nli_cache[k] = None
            rows_cache.append((gt, is_health_minilm, top5, q_raw))

        if pairs_p:
            probs = nli.predict_batch(pairs_p, pairs_h, batch_size=8)
            for p, h, pr in zip(pairs_p, pairs_h, probs):
                nli_cache[(p[:220], h)] = pr
        val_items[prep_mode] = rows_cache

    # Sweep validation configurations (fast in-memory)
    sweep_rows = []
    for prep_mode in ("basic", "bridged"):
        for top_k in (1, 3, 5):
            for agg_mode in ("weighted_avg", "max_decisive", "neutral_calibrated"):
                tau_list = [0.40] if agg_mode == "weighted_avg" else [0.20, 0.25, 0.30, 0.35]
                margin_list = [0.0] if agg_mode == "weighted_avg" else [0.05, 0.10, 0.15]
                for tau_dec in tau_list:
                    for margin in margin_list:
                        yt, yp = [], []
                        for gt, is_h, top5, q_raw in val_items[prep_mode]:
                            yt.append(gt)
                            if not is_h:
                                yp.append("Non-Health")
                            else:
                                sub = top5[:top_k]
                                prbs = [nli_cache[(it["evidence_text"][:220], q_raw)] for it in sub]
                                sims = [it["similarity_score"] for it in sub]
                                res = aggregate_optimized(prbs, sims, mode=agg_mode, tau_dec=tau_dec, margin=margin)
                                yp.append(res["verdict"])
                        m = eval_metrics(yt, yp)
                        sweep_rows.append({
                            "prep_mode": prep_mode, "top_k": top_k, "agg_mode": agg_mode,
                            "tau_dec": tau_dec, "margin": margin, **m
                        })

    df_sw = pd.DataFrame(sweep_rows).sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    df_sw.to_csv(OUT_RES / "validation_optimization_sweep.csv", index=False)
    print("Top 10 Validation Configurations (N=151):")
    print(df_sw.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
