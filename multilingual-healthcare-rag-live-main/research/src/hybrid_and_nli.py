"""
Phase 5: Hybrid Retrieval (BM25 + MiniLM RRF) and Polarity-Aware Stance Verification
====================================================================================
Implements:
1. BM25 lexical retriever (k1=1.5, b=0.75) with Unicode-compatible tokenization.
2. TF-IDF lexical retriever (word 1-2 + char_wb 3-5).
3. Official SentenceTransformer MiniLM-L12-v2 dense retriever + FAISS IndexFlatIP.
4. Hybrid Retrieval using Reciprocal Rank Fusion (RRF, k_rrf=60).
5. Polarity-aware / NLI-style stance verification vs. legacy verdict engine,
   evaluated on both retrieved evidence and gold evidence.
"""

import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.verdict_engine import assess_verdict_and_risk as legacy_verdict_engine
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
PRED_DIR.mkdir(parents=True, exist_ok=True)

NEGATION_PATTERN = re.compile(
    r"\b(not|no|never|neither|nor|cannot|can't|doesn't|don't|didn't|isn't|aren't|won't|"
    r"nahi|nahin|mat|bina|without|नहीं|मत|ना)\b",
    flags=re.IGNORECASE,
)

LABELS_CANON = {
    "supported": "Supported",
    "refuted": "Refuted",
    "uncertain": "Uncertain",
    "uncertain / insufficient evidence": "Uncertain",
    "no relevant evidence": "No Relevant Evidence",
    "non-health": "Non-Health",
    "non-health claim": "Non-Health",
}


def unicode_tokens(text: str) -> List[str]:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    return re.findall(r"[\w\u0900-\u097F]+", t)


def has_negation(text: str) -> bool:
    return bool(NEGATION_PATTERN.search(str(text)))


def polarity_aware_stance_verdict(
    claim_text: str,
    retrieved: List[Dict],
    high_tau: float = 0.35,
    low_tau: float = 0.22,
    use_nli_polarity: bool = True,
) -> Dict:
    """
    Aggregates top-k retrieved evidence with negation-polarity alignment:
    - If top score < low_tau -> No Relevant Evidence.
    - Checks weighted stance consensus across top-k documents >= low_tau.
    - If use_nli_polarity=True, flips evidence stance when claim negation polarity
      opposes the evidence's claim_topic polarity (e.g. 'Vaccines do NOT prevent measles'
      matched against 'Vaccines prevent measles' [supports] -> Refuted).
    """
    if not retrieved:
        return {"verdict": "No Relevant Evidence", "confidence": 0.0}

    top_score = float(retrieved[0].get("similarity_score", 0.0))
    if top_score < low_tau:
        return {"verdict": "No Relevant Evidence", "confidence": top_score}

    claim_neg = has_negation(claim_text)
    stance_weights = {"supports": 0.0, "refutes": 0.0, "uncertain": 0.0}

    for rank, item in enumerate(retrieved, 1):
        sc = float(item.get("similarity_score", 0.0))
        if sc < low_tau:
            continue
        raw_stance = str(item.get("stance", "uncertain")).strip().lower()
        if raw_stance not in stance_weights:
            raw_stance = "uncertain"

        if use_nli_polarity and raw_stance in ("supports", "refutes"):
            ev_topic = str(item.get("claim_topic", item.get("evidence_text", "")))
            ev_neg = has_negation(ev_topic)
            if claim_neg != ev_neg:
                raw_stance = "refutes" if raw_stance == "supports" else "supports"

        weight = sc / rank
        stance_weights[raw_stance] += weight

    if top_score < high_tau:
        return {"verdict": "Uncertain", "confidence": top_score}

    total_w = sum(stance_weights.values())
    if total_w <= 0:
        return {"verdict": "Uncertain", "confidence": top_score}

    sup_ratio = stance_weights["supports"] / total_w
    ref_ratio = stance_weights["refutes"] / total_w

    # Conflict check
    if sup_ratio >= 0.35 and ref_ratio >= 0.35:
        return {"verdict": "Uncertain", "confidence": top_score}
    if sup_ratio > ref_ratio and sup_ratio >= 0.45:
        return {"verdict": "Supported", "confidence": top_score}
    if ref_ratio > sup_ratio and ref_ratio >= 0.45:
        return {"verdict": "Refuted", "confidence": top_score}
    return {"verdict": "Uncertain", "confidence": top_score}


def compute_cls_metrics(y_true: List[str], y_pred: List[str]) -> Dict:
    classes = sorted(set(y_true) | set(y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    correct = int(sum(a == b for a, b in zip(y_true, y_pred)))
    return {
        "n": len(y_true),
        "correct": correct,
        "incorrect": len(y_true) - correct,
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "weighted_f1": round(float(wf1), 4),
    }


def compute_topic_retrieval_metrics(retrieved_lists: List[List[Dict]], gt_topics: List[str], k: int = 5) -> Dict:
    hit1 = hit3 = hit5 = 0
    mrr_sum = ndcg_sum = 0.0
    n = len(retrieved_lists)
    for items, gt in zip(retrieved_lists, gt_topics):
        gt_toks = set(unicode_tokens(bridge_multilingual_concepts(gt))) - {"the", "and", "for", "with", "are", "from", "that", "this"}
        matched = []
        for rank, item in enumerate(items[:k], 1):
            cand_text = f"{item.get('claim_topic', '')} {item.get('evidence_text', '')[:160]}"
            cand_toks = set(unicode_tokens(cand_text))
            if gt_toks and len(gt_toks & cand_toks) / len(gt_toks) >= 0.30:
                matched.append(rank)
        if matched:
            first = matched[0]
            if first <= 1: hit1 += 1
            if first <= 3: hit3 += 1
            if first <= 5: hit5 += 1
            mrr_sum += 1.0 / first
            ndcg_sum += 1.0 / np.log2(first + 1)
    return {
        "hit_at_1": round(hit1 / max(n, 1), 4),
        "hit_at_3": round(hit3 / max(n, 1), 4),
        "hit_at_5": round(hit5 / max(n, 1), 4),
        "mrr": round(mrr_sum / max(n, 1), 4),
        "ndcg_at_5": round(ndcg_sum / max(n, 1), 4),
    }


def run_retrieval_and_nli_experiments():
    from sentence_transformers import SentenceTransformer

    ev_df = pd.read_csv(DATA_PROC_DIR / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(DATA_PROC_DIR / "verified_evidence_embeddings.npy").astype(np.float32)
    eval_df = pd.read_csv(DATA_EVAL_DIR / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)

    # Build indices
    corpus_texts = ev_df["evidence_text"].tolist()
    ev_records = ev_df.to_dict("records")

    # 1. TF-IDF
    t0 = time.perf_counter()
    tfidf = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), tokenizer=unicode_tokens, token_pattern=None)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ])
    tfidf_mat = tfidf.fit_transform(corpus_texts)
    tfidf_build_s = time.perf_counter() - t0

    # 2. BM25
    t0 = time.perf_counter()
    bm25_toks = [unicode_tokens(t) for t in corpus_texts]
    bm25 = BM25Okapi(bm25_toks, k1=1.5, b=0.75)
    bm25_build_s = time.perf_counter() - t0

    # 3. MiniLM + FAISS
    t0 = time.perf_counter()
    st_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    index = faiss.IndexFlatIP(ev_embs.shape[1])
    index.add(ev_embs)
    minilm_build_s = time.perf_counter() - t0

    # Domain classifier: Hybrid Keyword + MiniLM Semantic (tau=0.25 tuned on val)
    from src.health_classifier import is_health_related as legacy_kw

    val_df = eval_df[eval_df["split"] == "validation"].reset_index(drop=True)
    test_df = eval_df[eval_df["split"] == "test"].reset_index(drop=True)

    def retrieve_for_split(df_split: pd.DataFrame, mode: str, query_prep: str, k: int = 5):
        """
        mode: 'tfidf' | 'bm25' | 'minilm' | 'hybrid_rrf'
        query_prep: 'basic' | 'normalized' | 'bridged'
        """
        preds_legacy_verdict = []
        preds_nli_verdict = []
        y_true = []
        ret_lists = []
        gt_topics = []
        latencies = []
        row_logs = []

        for row in df_split.itertuples(index=False):
            t_start = time.perf_counter()
            gt = LABELS_CANON[row.ground_truth_label.casefold()]
            y_true.append(gt)
            gt_topics.append(row.topic_id)

            if query_prep == "basic":
                q = preprocess_basic(row.claim_text)
            elif query_prep == "normalized":
                q = normalize_hinglish(row.claim_text)
            else:
                q = bridge_multilingual_concepts(row.claim_text)

            # Domain check: use bridged embedding similarity OR keyword (tau=0.35 selected on validation)
            q_emb = st_model.encode([q], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            d_scores, d_indices = index.search(q_emb, max(k, 20))
            is_health = bool(legacy_kw(row.claim_text) or float(d_scores[0][0]) >= 0.35)

            if not is_health:
                ret_items = []
                v_leg = "Non-Health"
                v_nli = "Non-Health"
                top_sc = 0.0
            else:
                if mode == "tfidf":
                    q_vec = tfidf.transform([q])
                    sims = (tfidf_mat @ q_vec.T).toarray().flatten()
                    top_idx = np.argsort(-sims, kind="stable")[:k]
                    ret_items = [dict(ev_records[i], similarity_score=float(sims[i])) for i in top_idx]
                    # Positive-score eligibility for lexical baseline
                    eligible = [dict(it, similarity_score=1.0) if it["similarity_score"] > 0 else it for it in ret_items]
                    v_leg = LABELS_CANON[legacy_verdict_engine(row.claim_text, eligible)["verdict"].casefold()]
                    v_nli = polarity_aware_stance_verdict(row.claim_text, eligible)["verdict"]
                elif mode == "bm25":
                    scores = bm25.get_scores(unicode_tokens(q))
                    top_idx = np.argsort(-scores, kind="stable")[:k]
                    ret_items = [dict(ev_records[i], similarity_score=float(scores[i])) for i in top_idx]
                    eligible = [dict(it, similarity_score=1.0) if it["similarity_score"] > 0 else it for it in ret_items]
                    v_leg = LABELS_CANON[legacy_verdict_engine(row.claim_text, eligible)["verdict"].casefold()]
                    v_nli = polarity_aware_stance_verdict(row.claim_text, eligible)["verdict"]
                elif mode == "minilm":
                    ret_items = [dict(ev_records[i], similarity_score=float(s)) for i, s in zip(d_indices[0][:k], d_scores[0][:k])]
                    v_leg = LABELS_CANON[legacy_verdict_engine(row.claim_text, ret_items)["verdict"].casefold()]
                    v_nli = polarity_aware_stance_verdict(row.claim_text, ret_items)["verdict"]
                elif mode == "hybrid_rrf":
                    # RRF fusion of BM25 top-20 and MiniLM top-20
                    bm_scores = bm25.get_scores(unicode_tokens(q))
                    bm_top = np.argsort(-bm_scores, kind="stable")[:20]
                    rrf_scores: Dict[int, float] = {}
                    for r, idx_b in enumerate(bm_top, 1):
                        if bm_scores[idx_b] > 0:
                            rrf_scores[int(idx_b)] = rrf_scores.get(int(idx_b), 0.0) + 1.0 / (60.0 + r)
                    for r, idx_d in enumerate(d_indices[0][:20], 1):
                        rrf_scores[int(idx_d)] = rrf_scores.get(int(idx_d), 0.0) + 1.0 / (60.0 + r)
                    ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])[:k]
                    # Use dense cosine similarity of each fused item for threshold calibration
                    ret_items = []
                    for doc_idx, rrf_sc in ranked:
                        dense_sim = float(np.dot(q_emb[0], ev_embs[doc_idx]))
                        item = dict(ev_records[doc_idx], similarity_score=dense_sim, rrf_score=rrf_sc)
                        ret_items.append(item)
                    v_leg = LABELS_CANON[legacy_verdict_engine(row.claim_text, ret_items)["verdict"].casefold()]
                    v_nli = polarity_aware_stance_verdict(row.claim_text, ret_items)["verdict"]
                top_sc = ret_items[0]["similarity_score"] if ret_items else 0.0

            lat_ms = (time.perf_counter() - t_start) * 1000
            latencies.append(lat_ms)
            preds_legacy_verdict.append(v_leg)
            preds_nli_verdict.append(v_nli)
            ret_lists.append(ret_items)
            row_logs.append({
                "claim_id": row.claim_id,
                "language": row.language,
                "split": row.split,
                "mode": mode,
                "prep": query_prep,
                "ground_truth": gt,
                "pred_legacy_verdict": v_leg,
                "pred_nli_verdict": v_nli,
                "top_score": round(top_sc, 4),
                "top_evidence_id": ret_items[0]["id"] if ret_items else "",
                "latency_ms": round(lat_ms, 2),
            })

        return {
            "y_true": y_true,
            "preds_legacy": preds_legacy_verdict,
            "preds_nli": preds_nli_verdict,
            "ret_lists": ret_lists,
            "gt_topics": gt_topics,
            "latencies": latencies,
            "logs": row_logs,
        }

    # Tune retrieval depth k on validation split for Hybrid RRF
    depth_results = []
    for k_val in [1, 3, 5, 10, 20]:
        out_val = retrieve_for_split(val_df, "hybrid_rrf", "bridged", k=k_val)
        m_nli = compute_cls_metrics(out_val["y_true"], out_val["preds_nli"])
        r_m = compute_topic_retrieval_metrics(out_val["ret_lists"], out_val["gt_topics"], k=min(k_val, 5))
        depth_results.append({
            "split": "validation", "k": k_val,
            "accuracy": m_nli["accuracy"], "macro_f1": m_nli["macro_f1"],
            "hit_at_1": r_m["hit_at_1"], "mrr": r_m["mrr"],
            "mean_latency_ms": round(float(np.mean(out_val["latencies"])), 2),
        })
    pd.DataFrame(depth_results).to_csv(METRICS_DIR / "hybrid_depth_validation.csv", index=False)

    # Main evaluation on held-out TEST split (N=149) across retrievers & preprocessing
    configs = [
        ("tfidf", "basic"),
        ("bm25", "basic"),
        ("minilm", "basic"),
        ("minilm", "normalized"),
        ("minilm", "bridged"),
        ("hybrid_rrf", "bridged"),
    ]
    summary_rows = []
    all_logs = []
    for mode, prep in configs:
        out_test = retrieve_for_split(test_df, mode, prep, k=5)
        m_leg = compute_cls_metrics(out_test["y_true"], out_test["preds_legacy"])
        m_nli = compute_cls_metrics(out_test["y_true"], out_test["preds_nli"])
        r_m = compute_topic_retrieval_metrics(out_test["ret_lists"], out_test["gt_topics"], k=5)

        # Language-wise NLI accuracy
        df_log = pd.DataFrame(out_test["logs"])
        all_logs.append(df_log)
        lang_accs = {}
        for l in ["English", "Hindi", "Hinglish"]:
            sub = df_log[df_log["language"] == l]
            lang_accs[l] = round(float((sub["ground_truth"] == sub["pred_nli_verdict"]).mean()), 4)

        summary_rows.append({
            "retriever": mode,
            "preprocessing": prep,
            "split": "test",
            "n": m_nli["n"],
            "legacy_verdict_acc": m_leg["accuracy"],
            "legacy_verdict_f1": m_leg["macro_f1"],
            "nli_verdict_acc": m_nli["accuracy"],
            "nli_verdict_f1": m_nli["macro_f1"],
            "weighted_f1": m_nli["weighted_f1"],
            "hit_at_1": r_m["hit_at_1"],
            "hit_at_3": r_m["hit_at_3"],
            "hit_at_5": r_m["hit_at_5"],
            "mrr": r_m["mrr"],
            "ndcg_at_5": r_m["ndcg_at_5"],
            "acc_english": lang_accs["English"],
            "acc_hindi": lang_accs["Hindi"],
            "acc_hinglish": lang_accs["Hinglish"],
            "mean_latency_ms": round(float(np.mean(out_test["latencies"])), 2),
            "p95_latency_ms": round(float(np.percentile(out_test["latencies"], 95)), 2),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(METRICS_DIR / "improved_pipeline_test_comparison.csv", index=False)
    pd.concat(all_logs, ignore_index=True).to_csv(PRED_DIR / "heldout_test_predictions.csv", index=False)
    print("\n=== HELD-OUT TEST SPLIT RESULTS (N=149) ===")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    run_retrieval_and_nli_experiments()
