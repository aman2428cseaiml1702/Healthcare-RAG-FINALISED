"""
Expanded Live Biomedical RAG Comparison (N=90 Stratified Claims)
=================================================================
Expands the 30-claim pilot to 90 claims (30 EN, 30 HI, 30 Hinglish) from
standardized_evaluation_300.csv, reusing live_rag_cache.json for already-fetched
claims and evaluating Curated-Only, Live-Only, and Combined modes with the
validation-selected max_decisive aggregation + MiniLM domain gate.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from src.live_retriever import fetch_live_clinical_evidence
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.optimize_pipeline_validation import aggregate_optimized

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_LOGS = ROOT / "research_outputs" / "logs"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_LOGS.mkdir(parents=True, exist_ok=True)

CACHE_PATH = OUT_LOGS / "live_rag_cache.json"


def main():
    from sentence_transformers import SentenceTransformer

    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    eval_df = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)

    # Stratified 90 claims (30 EN, 30 HI, 30 Hinglish), prioritizing test split then val
    test_first = pd.concat([eval_df[eval_df["split"] == "test"], eval_df[eval_df["split"] == "validation"]], ignore_index=True)
    sample_df = (
        test_first.groupby("language", group_keys=False)
        .apply(lambda g: g.head(30))
        .reset_index(drop=True)
    )
    print(f"Expanded Live RAG evaluation set: N={len(sample_df)} -> {sample_df['language'].value_counts().to_dict()}", flush=True)

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    ev_records = ev_df.to_dict("records")
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(ev_embs.shape[1])
    idx_minilm.add(ev_embs)
    nli = MultilingualTransformerNLI(local_files_only=True)

    rows_pred = []
    api_failures = 0

    for i, row in enumerate(sample_df.itertuples(index=False)):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text
        q_bridged = bridge_multilingual_concepts(q_raw)
        qe = minilm.encode([q_bridged], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        ds, di = idx_minilm.search(qe, 3)
        is_health = bool(legacy_kw(q_raw) or float(ds[0][0]) >= 0.35)

        if not is_health:
            for m_tag in ("Curated-Only + NLI", "Live-Only + NLI", "Combined + NLI"):
                rows_pred.append({
                    "mode": m_tag, "claim_id": row.claim_id, "language": row.language,
                    "ground_truth": gt, "predicted": "Non-Health", "confidence": 1.0,
                    "top_sim": float(ds[0][0]), "latency_ms": 0.0, "n_live_hits": 0,
                })
            continue

        curated_items = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(di[0][:3], ds[0][:3])]

        t0 = time.perf_counter()
        if row.claim_id not in cache:
            try:
                live_res = fetch_live_clinical_evidence(q_bridged, max_articles=3)
                cache[row.claim_id] = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "query": q_bridged,
                    "hits": [
                        {
                            "evidence_text": h.get("evidence_text", ""),
                            "source": h.get("source", ""),
                            "url": h.get("url", ""),
                            "pmid": h.get("pmid", ""),
                            "title": h.get("article_title", ""),
                        }
                        for h in live_res
                    ],
                }
                time.sleep(0.20)
            except Exception as exc:
                api_failures += 1
                cache[row.claim_id] = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "query": q_bridged, "hits": [], "error": str(exc)}
        live_lat = (time.perf_counter() - t0) * 1000
        live_hits = cache[row.claim_id].get("hits", [])

        live_items = []
        if live_hits:
            l_embs = minilm.encode([h["evidence_text"] for h in live_hits], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            for h, le in zip(live_hits, l_embs):
                live_items.append({**h, "similarity_score": float(np.dot(qe[0], le))})
            live_items.sort(key=lambda x: -x["similarity_score"])

        combined_items = sorted(curated_items + live_items, key=lambda x: -x["similarity_score"])[:3]

        for m_tag, items in [
            ("Curated-Only + NLI", curated_items),
            ("Live-Only + NLI", live_items[:3]),
            ("Combined + NLI", combined_items),
        ]:
            if not items:
                pred, conf, tsim = "No Relevant Evidence", 0.0, 0.0
            else:
                probs = nli.predict_batch([it["evidence_text"] for it in items], [q_raw] * len(items), batch_size=3)
                agg = aggregate_optimized(probs, [it["similarity_score"] for it in items], mode="max_decisive", tau_dec=0.35, margin=0.05, min_sim=0.22)
                pred, conf = agg["verdict"], agg["confidence"]
                tsim = max(it["similarity_score"] for it in items)
            rows_pred.append({
                "mode": m_tag, "claim_id": row.claim_id, "language": row.language,
                "ground_truth": gt, "predicted": pred, "confidence": round(float(conf), 4),
                "top_sim": round(float(tsim), 4), "latency_ms": round(live_lat, 2),
                "n_live_hits": len(live_hits),
            })

        if (i + 1) % 10 == 0:
            CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            print(f"Processed {i+1}/{len(sample_df)} claims...", flush=True)

    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    df_p = pd.DataFrame(rows_pred)
    df_p.to_csv(OUT_RES / "live_rag_predictions_90.csv", index=False)

    summary = []
    for m_tag in ("Curated-Only + NLI", "Live-Only + NLI", "Combined + NLI"):
        sub = df_p[df_p["mode"] == m_tag]
        yt, yp = sub["ground_truth"].tolist(), sub["predicted"].tolist()
        labels = sorted(set(yt) | set(yp))
        acc = accuracy_score(yt, yp)
        bal = balanced_accuracy_score(yt, yp)
        mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
        cov = float(np.mean([p != "No Relevant Evidence" for p in yp]))
        summary.append({
            "mode": m_tag, "n": len(sub), "accuracy": round(float(acc), 4),
            "balanced_accuracy": round(float(bal), 4), "macro_precision": round(float(mp), 4),
            "macro_recall": round(float(mr), 4), "macro_f1": round(float(mf1), 4),
            "coverage": round(cov, 4), "mean_top_sim": round(float(sub["top_sim"].mean()), 4),
            "mean_live_hits": round(float(sub["n_live_hits"].mean()), 2),
            "mean_latency_ms": round(float(sub["latency_ms"].mean()), 2),
            "api_failures": api_failures,
        })
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(OUT_RES / "LIVE_RAG_COMPARISON.csv", index=False)
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
