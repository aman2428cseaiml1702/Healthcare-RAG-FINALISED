"""
Live Biomedical RAG Comparison Script (Curated vs. Live vs. Combined + mDeBERTa NLI)
===================================================================================
Queries NCBI PubMed, Europe PMC, and ClinicalTrials.gov (via src.live_retriever),
caches responses with timestamps to live_rag_cache.json, and evaluates Curated-Only,
Live-Only, and Combined RAG using mDeBERTa-v3-base-mnli-xnli on the held-out test split.
"""

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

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
from research.src.transformer_nli import MultilingualTransformerNLI, aggregate_nli_evidence

CACHE_PATH = ROOT / "research_outputs" / "logs" / "live_rag_cache.json"
EVAL_PATH = ROOT / "research" / "data" / "evaluation" / "standardized_evaluation_300.csv"
OUT_CSV = ROOT / "research_outputs" / "results" / "live_rag_comparison.csv"
OUT_PREDS = ROOT / "research_outputs" / "results" / "live_rag_predictions.csv"


def check_network() -> bool:
    try:
        urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/", timeout=4)
        return True
    except Exception:
        return False


def calc_m(yt, yp):
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    return {
        "n": len(yt),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal), 4),
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4),
    }


def main():
    if not check_network():
        print("Network unreachable. Cannot execute live biomedical APIs.")
        return

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}

    df = pd.read_csv(EVAL_PATH, dtype=str, keep_default_na=False)
    test_full = df[df["split"] == "test"].reset_index(drop=True)
    # Stratified 30-claim evaluation sample (10 EN, 10 HI, 10 Hinglish) for fast, respectful API evaluation
    test_df = pd.concat([test_full[test_full["language"] == l].head(10) for l in ("English", "Hindi", "Hinglish")], ignore_index=True)

    # Load NLI and MiniLM for domain gating & combined ranking
    from sentence_transformers import SentenceTransformer
    import faiss

    ev_df = pd.read_csv(ROOT / "research" / "data" / "processed" / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(ROOT / "research" / "data" / "processed" / "verified_evidence_embeddings.npy").astype(np.float32)
    ev_records = ev_df.to_dict("records")
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(ev_embs.shape[1])
    idx_minilm.add(ev_embs)
    nli = MultilingualTransformerNLI(local_files_only=True)

    rows_pred = []
    api_failures = 0

    for i, row in enumerate(test_df.itertuples(index=False)):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text
        q_bridged = bridge_multilingual_concepts(q_raw)
        qe = minilm.encode([q_bridged], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        ds, di = idx_minilm.search(qe, 5)
        is_health = bool(legacy_kw(q_raw) or float(ds[0][0]) >= 0.35)

        if not is_health:
            for m_tag in ("Curated-Only + NLI", "Live-Only + NLI", "Combined + NLI"):
                rows_pred.append({"mode": m_tag, "claim_id": row.claim_id, "language": row.language, "ground_truth": gt, "predicted": "Non-Health", "latency_ms": 0.0, "n_live_hits": 0})
            continue

        # Curated items
        curated_items = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(di[0][:5], ds[0][:5])]

        # Live items (cached)
        t0 = time.perf_counter()
        if row.claim_id not in cache:
            try:
                live_res = fetch_live_clinical_evidence(q_bridged, max_total=4)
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
                time.sleep(0.25)
            except Exception as exc:
                api_failures += 1
                cache[row.claim_id] = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "query": q_bridged, "hits": [], "error": str(exc)}
        live_lat = (time.perf_counter() - t0) * 1000
        live_hits = cache[row.claim_id].get("hits", [])

        # Score live hits with MiniLM cosine for fair comparison
        live_items = []
        if live_hits:
            l_embs = minilm.encode([h["evidence_text"] for h in live_hits], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            for h, le in zip(live_hits, l_embs):
                live_items.append({**h, "similarity_score": float(np.dot(qe[0], le))})
            live_items.sort(key=lambda x: -x["similarity_score"])

        # Evaluate 3 modes
        for m_tag, items in [
            ("Curated-Only + NLI", curated_items),
            ("Live-Only + NLI", live_items),
            ("Combined + NLI", sorted(curated_items + live_items, key=lambda x: -x["similarity_score"])[:5]),
        ]:
            if not items:
                pred = "No Relevant Evidence"
            else:
                probs = nli.predict_batch([it["evidence_text"] for it in items], [q_raw] * len(items), batch_size=5)
                pred = aggregate_nli_evidence(probs, [it["similarity_score"] for it in items], conf_threshold=0.45)["verdict"]
            rows_pred.append({
                "mode": m_tag, "claim_id": row.claim_id, "language": row.language,
                "ground_truth": gt, "predicted": pred, "latency_ms": round(live_lat, 2),
                "n_live_hits": len(live_hits),
            })

        if (i + 1) % 5 == 0:
            CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            print(f"Processed {i+1}/{len(test_df)} claims...", flush=True)

    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    df_p = pd.DataFrame(rows_pred)
    df_p.to_csv(OUT_PREDS, index=False)

    summary = []
    for m_tag in ("Curated-Only + NLI", "Live-Only + NLI", "Combined + NLI"):
        sub = df_p[df_p["mode"] == m_tag]
        m = calc_m(sub["ground_truth"].tolist(), sub["predicted"].tolist())
        cov = float((~sub["predicted"].isin(["No Relevant Evidence", "Non-Health"])).mean())
        summary.append({
            "mode": m_tag, **m, "coverage": round(cov, 4),
            "mean_live_hits": round(float(sub["n_live_hits"].mean()), 2),
            "api_failures": api_failures,
        })
    pd.DataFrame(summary).to_csv(OUT_CSV, index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
