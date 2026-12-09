"""
Fix Retrieval Regression: Separate NLI Training Data, Canonical & Semantic
Deduplication, Diverse Top-K, Semantic Leakage Audit, & Validation Comparison
=============================================================================
Reuses existing E5 embeddings (verified_e5_small_embeddings.npy &
expanded_e5_small_embeddings.npy) without regenerating translations or
retraining NLI.
"""

import hashlib
import re
import sys
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON, unicode_tokens
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.optimize_pipeline_validation import aggregate_optimized

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text).lower().strip())
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def main():
    # 1. Preserve all 4,108 translated records separately for NLI training
    df_mt = pd.read_csv(DATA_PROC / "multilingual_translated_6000.csv", dtype=str, keep_default_na=False)
    nli_train_out = DATA_PROC / "nli_training_multilingual_4108.csv"
    df_mt.to_csv(nli_train_out, index=False)
    print(f"[1/5] Separated {len(df_mt)} translated records for NLI training -> {nli_train_out}")

    # 2. Load retrieval candidate pool (verified 6,694 + unique HealthVer-Train 713 = 7,407)
    # Reuses expanded_e5_small_embeddings.npy so zero re-encoding is needed
    pool_df = pd.read_csv(DATA_PROC / "expanded_verified_corpus.csv", dtype=str, keep_default_na=False)
    pool_emb = np.load(DATA_PROC / "expanded_e5_small_embeddings.npy").astype(np.float32)

    # Link translated claims to canonical evidence hashes without duplicating evidence passages
    ev_to_linked = {}
    for r in df_mt.itertuples(index=False):
        h = norm_hash(r.evidence_text)
        ev_to_linked.setdefault(h, []).append(f"{r.id}:{r.language}")

    # Exact normalized text hash deduplication
    pool_df["ev_hash"] = [norm_hash(t) for t in pool_df["evidence_text"]]
    keep_indices = []
    seen_hashes = set()
    for idx, h in enumerate(pool_df["ev_hash"]):
        if h not in seen_hashes and len(pool_df.iloc[idx]["evidence_text"].strip()) >= 15:
            seen_hashes.add(h)
            keep_indices.append(idx)

    # Semantic near-duplicate deduplication (cosine >= 0.96 using cached E5 embeddings)
    cand_df = pool_df.iloc[keep_indices].reset_index(drop=True)
    cand_emb = pool_emb[keep_indices]
    idx_sem = faiss.IndexFlatIP(cand_emb.shape[1])
    idx_sem.add(cand_emb)
    D, I = idx_sem.search(cand_emb, 6)

    removed = set()
    final_keep = []
    canonical_map = {}
    for i in range(len(cand_df)):
        if i in removed:
            continue
        cid = f"CEV_{len(final_keep)+1:05d}"
        canonical_map[cand_df.iloc[i]["ev_hash"]] = cid
        final_keep.append(i)
        for j, sim in zip(I[i][1:], D[i][1:]):
            if j > i and sim >= 0.96:
                removed.add(int(j))
                canonical_map[cand_df.iloc[int(j)]["ev_hash"]] = cid

    dedup_df = cand_df.iloc[final_keep].reset_index(drop=True)
    dedup_emb = cand_emb[final_keep].astype(np.float32)
    dedup_df["canonical_evidence_id"] = [canonical_map[h] for h in dedup_df["ev_hash"]]
    dedup_df["linked_claim_ids"] = [";".join(ev_to_linked.get(h, [])[:10]) for h in dedup_df["ev_hash"]]
    print(f"[2/5] Deduplicated retrieval corpus: {len(pool_df)} -> {len(cand_df)} (exact hash) -> {len(dedup_df)} (semantic >=0.96)")

    # 3. Semantic + Exact Leakage Check (NLI train vs Validation / Exploratory Test / Independent Test)
    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    ind210 = pd.read_csv(DATA_EVAL / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)
    val_df = s300[s300["split"] == "validation"].reset_index(drop=True)

    eval_all = pd.concat([s300[["claim_id", "claim_text", "split"]], ind210[["claim_id", "claim_text", "split"]]], ignore_index=True)
    eval_set_low = set(eval_all["claim_text"].str.lower().str.strip())
    exact_leak = sum(1 for c in df_mt["claim_topic"].str.lower().str.strip() if c in eval_set_low)

    e5_mod = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
    q_eval = e5_mod.encode([f"query: {c}" for c in eval_all["claim_text"]], normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype(np.float32)
    q_mt = e5_mod.encode([f"query: {c}" for c in df_mt["claim_topic"]], normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype(np.float32)
    idx_eval = faiss.IndexFlatIP(q_eval.shape[1])
    idx_eval.add(q_eval)
    d_leak, _ = idx_eval.search(q_mt, 1)
    sem_leak_95 = int(np.sum(d_leak[:, 0] >= 0.95))
    sem_leak_92 = int(np.sum(d_leak[:, 0] >= 0.92))
    print(f"[3/5] Leakage Audit (NLI Train N={len(df_mt)} vs Eval N={len(eval_all)}): exact={exact_leak}, E5>=0.95={sem_leak_95}, E5>=0.92={sem_leak_92}")

    # 4. Compare Original Dense (6,694), Deduplicated Dense, and BM25 + E5 Hybrid on Validation (N=151)
    orig_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    orig_emb = np.load(DATA_PROC / "verified_e5_small_embeddings.npy").astype(np.float32)
    orig_df["ev_hash"] = [norm_hash(t) for t in orig_df["evidence_text"]]
    orig_df["canonical_evidence_id"] = [canonical_map.get(h, f"ORIG_{h[:8]}") for h in orig_df["ev_hash"]]

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    minilm_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    idx_minilm = faiss.IndexFlatIP(minilm_embs.shape[1])
    idx_minilm.add(minilm_embs)
    nli = MultilingualTransformerNLI(local_files_only=True)
    nli_cache: Dict[tuple, Dict[str, float]] = {}

    bm25_dedup = BM25Okapi([unicode_tokens(t) for t in dedup_df["evidence_text"].tolist()], k1=1.5, b=0.75)

    def eval_config(tag: str, cdf: pd.DataFrame, emb_mat: np.ndarray, use_hybrid: bool, enforce_unique: bool) -> Dict:
        idx_e5 = faiss.IndexFlatIP(emb_mat.shape[1])
        idx_e5.add(emb_mat)
        recs = cdf.to_dict("records")

        hit1, hit5, mrr, ndcg5 = [], [], [], []
        items_eval = []
        miss_k, miss_p, miss_h = [], [], []

        for row in val_df.itertuples(index=False):
            gt = LABELS_CANON[row.ground_truth_label.casefold()]
            q_raw = row.claim_text
            q_br = bridge_multilingual_concepts(q_raw)

            qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            dm, _ = idx_minilm.search(qm, 1)
            is_h = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)

            qe = e5_mod.encode([f"query: {q_br}"], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            de, ie = idx_e5.search(qe, 20)

            if use_hybrid:
                b_sc = bm25_dedup.get_scores(unicode_tokens(q_br))
                b_top = np.argsort(-b_sc, kind="stable")[:20]
                rrf = {}
                for r, ib in enumerate(b_top, 1):
                    if b_sc[ib] > 0:
                        rrf[int(ib)] = rrf.get(int(ib), 0.0) + 1.0 / (60.0 + r)
                for r, id_e in enumerate(ie[0], 1):
                    rrf[int(id_e)] = rrf.get(int(id_e), 0.0) + 1.0 / (60.0 + r)
                max_r = max(rrf.values()) if rrf else 1.0
                cands = []
                for doc_idx, rv in rrf.items():
                    dsim = float(np.dot(qe[0], emb_mat[doc_idx]))
                    cands.append((0.8 * dsim + 0.2 * (rv / max_r), dsim, doc_idx))
                cands.sort(key=lambda x: -x[0])
                ranked = [(idx, dsim) for _, dsim, idx in cands]
            else:
                ranked = [(int(idx), float(sc)) for idx, sc in zip(ie[0], de[0])]

            # Diverse unique top-5 selection
            top5 = []
            seen_cid = set()
            for ix, sc in ranked:
                rec = recs[ix]
                cid = rec.get("canonical_evidence_id", str(ix))
                if enforce_unique and cid in seen_cid:
                    continue
                seen_cid.add(cid)
                top5.append(dict(rec, similarity_score=sc))
                if len(top5) >= 5:
                    break

            # Equivalence-aware retrieval relevance (canonical ID OR token overlap >= 0.20)
            gt_hash = norm_hash(row.evidence_text)
            gt_cid = canonical_map.get(gt_hash, f"GOLD_{gt_hash[:8]}")
            gt_toks = set(unicode_tokens(str(row.evidence_text).lower()))
            if gt_toks:
                rels = []
                for it in top5:
                    eq_id = (it.get("canonical_evidence_id") == gt_cid) or (norm_hash(it["evidence_text"]) == gt_hash)
                    it_toks = set(unicode_tokens(it["evidence_text"].lower()))
                    ov = len(gt_toks & it_toks) / max(len(gt_toks | it_toks), 1)
                    rels.append(1.0 if (eq_id or ov >= 0.20) else 0.0)
                hit1.append(rels[0])
                hit5.append(1.0 if any(r > 0 for r in rels) else 0.0)
                mrr.append(next((1.0 / (ri + 1) for ri, r in enumerate(rels) if r > 0), 0.0))
                dcg = sum(r / np.log2(ri + 2) for ri, r in enumerate(rels))
                idcg = sum(1.0 / np.log2(ri + 2) for ri in range(min(int(sum(rels)), 5))) or 1.0
                ndcg5.append(dcg / idcg if sum(rels) > 0 else 0.0)

            if is_h:
                for it in top5[:3]:
                    k = (it["evidence_text"][:220], q_raw)
                    if k not in nli_cache:
                        miss_k.append(k); miss_p.append(it["evidence_text"]); miss_h.append(q_raw)
                        nli_cache[k] = None
            items_eval.append((gt, is_h, q_raw, top5[:3]))

        if miss_p:
            preds = nli.predict_batch(miss_p, miss_h, batch_size=8)
            for k, pr in zip(miss_k, preds):
                nli_cache[k] = pr

        yt, yp = [], []
        for gt, is_h, q_raw, top3 in items_eval:
            yt.append(gt)
            if not is_h:
                yp.append("Non-Health")
            else:
                ps = [nli_cache[(it["evidence_text"][:220], q_raw)] for it in top3]
                ss = [it["similarity_score"] for it in top3]
                yp.append(aggregate_optimized(ps, ss, mode="max_decisive", tau_dec=0.35, margin=0.05)["verdict"])

        labels = sorted(set(yt) | set(yp))
        acc = accuracy_score(yt, yp)
        bal = balanced_accuracy_score(yt, yp)
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
        return {
            "configuration": tag, "corpus_size": len(cdf),
            "hit_at_1": round(float(np.mean(hit1)), 4),
            "hit_at_5": round(float(np.mean(hit5)), 4),
            "mrr": round(float(np.mean(mrr)), 4),
            "ndcg_at_5": round(float(np.mean(ndcg5)), 4),
            "val_accuracy": round(float(acc), 4),
            "val_balanced_acc": round(float(bal), 4),
            "val_macro_f1": round(float(mf1), 4),
        }

    print("[4/5] Evaluating Original Dense, Deduplicated Dense, and BM25 + E5 Hybrid on Validation (N=151)...", flush=True)
    r1 = eval_config("1. Original Dense E5 (6,694)", orig_df, orig_emb, use_hybrid=False, enforce_unique=False)
    r2 = eval_config(f"2. Deduplicated Dense E5 ({len(dedup_df)})", dedup_df, dedup_emb, use_hybrid=False, enforce_unique=True)
    r3 = eval_config(f"3. BM25 + E5 Hybrid Dedup ({len(dedup_df)})", dedup_df, dedup_emb, use_hybrid=True, enforce_unique=True)

    df_cmp = pd.DataFrame([r1, r2, r3])
    df_cmp.to_csv(OUT_RES / "retrieval_dedup_comparison.csv", index=False)
    print("\n=== RETRIEVAL DEDUPLICATION & HYBRID COMPARISON (Validation N=151) ===")
    print(df_cmp.to_string(index=False))

    # 5. Export corrected deduplicated corpus and embeddings
    dedup_df.to_csv(DATA_PROC / "deduplicated_retrieval_corpus.csv", index=False)
    np.save(DATA_PROC / "deduplicated_e5_small_embeddings.npy", dedup_emb)
    print(f"[5/5] Exported deduplicated_retrieval_corpus.csv ({len(dedup_df)} rows) & deduplicated_e5_small_embeddings.npy {dedup_emb.shape}")


if __name__ == "__main__":
    main()
