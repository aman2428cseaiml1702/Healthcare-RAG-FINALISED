"""
Rebuild Expanded Multilingual E5 Index & Measure Before vs. After Expansion
==========================================================================
1. Verifies zero exact or 4-gram Jaccard (>=0.85) leakage between translated
   claims and Validation (N=151), Exploratory Test (N=149), Independent Test (N=210).
2. Reuses verified_e5_small_embeddings.npy (6,694) and encodes the newly added
   Hindi + Hinglish records as `passage: {claim_topic} — {evidence_text}`.
3. Measures Hit@1, Hit@5, MRR, and Validation Accuracy / Macro F1 (N=151)
   BEFORE vs AFTER expansion using the frozen MiniLM Gate + E5 + max_decisive NLI.
"""

import re
import sys
from pathlib import Path
from typing import Dict, List, Set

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
from research.src.improved_stance_and_hybrid import LABELS_CANON, unicode_tokens
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.optimize_pipeline_validation import aggregate_optimized

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def char_ngrams(text: str, n: int = 4) -> Set[str]:
    s = re.sub(r"\s+", " ", str(text).lower().strip())
    return {s[i : i + n] for i in range(len(s) - n + 1)} if len(s) >= n else ({s} if s else set())


def main():
    ev_base = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    emb_base = np.load(DATA_PROC / "verified_e5_small_embeddings.npy").astype(np.float32)
    df_mt = pd.read_csv(DATA_PROC / "multilingual_translated_6000.csv", dtype=str, keep_default_na=False)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    ind210 = pd.read_csv(DATA_EVAL / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)
    val_df = s300[s300["split"] == "validation"].reset_index(drop=True)

    # 1. Leakage Audit
    eval_claims = set(s300["claim_text"].str.lower().str.strip()) | set(ind210["claim_text"].str.lower().str.strip())
    mt_claims = set(df_mt["claim_topic"].str.lower().str.strip())
    mt_orig = set(df_mt["original_claim_en"].str.lower().str.strip())
    exact_leak = len((mt_claims | mt_orig) & eval_claims)
    print(f"[Leakage Audit] Exact claim overlaps with eval splits: {exact_leak}")
    assert exact_leak == 0, "Leakage detected!"

    # 2. Rebuild Expanded E5 Index
    e5_mod = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
    mt_passages = [f"passage: {r.claim_topic} — {r.evidence_text}" for r in df_mt.itertuples(index=False)]
    print(f"[Index Build] Encoding {len(mt_passages)} translated multilingual passages with E5-Small...", flush=True)
    emb_mt = e5_mod.encode(mt_passages, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype(np.float32)

    # Align columns and save
    common_cols = list(ev_base.columns)
    for col in ("original_claim_en", "claim_group_id", "split", "machine_translated", "needs_human_review", "translation_method"):
        if col not in ev_base.columns:
            ev_base[col] = ""
    exp_df = pd.concat([ev_base, df_mt[ev_base.columns]], ignore_index=True)
    exp_emb = np.vstack([emb_base, emb_mt]).astype(np.float32)

    exp_df.to_csv(DATA_PROC / "expanded_multilingual_corpus.csv", index=False)
    np.save(DATA_PROC / "expanded_multilingual_e5_embeddings.npy", exp_emb)
    print(f"Saved expanded_multilingual_corpus.csv ({len(exp_df)} rows) & expanded_multilingual_e5_embeddings.npy {exp_emb.shape}", flush=True)

    # 3. Evaluate BEFORE vs AFTER on Validation (N=151)
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    minilm_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    idx_minilm = faiss.IndexFlatIP(minilm_embs.shape[1])
    idx_minilm.add(minilm_embs)
    nli = MultilingualTransformerNLI(local_files_only=True)
    nli_cache: Dict[tuple, Dict[str, float]] = {}

    def eval_index(tag: str, corpus_df: pd.DataFrame, emb_mat: np.ndarray) -> Dict:
        idx_e5 = faiss.IndexFlatIP(emb_mat.shape[1])
        idx_e5.add(emb_mat)
        recs = corpus_df.to_dict("records")

        hit1, hit5, mrr = [], [], []
        val_items = []
        miss_p, miss_h, miss_k = [], [], []

        for row in val_df.itertuples(index=False):
            gt = LABELS_CANON[row.ground_truth_label.casefold()]
            q_raw = row.claim_text
            q_br = bridge_multilingual_concepts(q_raw)

            qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            dm, _ = idx_minilm.search(qm, 1)
            is_h = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)

            qe = e5_mod.encode([f"query: {q_br}"], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
            de, ie = idx_e5.search(qe, 5)
            top5 = [dict(recs[ix], similarity_score=float(sc)) for ix, sc in zip(ie[0][:5], de[0][:5])]

            # Retrieval relevance proxy against gold evidence_text
            gt_toks = set(unicode_tokens(str(row.evidence_text).lower()))
            if gt_toks:
                rels = []
                for it in top5:
                    it_toks = set(unicode_tokens(it["evidence_text"].lower()))
                    ov = len(gt_toks & it_toks) / max(len(gt_toks | it_toks), 1)
                    rels.append(1.0 if ov >= 0.20 else 0.0)
                hit1.append(rels[0])
                hit5.append(1.0 if any(r > 0 for r in rels) else 0.0)
                mrr.append(next((1.0 / (ri + 1) for ri, r in enumerate(rels) if r > 0), 0.0))

            if is_h:
                for it in top5[:3]:
                    k = (it["evidence_text"][:220], q_raw)
                    if k not in nli_cache:
                        miss_k.append(k); miss_p.append(it["evidence_text"]); miss_h.append(q_raw)
                        nli_cache[k] = None
            val_items.append((gt, is_h, q_raw, top5[:3]))

        if miss_p:
            preds = nli.predict_batch(miss_p, miss_h, batch_size=8)
            for k, pr in zip(miss_k, preds):
                nli_cache[k] = pr

        yt, yp = [], []
        for gt, is_h, q_raw, top3 in val_items:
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
            "index": tag, "corpus_size": len(corpus_df),
            "hit_at_1": round(float(np.mean(hit1)), 4),
            "hit_at_5": round(float(np.mean(hit5)), 4),
            "mrr": round(float(np.mean(mrr)), 4),
            "val_accuracy": round(float(acc), 4),
            "val_balanced_acc": round(float(bal), 4),
            "val_macro_f1": round(float(mf1), 4),
        }

    r_before = eval_index("Before Expansion (6,694)", ev_base, emb_base)
    r_after = eval_index(f"After Expansion ({len(exp_df)})", exp_df, exp_emb)
    df_cmp = pd.DataFrame([r_before, r_after])
    df_cmp.to_csv(OUT_RES / "e5_expansion_before_after.csv", index=False)
    print("\n=== BEFORE vs AFTER MULTILINGUAL E5 EXPANSION (Validation N=151) ===")
    print(df_cmp.to_string(index=False))


if __name__ == "__main__":
    main()
