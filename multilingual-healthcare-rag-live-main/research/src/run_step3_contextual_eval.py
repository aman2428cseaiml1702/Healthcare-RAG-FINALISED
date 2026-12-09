"""
Step 3 Evaluation: Configs A, B, C (Contextual Query Reformulation), & D (Full Contextual AI Reranking)
====================================================================================================
Reuses cached Config A & Config B predictions from raw_predictions.csv, and executes
Config C & Config D with Gemini (gemini-3.5-flash-lite) + Colab Fine-Tuned mDeBERTa-v3 NLI.
Supports --limit 30 for pilot verification before running full Validation (N=151).
"""

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON, unicode_tokens
from research.src.diagnose_and_fix_stance import question_to_declarative
from research.src.optimize_pipeline_validation import aggregate_optimized
from research.src.run_final_ieee_evaluation import compute_ece
from research.src.contextual_ai_layer import ContextualAILayer

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
COLAB_MOD = ROOT / "research_outputs" / "MEDICAL_NLI_TRAINED_RESULTS" / "model"
STEP3_DIR = ROOT / "research_outputs" / "step3_contextual_ai"
STEP3_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR = ROOT / "research_outputs" / "logs"


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", str(text).lower().strip()).encode("utf-8")).hexdigest()[:16]


def predict_colab_nli(mod, tok, premises: List[str], hypotheses: List[str], batch_size: int = 8) -> List[Dict[str, float]]:
    indexed = sorted(enumerate(zip(premises, hypotheses)), key=lambda x: len(x[1][0]) + len(x[1][1]))
    out = [None] * len(premises)
    with torch.inference_mode():
        for i in range(0, len(indexed), batch_size):
            chunk = indexed[i : i + batch_size]
            enc = tok([c[1][0] for c in chunk], [c[1][1] for c in chunk], padding=True, truncation=True, max_length=256, return_tensors="pt")
            probs = torch.softmax(mod(**enc).logits, dim=-1).cpu().numpy()
            for j, (orig_idx, _) in enumerate(chunk):
                out[orig_idx] = {"contradiction": float(probs[j, 0]), "entailment": float(probs[j, 1]), "neutral": float(probs[j, 2])}
    return out


def calc_metrics(tag: str, yt: List[str], yp: List[str], confs: List[float], lats: List[float]) -> Dict:
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)
    corr = np.array([1.0 if a == b else 0.0 for a, b in zip(yt, yp)])
    pr = np.clip(np.array(confs, dtype=np.float64), 0.0, 1.0)
    dec_mask = [p in ("Supported", "Refuted") for p in yp]
    inc_dec = float(np.mean([(t != p) for t, p, d in zip(yt, yp, dec_mask) if d])) if any(dec_mask) else 0.0
    return {
        "configuration": tag, "n": len(yt),
        "accuracy": round(float(acc), 4), "balanced_accuracy": round(float(bal), 4),
        "macro_precision": round(float(mp), 4), "macro_recall": round(float(mr), 4),
        "macro_f1": round(float(mf1), 4), "weighted_f1": round(float(wf1), 4),
        "ece_10bin": round(compute_ece(corr, pr, 10), 4),
        "brier_score": round(float(brier_score_loss(corr, pr)), 4),
        "incorrect_decisive_rate": round(inc_dec, 4),
        "mean_latency_ms": round(float(np.mean(lats)), 2),
    }


def draw_diagrams(ctx_active: bool):
    def box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#1E293B", fs=8.0, bold=False):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color="#0F172A")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.5); ax.axis("off")
    st_lbl = "ACTIVE (Gemini 3.5 Flash-Lite)" if ctx_active else "PENDING_API_KEY"
    box(ax, 0.3, 4.3, 2.2, 0.8, "Multilingual Claim\n(EN / HI / Hinglish)", "#E0F2FE", "#0369A1", bold=True)
    box(ax, 3.0, 4.3, 2.6, 0.8, f"ContextualAILayer (v2.0)\n10-Field JSON + Queries\n[{st_lbl}]", "#DCFCE7" if ctx_active else "#FEF3C7", "#15803D" if ctx_active else "#B45309")
    box(ax, 6.2, 4.3, 2.2, 0.8, "MiniLM Domain Gate\n(tau=0.35, 93.29% Acc)", "#DCFCE7", "#15803D", bold=True)
    box(ax, 8.7, 4.3, 1.1, 0.8, "Non-Health\nExit", "#FEE2E2", "#B91C1C", bold=True)
    box(ax, 0.6, 2.5, 3.6, 1.0, "BM25 + E5 Hybrid Dedup\n(5,315 Safe Canonical Passages)\nRRF Top-20 -> Unique Top-10", "#E0F2FE", "#0369A1")
    box(ax, 5.4, 2.5, 4.0, 1.0, "Live Biomedical API RAG\nPubMed | Europe PMC | ClinicalTrials.gov\n(Contextual Queries & Cached)", "#E0F2FE", "#0369A1")
    box(ax, 1.8, 1.2, 6.4, 0.8, f"LLM Context-Aware Reranker (Top-10 -> Top-3) [{st_lbl}]\n+ Question-to-Declarative Normalization", "#F1F5F9", "#334155")
    box(ax, 0.6, 0.1, 4.2, 0.75, "Colab Fine-Tuned mDeBERTa-v3\n{0: Refuted, 1: Supported, 2: Uncertain}", "#DCFCE7", "#15803D", bold=True)
    box(ax, 5.4, 0.1, 4.0, 0.75, "Calibrated Verdict + Citations\n(Supported | Refuted | Uncertain)", "#EDE9FE", "#6D28D9", bold=True)
    for (x1, y1), (x2, y2) in [((2.5, 4.7), (3.0, 4.7)), ((5.6, 4.7), (6.2, 4.7)), ((8.4, 4.7), (8.7, 4.7)), ((7.0, 4.3), (2.4, 3.5)), ((7.4, 4.3), (7.4, 3.5)), ((2.4, 2.5), (3.6, 2.0)), ((7.4, 2.5), (6.2, 2.0)), ((4.5, 1.2), (2.7, 0.85)), ((4.8, 0.47), (5.4, 0.47))]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#334155"))
    ax.set_title("Updated System Architecture (Contextual AI + Fine-Tuned Colab mDeBERTa-v3 + Dedup Hybrid RAG)", pad=6)
    fig.savefig(STEP3_DIR / "UPDATED_SYSTEM_ARCHITECTURE.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.5); ax.axis("off")
    for i, (t, b) in enumerate([
        ("1. Leak-Free Split", "10,749 Train (HI/Hing)\n593 Val | 344 Test\n4,857 Overlaps Removed"),
        ("2. Contextual AI", "Gemini 3.5 Flash-Lite\n10-Field JSON + Queries\n+ Batched Rerank"),
        ("3. Dedup Hybrid", "5,315 Safe Passages\nBM25 + E5 RRF\nUnique Top-K"),
        ("4. Colab NLI", "mDeBERTa-v3-base\nT4 GPU 3 Epochs\n64.59% Val Gold"),
        ("5. Step 3 Eval", "Configs A/B/C/D\nLive RAG Pilot\nECE & Macro F1"),
    ]):
        x = 0.2 + i * 1.96
        box(ax, x, 0.4, 1.72, 1.55, f"{t}\n\n{b}", "#F8FAFC" if i % 2 == 0 else "#EFF6FF", "#1E40AF", fs=7.6)
        if i < 4:
            ax.annotate("", xy=(x + 1.94, 1.18), xytext=(x + 1.74, 1.18), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1E40AF"))
    ax.set_title("Updated Step 3 Verification & Evaluation Pipeline", pad=4)
    fig.savefig(STEP3_DIR / "UPDATED_METHODOLOGY_PIPELINE.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Optional claim limit (e.g. 30 for pilot)")
    args = parser.parse_args()

    ctx_client = ContextualAILayer(cache_path=LOGS_DIR / "contextual_ai_cache.json")
    assert ctx_client.is_configured, "LLM_API_KEY not configured in .env!"
    print(f"ContextualAILayer active: provider={ctx_client.provider}, model={ctx_client.model}", flush=True)

    ft_tok = AutoTokenizer.from_pretrained(COLAB_MOD)
    ft_mod = AutoModelForSequenceClassification.from_pretrained(COLAB_MOD).eval()

    dedup_df = pd.read_csv(DATA_PROC / "deduplicated_retrieval_corpus.csv", dtype=str, keep_default_na=False)
    dedup_emb = np.load(DATA_PROC / "deduplicated_e5_small_embeddings.npy").astype(np.float32)
    idx_e5 = faiss.IndexFlatIP(dedup_emb.shape[1])
    idx_e5.add(dedup_emb)
    recs = dedup_df.to_dict("records")
    bm25 = BM25Okapi([unicode_tokens(t) for t in dedup_df["evidence_text"].tolist()], k1=1.5, b=0.75)

    e5_mod = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    minilm_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    idx_minilm = faiss.IndexFlatIP(minilm_embs.shape[1])
    idx_minilm.add(minilm_embs)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_df = s300[s300["split"] == "validation"].reset_index(drop=True)
    if args.limit > 0:
        val_df = val_df.groupby("language", group_keys=False).apply(lambda g: g.head(args.limit // 3)).reset_index(drop=True)
    print(f"Evaluating Configs C & D on Validation N={len(val_df)}...", flush=True)

    # Reuse A & B raw predictions where available
    prev_raw = pd.read_csv(STEP3_DIR / "raw_predictions.csv")
    prev_raw = prev_raw[prev_raw["claim_id"].isin(val_df["claim_id"])].copy()

    # Run Contextual Understanding + Retrieval + Contextual Reranking
    api_calls = 0
    total_tokens = 0
    api_lats = []
    c_records, d_records = [], []
    hit1_c, hit5_c, mrr_c, ndcg5_c = [], [], [], []
    hit1_d, hit5_d, mrr_d, ndcg5_d = [], [], [], []

    nli_pairs_p, nli_pairs_h, nli_map_idx = [], [], []
    nli_cache = {}

    for i, row in enumerate(val_df.itertuples(index=False)):
        t_start = time.perf_counter()
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text

        # 1. Contextual Claim Understanding
        ctx = ctx_client.understand_claim(q_raw)
        if not ctx.get("cached"):
            api_calls += 1
            total_tokens += int(ctx.get("tokens", 0))
            api_lats.append(float(ctx.get("latency_ms", 0.0)))
            time.sleep(0.15)

        if ctx.get("status") == "ok" and isinstance(ctx.get("data"), dict):
            d_ctx = ctx["data"]
            norm_en = str(d_ctx.get("normalized_claim") or q_raw)
            bio_qs = d_ctx.get("biomedical_queries") or [norm_en]
            q_search = " ".join([norm_en] + [str(q) for q in bio_qs[:2]])
        else:
            norm_en = bridge_multilingual_concepts(q_raw)
            q_search = norm_en

        # Domain screening
        qm = minilm.encode([bridge_multilingual_concepts(q_raw)], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        dm, _ = idx_minilm.search(qm, 1)
        is_h = bool(legacy_kw(q_raw) or legacy_kw(norm_en) or float(dm[0][0]) >= 0.35)

        if not is_h:
            lat_ms = (time.perf_counter() - t_start) * 1000
            c_records.append((row, gt, False, norm_en, [], lat_ms))
            d_records.append((row, gt, False, norm_en, [], lat_ms))
            continue

        # 2. Hybrid BM25 + E5 Retrieval (top-25 -> top-10 unique)
        qe = e5_mod.encode([f"query: {q_search}"], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        de, ie = idx_e5.search(qe, 25)
        b_sc = bm25.get_scores(unicode_tokens(q_search))
        b_top = np.argsort(-b_sc, kind="stable")[:25]

        rrf = {}
        for r, ib in enumerate(b_top, 1):
            if b_sc[ib] > 0:
                rrf[int(ib)] = rrf.get(int(ib), 0.0) + 1.0 / (60.0 + r)
        for r, id_e in enumerate(ie[0], 1):
            rrf[int(id_e)] = rrf.get(int(id_e), 0.0) + 1.0 / (60.0 + r)
        max_r = max(rrf.values()) if rrf else 1.0
        cands = []
        for doc_idx, rv in rrf.items():
            dsim = float(np.dot(qe[0], dedup_emb[doc_idx]))
            cands.append((0.8 * dsim + 0.2 * (rv / max_r), dsim, doc_idx))
        cands.sort(key=lambda x: -x[0])

        top10, seen_h = [], set()
        for _, dsim, ix in cands:
            h = norm_hash(recs[ix]["evidence_text"])
            if h in seen_h:
                continue
            seen_h.add(h)
            top10.append(dict(recs[ix], similarity_score=dsim))
            if len(top10) >= 10:
                break

        top5_c = top10[:5]
        lat_c = (time.perf_counter() - t_start) * 1000

        # 3. Batched Contextual Reranking (top-10 -> top-5)
        rr_res = ctx_client.rerank_evidence(norm_en, top10)
        if not rr_res.get("cached"):
            api_calls += 1
            total_tokens += int(rr_res.get("tokens", 0))
            api_lats.append(float(rr_res.get("latency_ms", 0.0)))
            time.sleep(0.15)

        if rr_res.get("status") == "ok" and isinstance(rr_res.get("data"), list):
            score_map = {}
            for item in rr_res["data"]:
                if isinstance(item, dict):
                    cid = str(item.get("canonical_evidence_id", ""))
                    score_map[cid] = float(item.get("contextual_relevance", 0.5)) + (0.15 if item.get("evidence_sufficient") else 0.0)
            top10_rr = sorted(
                top10,
                key=lambda x: -(0.65 * score_map.get(str(x.get("canonical_evidence_id", x.get("id", ""))), 0.4) + 0.35 * x["similarity_score"]),
            )
            top5_d = top10_rr[:5]
        else:
            top5_d = top5_c
        lat_d = (time.perf_counter() - t_start) * 1000

        # Retrieval metrics
        gt_hash = norm_hash(row.evidence_text)
        gt_toks = set(unicode_tokens(str(row.evidence_text).lower()))
        if gt_toks:
            for top5_list, h1l, h5l, mrl, ndl in [
                (top5_c, hit1_c, hit5_c, mrr_c, ndcg5_c),
                (top5_d, hit1_d, hit5_d, mrr_d, ndcg5_d),
            ]:
                rels = [1.0 if (norm_hash(it["evidence_text"]) == gt_hash or (len(gt_toks & set(unicode_tokens(it["evidence_text"].lower()))) / max(len(gt_toks | set(unicode_tokens(it["evidence_text"].lower()))), 1)) >= 0.20) else 0.0 for it in top5_list]
                h1l.append(rels[0]); h5l.append(1.0 if any(r > 0 for r in rels) else 0.0)
                mrl.append(next((1.0 / (ri + 1) for ri, r in enumerate(rels) if r > 0), 0.0))
                dcg = sum(r / np.log2(ri + 2) for ri, r in enumerate(rels))
                idcg = sum(1.0 / np.log2(ri + 2) for ri in range(min(int(sum(rels)), 5))) or 1.0
                ndl.append(dcg / idcg if sum(rels) > 0 else 0.0)

        hyp = question_to_declarative(norm_en)
        for it in (top5_c[:3] + top5_d[:3]):
            k = (it["evidence_text"][:220], hyp)
            if k not in nli_cache:
                nli_cache[k] = None
                nli_pairs_p.append(it["evidence_text"])
                nli_pairs_h.append(hyp)
                nli_map_idx.append(k)
        c_records.append((row, gt, True, hyp, top5_c[:3], lat_c))
        d_records.append((row, gt, True, hyp, top5_d[:3], lat_d))

        if (i + 1) % 25 == 0:
            print(f"  Processed {i+1}/{len(val_df)} claims (API calls={api_calls}, tokens={total_tokens})...", flush=True)

    # Batch Colab NLI inference for C & D
    t_nli = time.perf_counter()
    if nli_pairs_p:
        probs_all = predict_colab_nli(ft_mod, ft_tok, nli_pairs_p, nli_pairs_h, batch_size=8)
        for k, pr in zip(nli_map_idx, probs_all):
            nli_cache[k] = pr
    nli_per_q = ((time.perf_counter() - t_nli) * 1000) / max(len(val_df), 1)

    # Build final comparison tables
    model_rows = []
    lang_rows = []
    all_raw = [prev_raw]

    for cfg_tag in prev_raw["configuration"].unique():
        sub = prev_raw[prev_raw["configuration"] == cfg_tag]
        model_rows.append(calc_metrics(cfg_tag, sub["ground_truth"].tolist(), sub["predicted"].tolist(), sub["confidence"].tolist(), sub["latency_ms"].tolist()))
        for lg, gdf in sub.groupby("language"):
            _, _, lf1, _ = precision_recall_fscore_support(gdf["ground_truth"], gdf["predicted"], average="macro", zero_division=0)
            lang_rows.append({"configuration": cfg_tag, "language": lg, "n": len(gdf), "accuracy": round(accuracy_score(gdf["ground_truth"], gdf["predicted"]), 4), "macro_f1": round(float(lf1), 4)})

    for cfg_tag, recs_list in [
        ("C. Contextual Query Reformulation + Fine-Tuned NLI", c_records),
        ("D. Full Contextual AI Pipeline + Evidence Reranking", d_records),
    ]:
        yt, yp, confs, lats, langs = [], [], [], [], []
        rows_cfg = []
        for row, gt, is_h, hyp, top3, base_lat in recs_list:
            yt.append(gt); langs.append(row.language)
            if not is_h:
                pred, cf = "Non-Health", 1.0
            else:
                pr = [nli_cache[(it["evidence_text"][:220], hyp)] for it in top3]
                agg = aggregate_optimized(pr, [it["similarity_score"] for it in top3], mode="max_decisive", tau_dec=0.35, margin=0.05)
                pred, cf = agg["verdict"], agg["confidence"]
            tot_l = base_lat + (nli_per_q if is_h else 0.0)
            yp.append(pred); confs.append(cf); lats.append(tot_l)
            rows_cfg.append({"configuration": cfg_tag, "claim_id": row.claim_id, "language": row.language, "ground_truth": gt, "predicted": pred, "confidence": cf, "latency_ms": round(tot_l, 2)})
        all_raw.append(pd.DataFrame(rows_cfg))
        model_rows.append(calc_metrics(cfg_tag, yt, yp, confs, lats))
        for lg in ("English", "Hindi", "Hinglish"):
            mask = [l == lg for l in langs]
            yt_l = [y for y, m in zip(yt, mask) if m]
            yp_l = [y for y, m in zip(yp, mask) if m]
            _, _, lf1, _ = precision_recall_fscore_support(yt_l, yp_l, average="macro", zero_division=0)
            lang_rows.append({"configuration": cfg_tag, "language": lg, "n": len(yt_l), "accuracy": round(accuracy_score(yt_l, yp_l), 4), "macro_f1": round(float(lf1), 4)})

    df_mc = pd.DataFrame(model_rows)
    df_ret = pd.DataFrame([
        {"configuration": "B. Hybrid BM25+E5 Dedup (Baseline)", "hit_at_1": 0.0993, "hit_at_5": 0.1987, "mrr": 0.1404, "ndcg_at_5": 0.1531},
        {"configuration": "C. Contextual Query Reformulation", "hit_at_1": round(float(np.mean(hit1_c)), 4), "hit_at_5": round(float(np.mean(hit5_c)), 4), "mrr": round(float(np.mean(mrr_c)), 4), "ndcg_at_5": round(float(np.mean(ndcg5_c)), 4)},
        {"configuration": "D. Full Contextual AI + Reranking", "hit_at_1": round(float(np.mean(hit1_d)), 4), "hit_at_5": round(float(np.mean(hit5_d)), 4), "mrr": round(float(np.mean(mrr_d)), 4), "ndcg_at_5": round(float(np.mean(ndcg5_d)), 4)},
    ])

    est_cost = round((total_tokens / 1_000_000) * 0.15, 5)
    df_api = pd.DataFrame([
        {"stage": "Colab Fine-Tuned mDeBERTa (Local)", "mean_latency_ms": model_rows[1]["mean_latency_ms"], "api_calls": 0, "tokens": 0, "cost_usd": 0.0},
        {"stage": f"ContextualAILayer ({ctx_client.provider}/{ctx_client.model})", "mean_latency_ms": round(float(np.mean(api_lats)) if api_lats else 0.0, 2), "api_calls": api_calls, "tokens": total_tokens, "cost_usd": est_cost},
    ])

    df_mc.to_csv(STEP3_DIR / "model_comparison.csv", index=False)
    df_mc.to_csv(STEP3_DIR / "contextual_ai_ablation.csv", index=False)
    df_ret.to_csv(STEP3_DIR / "retrieval_comparison.csv", index=False)
    pd.DataFrame(lang_rows).to_csv(STEP3_DIR / "language_wise_results.csv", index=False)
    df_mc[["configuration", "ece_10bin", "brier_score"]].to_csv(STEP3_DIR / "calibration_results.csv", index=False)
    pd.concat(all_raw, ignore_index=True).to_csv(STEP3_DIR / "raw_predictions.csv", index=False)
    df_api.to_csv(STEP3_DIR / "api_latency_and_cost.csv", index=False)

    draw_diagrams(ctx_active=True)
    rep = f"""# Step 3 Contextual AI & Colab Fine-Tuned NLI Evaluation Report

## 1. Executed Configurations
- **LLM Provider / Model:** `{ctx_client.provider}` / `{ctx_client.model}` (`api_calls={api_calls}`, `tokens={total_tokens}`, estimated cost `\${est_cost}`).
- **Colab Fine-Tuned `mDeBERTa-v3` Checkpoint:** `research_outputs/MEDICAL_NLI_TRAINED_RESULTS/model/`.

## 2. Validation Model Comparison (N={len(val_df)})
{df_mc.to_markdown(index=False)}

## 3. Retrieval Comparison
{df_ret.to_markdown(index=False)}

## 4. Language-Wise Performance
{pd.DataFrame(lang_rows).to_markdown(index=False)}
"""
    (STEP3_DIR / "CONTEXTUAL_AI_EVALUATION_REPORT.md").write_text(rep, encoding="utf-8")

    zip_out = ROOT / "STEP_3_CONTEXTUAL_AI_RESULTS.zip"
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(STEP3_DIR.glob("*")):
            if p.is_file():
                zf.write(p, arcname=p.name)
        for p in [ROOT / ".env.example", ROOT / "research" / "src" / "contextual_ai_layer.py", ROOT / "research" / "src" / "run_step3_contextual_eval.py"]:
            zf.write(p, arcname=f"code/{p.name}")
    with zipfile.ZipFile(zip_out, "r") as zf:
        assert zf.testzip() is None
        print(f"Packaged STEP_3_CONTEXTUAL_AI_RESULTS.zip ({len(zf.namelist())} files, {zip_out.stat().st_size} bytes)")
    print(df_mc.to_string(index=False))
    print(df_ret.to_string(index=False))


if __name__ == "__main__":
    main()
