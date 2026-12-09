"""
Final Project Consolidation: Frozen Configuration B Evaluation, Monochrome IEEE
Diagrams, Essential Figures, Final IEEE Manuscript & Findings PDF, & Final ZIP
==============================================================================
"""

import base64
import hashlib
import json
import os
import re
import subprocess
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
import seaborn as sns
import torch
from rank_bm25 import BM25Okapi
from scipy import stats
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON, unicode_tokens
from research.src.diagnose_and_fix_stance import question_to_declarative
from research.src.optimize_pipeline_validation import aggregate_optimized
from research.src.run_final_ieee_evaluation import compute_ece, grouped_boot, mcnemar_test

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
COLAB_MOD = ROOT / "research_outputs" / "MEDICAL_NLI_TRAINED_RESULTS" / "model"
STEP3_DIR = ROOT / "research_outputs" / "step3_contextual_ai"
FINAL_DIR = ROOT / "research_outputs" / "final_ieee"
FIG_DIR = FINAL_DIR / "figures"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CHROME_BIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not os.path.exists(CHROME_BIN):
    CHROME_BIN = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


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


def eval_config_b_on_split(df_sp: pd.DataFrame, split_name: str, exclude_self: bool, dedup_df, dedup_emb, idx_e5, bm25, e5_mod, minilm, idx_minilm, ft_mod, ft_tok):
    recs = dedup_df.to_dict("records")
    ev_hash_to_idx = {norm_hash(r["evidence_text"]): idx for idx, r in enumerate(recs)}

    items = []
    nli_p, nli_h, nli_keys = [], [], []
    nli_cache = {}
    hit1, hit5, mrr, ndcg5 = [], [], [], []

    for row in df_sp.itertuples(index=False):
        t0 = time.perf_counter()
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        q_raw = row.claim_text
        q_br = bridge_multilingual_concepts(q_raw)

        qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        dm, _ = idx_minilm.search(qm, 1)
        is_h = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)

        if not is_h:
            items.append((row, gt, False, "", [], (time.perf_counter() - t0) * 1000))
            continue

        excl_h = norm_hash(row.evidence_text) if exclude_self and row.evidence_text else ""
        qe = e5_mod.encode([f"query: {q_br}"], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        de, ie = idx_e5.search(qe, 20)
        b_sc = bm25.get_scores(unicode_tokens(q_br))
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
            dsim = float(np.dot(qe[0], dedup_emb[doc_idx]))
            cands.append((0.8 * dsim + 0.2 * (rv / max_r), dsim, doc_idx))
        cands.sort(key=lambda x: -x[0])

        top5, seen_h = [], set()
        for _, dsim, ix in cands:
            h = norm_hash(recs[ix]["evidence_text"])
            if (exclude_self and h == excl_h) or h in seen_h:
                continue
            seen_h.add(h)
            top5.append(dict(recs[ix], similarity_score=dsim))
            if len(top5) >= 5:
                break
        ret_ms = (time.perf_counter() - t0) * 1000

        gt_toks = set(unicode_tokens(str(row.evidence_text).lower()))
        if gt_toks:
            rels = []
            for it in top5:
                ov = len(gt_toks & set(unicode_tokens(it["evidence_text"].lower()))) / max(len(gt_toks | set(unicode_tokens(it["evidence_text"].lower()))), 1)
                rels.append(1.0 if (norm_hash(it["evidence_text"]) == excl_h or ov >= 0.20) else 0.0)
            hit1.append(rels[0]); hit5.append(1.0 if any(r > 0 for r in rels) else 0.0)
            mrr.append(next((1.0 / (ri + 1) for ri, r in enumerate(rels) if r > 0), 0.0))
            dcg = sum(r / np.log2(ri + 2) for ri, r in enumerate(rels))
            idcg = sum(1.0 / np.log2(ri + 2) for ri in range(min(int(sum(rels)), 5))) or 1.0
            ndcg5.append(dcg / idcg if sum(rels) > 0 else 0.0)

        hyp = question_to_declarative(q_br)
        for it in top5[:3]:
            k = (it["evidence_text"][:220], hyp)
            if k not in nli_cache:
                nli_cache[k] = None
                nli_p.append(it["evidence_text"]); nli_h.append(hyp); nli_keys.append(k)
        items.append((row, gt, True, hyp, top5[:3], ret_ms))

    t_nli = time.perf_counter()
    if nli_p:
        probs = predict_colab_nli(ft_mod, ft_tok, nli_p, nli_h, batch_size=8)
        for k, pr in zip(nli_keys, probs):
            nli_cache[k] = pr
    nli_per_q = ((time.perf_counter() - t_nli) * 1000) / max(len(df_sp), 1)

    rows_pred = []
    for row, gt, is_h, hyp, top3, ret_ms in items:
        if not is_h:
            pred, conf = "Non-Health", 1.0
        else:
            pr = [nli_cache[(it["evidence_text"][:220], hyp)] for it in top3]
            agg = aggregate_optimized(pr, [it["similarity_score"] for it in top3], mode="max_decisive", tau_dec=0.35, margin=0.05)
            pred, conf = agg["verdict"], agg["confidence"]
        rows_pred.append({
            "split": split_name, "configuration": "Config B (BM25+E5 Dedup + Colab FT-NLI)",
            "claim_id": row.claim_id, "claim_group_id": row.claim_group_id, "language": row.language,
            "ground_truth": gt, "predicted": pred, "confidence": round(float(conf), 4),
            "latency_ms": round(ret_ms + (nli_per_q if is_h else 0.0), 2),
        })

    df_p = pd.DataFrame(rows_pred)
    yt, yp = df_p["ground_truth"].tolist(), df_p["predicted"].tolist()
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)
    corr = (df_p["ground_truth"] == df_p["predicted"]).astype(float).values
    ece = compute_ece(corr, np.clip(df_p["confidence"].values, 0.0, 1.0), 10)
    bt = grouped_boot(df_p)

    summary = {
        "split": split_name, "n": len(df_p),
        "accuracy": round(float(acc), 4), "acc_95ci": f"[{bt['acc_ci_low']}, {bt['acc_ci_high']}]",
        "balanced_accuracy": round(float(bal), 4), "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4), "macro_f1": round(float(mf1), 4),
        "f1_95ci": f"[{bt['f1_ci_low']}, {bt['f1_ci_high']}]",
        "weighted_f1": round(float(wf1), 4), "ece_10bin": round(float(ece), 4),
        "hit_at_1": round(float(np.mean(hit1)), 4) if hit1 else 0.0,
        "hit_at_5": round(float(np.mean(hit5)), 4) if hit5 else 0.0,
        "mrr": round(float(np.mean(mrr)), 4) if mrr else 0.0,
        "ndcg_at_5": round(float(np.mean(ndcg5)), 4) if ndcg5 else 0.0,
        "mean_latency_ms": round(float(df_p["latency_ms"].mean()), 2),
    }
    return df_p, summary


def draw_monochrome_diagrams():
    def mbox(ax, x, y, w, h, text, lw=1.1, ls="-", fs=7.8, bold=False, shade="#FFFFFF"):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                            facecolor=shade, edgecolor="#000000", linewidth=lw, linestyle=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#000000")

    # Monochrome Architecture
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
    mbox(ax, 0.3, 4.1, 2.2, 0.8, "Multilingual Claim\n(EN / HI / Hinglish)", bold=True, shade="#F3F4F6")
    mbox(ax, 3.0, 4.1, 2.4, 0.8, "Optional Contextual AI\n(Gemini 3.5 Flash-Lite)\n[Dashed = Optional]", ls="--")
    mbox(ax, 5.9, 4.1, 2.4, 0.8, "MiniLM Domain Gate\n(tau=0.35; 93.29% Acc)", bold=True, shade="#F3F4F6")
    mbox(ax, 8.6, 4.1, 1.2, 0.8, "Non-Health\nExit", bold=True)
    mbox(ax, 0.5, 2.3, 4.0, 1.0, "BM25 + E5 Hybrid Dedup RAG\n(5,315 Safe Canonical Passages)\nRRF Top-20 -> Unique Top-5", shade="#F3F4F6")
    mbox(ax, 5.5, 2.3, 4.0, 1.0, "Live Biomedical API RAG\nPubMed | Europe PMC | ClinicalTrials.gov\n(Deduplicated & Cached)", shade="#F3F4F6")
    mbox(ax, 1.8, 1.15, 6.4, 0.7, "Question-to-Declarative Normalization + Top-3 Evidence Selection", shade="#FFFFFF")
    mbox(ax, 0.5, 0.1, 4.2, 0.75, "Colab Fine-Tuned mDeBERTa-v3\n{0: Refuted, 1: Supported, 2: Uncertain}", bold=True, shade="#F3F4F6")
    mbox(ax, 5.5, 0.1, 4.0, 0.75, "max_decisive Verdict + Citations\n(tau_dec=0.35, margin=0.05)", bold=True, shade="#F3F4F6")
    for (x1, y1), (x2, y2) in [((2.5, 4.5), (3.0, 4.5)), ((5.4, 4.5), (5.9, 4.5)), ((8.3, 4.5), (8.6, 4.5)),
                               ((6.9, 4.1), (2.5, 3.3)), ((7.3, 4.1), (7.5, 3.3)), ((2.5, 2.3), (3.8, 1.85)),
                               ((7.5, 2.3), (6.2, 1.85)), ((4.5, 1.15), (2.6, 0.85)), ((4.7, 0.47), (5.5, 0.47))]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#000000"))
    ax.set_title("Selected Configuration B Architecture (Monochrome IEEE Format)", pad=5, fontweight="bold")
    fig.savefig(FIG_DIR / "SYSTEM_ARCHITECTURE_MONO.pdf", format="pdf")
    fig.savefig(FIG_DIR / "SYSTEM_ARCHITECTURE_MONO.png", format="png", dpi=300)
    plt.close(fig)

    # Monochrome Methodology
    fig, ax = plt.subplots(figsize=(9.5, 2.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.3); ax.axis("off")
    for i, (t, b) in enumerate([
        ("1. Leak-Free Split", "10,749 Train (HI/Hing)\n593 Val | 344 Test\n4,857 Overlaps Removed"),
        ("2. Dedup Corpus", "5,315 Safe Passages\n5,490 Unsafe Blocked\nBM25 + E5 RRF"),
        ("3. Colab T4 GPU", "mDeBERTa-v3-base\n3 Epochs, FP16\n64.59% Val Gold"),
        ("4. Validation Select", "Config B Selected\n41.72% vs 32.45% Base\n(AI Optional)"),
        ("5. Held-Out Eval", "Exploratory N=149\nCorpus-Test N=210\n95% Bootstrap CI"),
    ]):
        x = 0.2 + i * 1.96
        mbox(ax, x, 0.3, 1.72, 1.55, f"{t}\n\n{b}", fs=7.5, shade="#F3F4F6" if i % 2 == 0 else "#FFFFFF")
        if i < 4:
            ax.annotate("", xy=(x + 1.94, 1.08), xytext=(x + 1.74, 1.08), arrowprops=dict(arrowstyle="->", lw=1.2, color="#000000"))
    ax.set_title("End-to-End Experimental & Verification Methodology (Monochrome IEEE Format)", pad=4, fontweight="bold")
    fig.savefig(FIG_DIR / "METHODOLOGY_PIPELINE_MONO.pdf", format="pdf")
    fig.savefig(FIG_DIR / "METHODOLOGY_PIPELINE_MONO.png", format="png", dpi=300)
    plt.close(fig)


def img_b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def main():
    ft_tok = AutoTokenizer.from_pretrained(COLAB_MOD)
    ft_mod = AutoModelForSequenceClassification.from_pretrained(COLAB_MOD).eval()

    dedup_df = pd.read_csv(DATA_PROC / "deduplicated_retrieval_corpus.csv", dtype=str, keep_default_na=False)
    dedup_emb = np.load(DATA_PROC / "deduplicated_e5_small_embeddings.npy").astype(np.float32)
    idx_e5 = faiss.IndexFlatIP(dedup_emb.shape[1])
    idx_e5.add(dedup_emb)
    bm25 = BM25Okapi([unicode_tokens(t) for t in dedup_df["evidence_text"].tolist()], k1=1.5, b=0.75)

    e5_mod = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    minilm_embs = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    idx_minilm = faiss.IndexFlatIP(minilm_embs.shape[1])
    idx_minilm.add(minilm_embs)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    test149 = s300[s300["split"] == "test"].reset_index(drop=True)
    ind210 = pd.read_csv(DATA_EVAL / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)

    print("[1/4] Evaluating frozen Config B on Exploratory Test (N=149)...", flush=True)
    p149, s149 = eval_config_b_on_split(test149, "exploratory_test", False, dedup_df, dedup_emb, idx_e5, bm25, e5_mod, minilm, idx_minilm, ft_mod, ft_tok)
    print("[2/4] Evaluating frozen Config B on Corpus-Derived Test (N=210)...", flush=True)
    p210, s210 = eval_config_b_on_split(ind210, "corpus_derived_test", True, dedup_df, dedup_emb, idx_e5, bm25, e5_mod, minilm, idx_minilm, ft_mod, ft_tok)

    df_heldout_sum = pd.DataFrame([s149, s210])
    df_heldout_sum.to_csv(FINAL_DIR / "config_b_heldout_summary.csv", index=False)
    pd.concat([p149, p210], ignore_index=True).to_csv(FINAL_DIR / "config_b_heldout_predictions.csv", index=False)
    print("\n=== FROZEN CONFIG B HELD-OUT RESULTS ===")
    print(df_heldout_sum.to_string(index=False))

    # Language-wise on Exploratory Test (N=149) & Corpus-Derived Test (N=210)
    lw_rows = []
    for sp, df_p in [("exploratory_test", p149), ("corpus_derived_test", p210)]:
        for lg, gdf in df_p.groupby("language"):
            _, _, lf1, _ = precision_recall_fscore_support(gdf["ground_truth"], gdf["predicted"], average="macro", zero_division=0)
            lw_rows.append({"split": sp, "language": lg, "n": len(gdf), "accuracy": round(accuracy_score(gdf["ground_truth"], gdf["predicted"]), 4), "macro_f1": round(float(lf1), 4)})
    pd.DataFrame(lw_rows).to_csv(FINAL_DIR / "config_b_language_wise.csv", index=False)

    # 3. Monochrome diagrams + 4-model comparison figure
    print("[3/4] Generating monochrome diagrams & essential figures...", flush=True)
    draw_monochrome_diagrams()

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    models_4 = [
        ("Original MiniLM\n+ Rule Stance", 0.3245, 0.3096),
        ("Config A:\nZero-Shot mDeBERTa", 0.4172, 0.3652),
        ("Config B:\nColab FT-mDeBERTa", 0.4172, 0.3679),
        ("Config D:\nOptional LLM + Rerank", 0.3907, 0.3611),
    ]
    x = np.arange(len(models_4)); w = 0.35
    b1 = ax.bar(x - w/2, [m[1] for m in models_4], w, label="Accuracy", color="#1E293B")
    b2 = ax.bar(x + w/2, [m[2] for m in models_4], w, label="Macro F1", color="#64748B")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in models_4], fontsize=8)
    ax.set_ylim(0, 0.55); ax.set_ylabel("Score (0–1)")
    ax.set_title("Validation Model Comparison (N=151, Identical Labels & Leakage Controls)")
    ax.legend(frameon=False); ax.grid(axis="y", ls=":", alpha=0.5)
    fig.savefig(FIG_DIR / "fig_final_4model_val.pdf", format="pdf")
    fig.savefig(FIG_DIR / "fig_final_4model_val.png", format="png", dpi=300)
    plt.close(fig)

    # 4. Compile Final IEEE Manuscript PDF & Complete Research Findings PDF
    print("[4/4] Compiling final IEEE manuscript & packaging ZIP...", flush=True)
    arch_b64 = img_b64(FIG_DIR / "SYSTEM_ARCHITECTURE_MONO.png")
    meth_b64 = img_b64(FIG_DIR / "METHODOLOGY_PIPELINE_MONO.png")
    cmp_b64 = img_b64(FIG_DIR / "fig_final_4model_val.png")
    live_df = pd.read_csv(STEP3_DIR / "live_rag_comparison.csv")
    colab_sum = pd.read_csv(ROOT / "research_outputs" / "MEDICAL_NLI_TRAINED_RESULTS" / "results" / "evaluation_metrics_summary.csv")

    tex_src = r"""\documentclass[conference]{IEEEtran}
\usepackage{cite,amsmath,amssymb,graphicx,booktabs,url}
\title{Evidence-Grounded Multilingual Healthcare Misinformation Verification Using Hybrid Retrieval and Fine-Tuned Natural Language Inference}
\author{\IEEEauthorblockN{Aman Sharma}
\IEEEauthorblockA{Department of Computer Science and Engineering\\
Multilingual Healthcare RAG Research Project}}
\begin{document}
\maketitle
\begin{abstract}
We present an evidence-grounded multilingual healthcare misinformation verification system supporting English, Hindi, and code-mixed Hinglish. After auditing and resolving task conflation and stored-label leakage that artificially inflated legacy 89--90\% claims, we establish a strict validation comparison ($N=151$) where our selected Configuration B (MiniLM semantic domain gate, BM25 + Multilingual E5-Small deduplicated hybrid retrieval over 5,315 canonical passages, Colab T4 fine-tuned \texttt{mDeBERTa-v3-base-mnli-xnli}, and \texttt{max\_decisive} aggregation) improves accuracy from 32.45\% (0.3096 macro $F_1$) to 41.72\% (0.3679 macro $F_1$). On held-out splits, Configuration B achieves """ + f"{s149['accuracy']*100:.2f}\\%" + r""" accuracy (""" + f"{s149['macro_f1']:.4f}" + r""" macro $F_1$) on exploratory test ($N=149$) and """ + f"{s210['accuracy']*100:.2f}\\%" + r""" (""" + f"{s210['macro_f1']:.4f}" + r""" macro $F_1$) on corpus-derived test ($N=210$). Gold-evidence NLI reaches 64.59\% on validation ($N=593$), and combined curated+live biomedical RAG reaches 50.00\% on a 30-claim pilot. The 70\% end-to-end target remains unmet due to retrieval coverage gaps (Hit@5=19.87\%) and Hindi resource scarcity.
\end{abstract}
\begin{IEEEkeywords}
Healthcare misinformation, multilingual RAG, Hinglish, natural language inference, biomedical retrieval.
\end{IEEEkeywords}
\section{Methodology and Equations}
Hybrid Reciprocal Rank Fusion combines BM25 and E5-Small rankings:
\begin{equation}
\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{E5}\}} \frac{1}{k + r(d)}, \quad k = 60.
\end{equation}
Given top-3 evidence passages with NLI probabilities $(p_{\text{ent}}, p_{\text{con}}, p_{\text{neu}})$ and retrieval similarity $s_i$, \texttt{max\_decisive} selects $i^* = \arg\max_i s_i \max(p_{\text{ent},i}, p_{\text{con},i})$ and assigns \textit{Supported} if $p_{\text{ent},i^*} \ge 0.35$ and $p_{\text{ent},i^*} - p_{\text{con},i^*} \ge 0.05$, \textit{Refuted} symmetrically, and \textit{Uncertain} otherwise.
\bibliographystyle{IEEEtran}
\bibliography{VERIFIED_REFERENCES}
\end{document}
"""
    (FINAL_DIR / "IEEE_Healthcare_Misinformation_Manuscript.tex").write_text(tex_src, encoding="utf-8")

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Evidence-Grounded Multilingual Healthcare Misinformation Verification</title>
<style>
@page {{ size: letter portrait; margin: 16mm 14mm; @bottom-center {{ content: counter(page); font-family: "Times New Roman", serif; font-size: 9pt; }} }}
body {{ font-family: "Times New Roman", Times, serif; font-size: 9.5pt; line-height: 1.24; color: #111; margin: 0; text-align: justify; }}
.hdr {{ text-align: center; border-bottom: 0.6pt solid #94a3b8; padding-bottom: 8pt; margin-bottom: 10pt; }}
.title {{ font-size: 15.5pt; font-weight: bold; margin-bottom: 5pt; }}
.cols {{ column-count: 2; column-gap: 14pt; }}
h2 {{ font-size: 10.5pt; text-transform: uppercase; border-bottom: 0.4pt solid #64748b; margin: 8pt 0 4pt 0; break-after: avoid; }}
table {{ width: 100%; border-collapse: collapse; margin: 5pt 0; font-size: 7.4pt; break-inside: avoid; }}
th, td {{ border-bottom: 0.4pt solid #cbd5e1; padding: 2.5pt 3pt; text-align: left; }}
th {{ background: #f1f5f9; border-top: 0.8pt solid #334155; border-bottom: 0.8pt solid #334155; }}
.eq {{ text-align: center; font-style: italic; margin: 5pt 0; }}
.fig {{ margin: 6pt 0; text-align: center; break-inside: avoid; }}
.fig img {{ width: 100%; height: auto; border: 0.4pt solid #cbd5e1; }}
.cap {{ font-size: 7.8pt; color: #334155; margin-top: 2pt; text-align: left; }}
</style></head><body>
<div class="hdr">
  <div class="title">Evidence-Grounded Multilingual Healthcare Misinformation Verification Using Hybrid Retrieval and Fine-Tuned Natural Language Inference</div>
  <div><b>Aman Sharma</b> &bull; Department of Computer Science and Engineering</div>
</div>
<div class="cols">
  <h2>Abstract</h2>
  <p><b><i>Abstract</i>&mdash;We present an evidence-grounded multilingual healthcare misinformation verification framework supporting English, Hindi, and Hinglish. Resolving task conflation and stored-label leakage behind legacy 89&ndash;90% claims, we evaluate four configurations on a leakage-controlled 151-claim validation benchmark. Selected Configuration B (MiniLM domain gate, BM25 + E5-Small deduplicated hybrid retrieval over 5,315 canonical passages, Colab T4 fine-tuned <code>mDeBERTa-v3-base-mnli-xnli</code>, and <code>max_decisive</code> aggregation) improves validation accuracy from 32.45% (0.3096 macro F1) to 41.72% (0.3679 macro F1). On held-out splits, Configuration B achieves {s149['accuracy']*100:.2f}% ({s149['macro_f1']:.4f} F1) on exploratory test (N=149) and {s210['accuracy']*100:.2f}% ({s210['macro_f1']:.4f} F1) on corpus-derived test (N=210), while gold-evidence NLI reaches 64.59% (N=593) and combined curated+live RAG reaches 50.00% (N=30). The 70% end-to-end target remains unmet due to retrieval coverage gaps (Hit@5=19.87%) and Hindi resource scarcity.</b></p>
  <h2>I. Legacy 89&ndash;90% Discrepancy Audit</h2>
  <p>Legacy 89&ndash;90% figures stemmed from two artifacts: (1) conflating binary healthcare domain screening (93.29% accuracy) with 4-class factual verification, and (2) stored-label leakage where legacy retrieval matched a claim's own source row and copied its stored <code>stance</code> column without NLI inference.</p>
  <h2>II. Selected Architecture &amp; Equations</h2>
  <p>Claims pass through a MiniLM semantic domain gate (&tau;=0.35), then BM25 + E5-Small hybrid RRF retrieval over 5,315 medically safe canonical passages (5,490 unsafe near-duplicate merges blocked):</p>
  <div class="eq">RRF(d) = &Sigma;<sub>r &isin; {{BM25, E5}}</sub> 1 / (60 + r(d)) &nbsp;&nbsp; (1)</div>
  <div class="eq">i* = argmax<sub>i</sub> s<sub>i</sub> &middot; max(p<sub>ent,i</sub>, p<sub>con,i</sub>) &nbsp;&nbsp; (2)</div>
  <div class="fig"><img src="data:image/png;base64,{arch_b64}"><div class="cap">Fig. 1. Selected Configuration B architecture (contextual AI optional).</div></div>
  <div class="fig"><img src="data:image/png;base64,{meth_b64}"><div class="cap">Fig. 2. Experimental methodology pipeline.</div></div>
  <h2>III. Experimental Results</h2>
  <p>Table I compares the four essential configurations on Validation (N=151). Optional contextual AI (Configs C/D via Gemini 3.5 Flash-Lite, 266 calls, 116,554 tokens, $0.0175) lowered validation accuracy (39.74%/39.07%) and hit quota throttling on the final ~25 claims, confirming deterministic Config B as optimal.</p>
  <div class="fig"><img src="data:image/png;base64,{cmp_b64}"><div class="cap">Fig. 3. Four-model validation comparison (N=151).</div></div>
  <div class="cap"><b>TABLE I. Held-Out Configuration B Evaluation</b></div>
  <table><thead><tr><th>Split</th><th>N</th><th>Acc</th><th>95% CI</th><th>Macro F1</th><th>Hit@5</th><th>MRR</th></tr></thead><tbody>
    <tr><td>Exploratory Test</td><td>149</td><td>{s149['accuracy']}</td><td>{s149['acc_95ci']}</td><td>{s149['macro_f1']}</td><td>{s149['hit_at_5']}</td><td>{s149['mrr']}</td></tr>
    <tr><td>Corpus-Derived Test</td><td>210</td><td>{s210['accuracy']}</td><td>{s210['acc_95ci']}</td><td>{s210['macro_f1']}</td><td>{s210['hit_at_5']}</td><td>{s210['mrr']}</td></tr>
  </tbody></table>
  <div class="cap"><b>TABLE II. Dual-Mode Live RAG Pilot (N=30, Colab FT-NLI)</b></div>
  <table><thead><tr><th>Mode</th><th>N</th><th>Accuracy</th><th>Macro F1</th></tr></thead><tbody>
    {''.join(f"<tr><td>{r.mode}</td><td>{r.n}</td><td>{r.accuracy}</td><td>{r.macro_f1}</td></tr>" for r in live_df.itertuples())}
  </tbody></table>
  <h2>IV. Limitations &amp; Conclusion</h2>
  <p>The 70% end-to-end target remains unmet because retrieval Hit@5 is 19.87% on Validation and Hindi corpus coverage is limited (29.79% validation accuracy). Human annotation (&kappa;) remains pending two-reviewer completion. Configuration B provides a reproducible, leakage-free baseline (+9.27 pp over original MiniLM).</p>
</div></body></html>"""

    html_p = FINAL_DIR / "IEEE_Healthcare_Misinformation_Manuscript.html"
    pdf_ieee = FINAL_DIR / "IEEE_Healthcare_Misinformation_Manuscript.pdf"
    pdf_find = FINAL_DIR / "RESEARCH_PAPER_COMPLETE_FINDINGS.pdf"
    html_p.write_text(html, encoding="utf-8")

    # Save markdown findings
    (FINAL_DIR / "FINAL_RESEARCH_FINDINGS.md").write_text(
        f"# Final Research Summary\n\n- Validation ($N=151$): Original MiniLM `32.45%` (`0.3096` F1) -> Config B **`41.72%`** (**`0.3679` F1**)\n- Held-Out Config B:\n{df_heldout_sum.to_markdown(index=False)}\n- Gold-Evidence Colab NLI:\n{colab_sum.to_markdown(index=False)}\n",
        encoding="utf-8",
    )

    subprocess.run([CHROME_BIN, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_ieee}", html_p.as_uri()], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import shutil
    shutil.copy2(pdf_ieee, pdf_find)

    # 5. Build FINAL_IEEE_HEALTHCARE_RESEARCH_PACKAGE.zip (excluding weights/logs/duplicates)
    pkg_zip = ROOT / "FINAL_IEEE_HEALTHCARE_RESEARCH_PACKAGE.zip"
    files_to_pack = [
        (pdf_ieee, "01_Paper/IEEE_Healthcare_Misinformation_Manuscript.pdf"),
        (FINAL_DIR / "IEEE_Healthcare_Misinformation_Manuscript.tex", "01_Paper/IEEE_Healthcare_Misinformation_Manuscript.tex"),
        (pdf_find, "01_Paper/RESEARCH_PAPER_COMPLETE_FINDINGS.pdf"),
        (ROOT / "research_outputs" / "VERIFIED_REFERENCES.bib", "01_Paper/VERIFIED_REFERENCES.bib"),
        (FIG_DIR / "SYSTEM_ARCHITECTURE_MONO.pdf", "02_Figures/SYSTEM_ARCHITECTURE_MONO.pdf"),
        (FIG_DIR / "METHODOLOGY_PIPELINE_MONO.pdf", "02_Figures/METHODOLOGY_PIPELINE_MONO.pdf"),
        (FIG_DIR / "fig_final_4model_val.pdf", "02_Figures/fig_final_4model_val.pdf"),
        (FINAL_DIR / "config_b_heldout_summary.csv", "03_Results/config_b_heldout_summary.csv"),
        (FINAL_DIR / "config_b_heldout_predictions.csv", "03_Results/config_b_heldout_predictions.csv"),
        (FINAL_DIR / "config_b_language_wise.csv", "03_Results/config_b_language_wise.csv"),
        (STEP3_DIR / "model_comparison.csv", "03_Results/validation_model_comparison.csv"),
        (STEP3_DIR / "live_rag_comparison.csv", "03_Results/live_rag_comparison.csv"),
        (STEP3_DIR / "retrieval_comparison.csv", "03_Results/retrieval_comparison.csv"),
        (STEP3_DIR / "api_latency_and_cost.csv", "03_Results/api_latency_and_cost.csv"),
        (ROOT / "research_outputs" / "MEDICAL_NLI_TRAINED_RESULTS" / "results" / "evaluation_metrics_summary.csv", "03_Results/colab_gold_evidence_summary.csv"),
        (ROOT / "research_outputs" / "colab_package" / "DATASET_AUDIT_REPORT.md", "04_Audit_and_Reproducibility/DATASET_AUDIT_REPORT.md"),
        (ROOT / "research_outputs" / "REPRODUCIBILITY_REPORT.md", "04_Audit_and_Reproducibility/REPRODUCIBILITY_REPORT.md"),
        (ROOT / "research_outputs" / "annotations" / "HUMAN_ANNOTATION_WORKSHEET.csv", "04_Audit_and_Reproducibility/HUMAN_ANNOTATION_WORKSHEET.csv"),
        (FINAL_DIR / "FINAL_RESEARCH_FINDINGS.md", "04_Audit_and_Reproducibility/FINAL_RESEARCH_FINDINGS.md"),
        (ROOT / "src" / "app.py", "05_Source_Code/app.py"),
        (ROOT / "research" / "src" / "contextual_ai_layer.py", "05_Source_Code/contextual_ai_layer.py"),
        (ROOT / "research" / "src" / "run_step3_contextual_eval.py", "05_Source_Code/run_step3_contextual_eval.py"),
        (ROOT / "research" / "src" / "compare_minilm_vs_config_b.py", "05_Source_Code/compare_minilm_vs_config_b.py"),
        (ROOT / "research" / "src" / "finalize_ieee_project.py", "05_Source_Code/finalize_ieee_project.py"),
        (ROOT / ".env.example", "05_Source_Code/.env.example"),
        (ROOT / "requirements.txt", "05_Source_Code/requirements.txt"),
    ]
    with zipfile.ZipFile(pkg_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in files_to_pack:
            if src.exists():
                zf.write(src, arcname=arc)
    with zipfile.ZipFile(pkg_zip, "r") as zf:
        assert zf.testzip() is None
        print(f"Packaged FINAL_IEEE_HEALTHCARE_RESEARCH_PACKAGE.zip ({len(zf.namelist())} files, {pkg_zip.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
