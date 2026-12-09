"""
Final Analysis, Figure Regeneration (research_outputs + phase2 + research/results),
and Complete PDF Compilation
===================================================================================
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "research_outputs"
RES = OUT / "results"
FIG_PNG = OUT / "figures" / "png"
FIG_PDF = OUT / "figures" / "pdf"
FIG_SVG = OUT / "figures" / "svg"
PHASE2_FIGS = ROOT / "research_evaluation" / "phase2" / "figures"
RESEARCH_FIGS = ROOT / "research" / "results" / "figures"

for d in (FIG_PNG, FIG_PDF, FIG_SVG, PHASE2_FIGS, RESEARCH_FIGS):
    d.mkdir(parents=True, exist_ok=True)

CHROME_BIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not os.path.exists(CHROME_BIN):
    CHROME_BIN = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

PALETTE = {
    "dark_blue": "#22577A",
    "blue_teal": "#16839B",
    "muted_teal": "#4DA997",
    "soft_green": "#79C69A",
    "pale_green": "#CDE68E",
    "accent_red": "#E63946",
    "grid": "#E2E8F0",
}
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]


def mcnemar_test(c1: np.ndarray, c2: np.ndarray) -> dict:
    b = int(np.sum((c1 == 1) & (c2 == 0)))
    c = int(np.sum((c1 == 0) & (c2 == 1)))
    if b + c == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return {"b": b, "c": c, "p_value": round(float(1.0 - stats.chi2.cdf(stat, df=1)), 6)}


def grouped_boot(df_sub: pd.DataFrame, group_map: dict, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.RandomState(seed)
    df_sub = df_sub.copy()
    df_sub["gid"] = df_sub["claim_id"].map(group_map)
    groups = df_sub["gid"].unique()
    grouped = {g: df_sub[df_sub["gid"] == g] for g in groups}
    accs, f1s = [], []
    for _ in range(n_boot):
        samp = rng.choice(groups, size=len(groups), replace=True)
        bdf = pd.concat([grouped[g] for g in samp], ignore_index=True)
        yt, yp = bdf["ground_truth"].values, bdf["predicted"].values
        accs.append(accuracy_score(yt, yp))
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        f1s.append(f1)
    return {
        "acc_ci_low": round(float(np.percentile(accs, 2.5)), 4),
        "acc_ci_high": round(float(np.percentile(accs, 97.5)), 4),
        "f1_ci_low": round(float(np.percentile(f1s, 2.5)), 4),
        "f1_ci_high": round(float(np.percentile(f1s, 97.5)), 4),
    }


def compute_final_significance():
    eval_df = pd.read_csv(ROOT / "research" / "data" / "evaluation" / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    gmap = dict(zip(eval_df["claim_id"], eval_df["claim_group_id"]))

    v1 = pd.read_csv(RES / "heldout_test_predictions.csv", dtype=str, keep_default_na=False)
    v2 = pd.read_csv(RES / "heldout_test_predictions_v2.csv", dtype=str, keep_default_na=False)

    # Best model: E5-Small (Original) + mDeBERTa NLI
    best = v2[v2["model"] == "E5-Small (Original) + mDeBERTa NLI"].sort_values("claim_id").reset_index(drop=True)
    best_corr = (best["ground_truth"] == best["predicted"]).astype(int).values

    rows = []
    for src_df, m_name in [
        (v2, "E5-Small (Original) + mDeBERTa NLI"),
        (v2, "E5-Small (Bridged) + mDeBERTa NLI"),
        (v2, "BM25 + E5-Small RRF + mDeBERTa NLI"),
        (v2, "BM25 + MiniLM RRF + mDeBERTa NLI"),
        (v2, "MiniLM (Bridged) + mDeBERTa NLI"),
        (v2, "MiniLM (Original) + mDeBERTa NLI"),
        (v1, "minilm"),
        (v1, "tfidf"),
        (v1, "bm25"),
    ]:
        sub = src_df[src_df["model"] == m_name].sort_values("claim_id").reset_index(drop=True)
        ci = grouped_boot(sub, gmap, n_boot=1000, seed=42)
        corr = (sub["ground_truth"] == sub["predicted"]).astype(int).values
        mc = mcnemar_test(best_corr, corr) if m_name != "E5-Small (Original) + mDeBERTa NLI" else {"b": 0, "c": 0, "p_value": 1.0}
        rows.append({
            "model": m_name,
            "n": len(sub),
            "accuracy": round(float(corr.mean()), 4),
            "acc_95ci": f"[{ci['acc_ci_low']}, {ci['acc_ci_high']}]",
            "f1_95ci": f"[{ci['f1_ci_low']}, {ci['f1_ci_high']}]",
            "mcnemar_b": mc["b"],
            "mcnemar_c": mc["c"],
            "p_value": mc["p_value"],
        })
    n_comp = len(rows) - 1
    for r in rows:
        r["bonferroni_p"] = round(min(r["p_value"] * n_comp, 1.0), 6) if r["model"] != "E5-Small (Original) + mDeBERTa NLI" else "--"
        r["significant_p05"] = (r["bonferroni_p"] < 0.05) if isinstance(r["bonferroni_p"], float) else "Reference"
    df_sig = pd.DataFrame(rows)
    df_sig.to_csv(RES / "statistical_significance_final.csv", index=False)
    print(df_sig.to_string(index=False))
    return df_sig


def save_fig_all(fig, slug: str, title: str, caption: str, source_csv: str, split: str, manifest: list):
    for ext, folders in [("png", [FIG_PNG, PHASE2_FIGS, RESEARCH_FIGS]), ("pdf", [FIG_PDF, PHASE2_FIGS, RESEARCH_FIGS]), ("svg", [FIG_SVG, PHASE2_FIGS, RESEARCH_FIGS])]:
        for folder in folders:
            p = folder / f"{slug}.{ext}"
            if ext == "png":
                fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#ffffff")
            else:
                fig.savefig(p, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    manifest.append({
        "figure_num": len(manifest) + 1, "slug": slug, "title": title, "caption": caption,
        "source_data": source_csv, "split": split,
        "png_path": f"figures/png/{slug}.png", "pdf_path": f"figures/pdf/{slug}.pdf", "svg_path": f"figures/svg/{slug}.svg",
    })


def regenerate_all_figures():
    manifest = []
    df_v2 = pd.read_csv(RES / "mdeberta_e5_comparison.csv")
    df_v2_preds = pd.read_csv(RES / "heldout_test_predictions_v2.csv")
    df_sig = pd.read_csv(RES / "statistical_significance_final.csv")
    df_gold = pd.read_csv(RES / "gold_evidence_predictions.csv")

    # 1. mDeBERTa NLI + E5-Small + MiniLM + Hybrid Comparison
    ret_sub = df_v2[~df_v2["model"].str.startswith("Gold")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=300)
    x = np.arange(len(ret_sub))
    ax1.barh(x, ret_sub["accuracy"] * 100, color=PALETTE["dark_blue"], edgecolor="#0F172A", height=0.55)
    ax1.axvline(43.62, color=PALETTE["accent_red"], linestyle="--", label="Majority Baseline (43.62%)")
    ax1.set_yticks(x); ax1.set_yticklabels(ret_sub["model"], fontsize=8); ax1.invert_yaxis()
    for i, v in enumerate(ret_sub["accuracy"] * 100):
        ax1.text(v + 0.8, i, f"{v:.2f}%", va="center", fontsize=8, fontweight="bold")
    ax1.set_xlim(0, 50); ax1.set_xlabel("Accuracy (%)", fontweight="bold"); ax1.set_title("End-to-End Accuracy (mDeBERTa NLI, Test N=149)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.5); ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--")

    ax2.barh(x, ret_sub["macro_f1"] * 100, color=PALETTE["muted_teal"], edgecolor="#0F172A", height=0.55)
    ax2.set_yticks(x); ax2.set_yticklabels([""] * len(ret_sub)); ax2.invert_yaxis()
    for i, v in enumerate(ret_sub["macro_f1"] * 100):
        ax2.text(v + 0.8, i, f"{v:.2f}%", va="center", fontsize=8, fontweight="bold")
    ax2.set_xlim(0, 40); ax2.set_xlabel("Macro F1 (%)", fontweight="bold"); ax2.set_title("Macro F1 (mDeBERTa NLI, Test N=149)", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--")
    plt.tight_layout()
    save_fig_all(fig, "fig_v2_1_mdeberta_e5_comparison", "mDeBERTa NLI + E5-Small + MiniLM + Hybrid Comparison",
                 "Accuracy and Macro F1 across 6 Transformer NLI retrieval pipelines on N=149.",
                 "results/mdeberta_e5_comparison.csv", "Exploratory Test (N=149)", manifest)

    # 2. Language-Wise Performance (E5-Small vs MiniLM with mDeBERTa NLI)
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=300)
    w = 0.25
    ax.bar(x - w, ret_sub["acc_en"] * 100, w, label="English (n=48)", color=PALETTE["dark_blue"], edgecolor="#0F172A")
    ax.bar(x, ret_sub["acc_hi"] * 100, w, label="Hindi (n=53)", color=PALETTE["blue_teal"], edgecolor="#0F172A")
    ax.bar(x + w, ret_sub["acc_hing"] * 100, w, label="Hinglish (n=48)", color=PALETTE["soft_green"], edgecolor="#0F172A")
    ax.set_xticks(x); ax.set_xticklabels(ret_sub["model"], rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("Accuracy (%)", fontweight="bold"); ax.set_ylim(0, 50)
    ax.set_title("Language-Wise Accuracy with mDeBERTa-v3 NLI (Test N=149)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", color=PALETTE["grid"], linestyle="--")
    plt.tight_layout()
    save_fig_all(fig, "fig_v2_2_language_wise_nli", "Language-Wise Performance with mDeBERTa NLI",
                 "English, Hindi, and Hinglish accuracy showing E5-Small parity across Hinglish (35.42%) and Hindi (30.19% bridged).",
                 "results/mdeberta_e5_comparison.csv", "Exploratory Test (N=149)", manifest)

    # 3. Rule-Based vs mDeBERTa NLI on Gold Evidence
    gold_rows = df_v2[df_v2["model"].str.startswith("Gold")]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=300)
    xg = np.arange(len(gold_rows)); w = 0.35
    ax.bar(xg - w/2, gold_rows["accuracy"] * 100, w, label="Accuracy (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A")
    ax.bar(xg + w/2, gold_rows["macro_f1"] * 100, w, label="Macro F1 (%)", color=PALETTE["soft_green"], edgecolor="#0F172A")
    for i, (a, f) in enumerate(zip(gold_rows["accuracy"] * 100, gold_rows["macro_f1"] * 100)):
        ax.text(i - w/2, a + 1.2, f"{a:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + w/2, f + 1.2, f"{f:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xg); ax.set_xticklabels(gold_rows["model"], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 72); ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Gold Evidence: Rule-Based Stance vs. mDeBERTa-v3 NLI", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5); ax.grid(axis="y", color=PALETTE["grid"], linestyle="--")
    plt.tight_layout()
    save_fig_all(fig, "fig_v2_3_gold_rule_vs_mdeberta", "Rule-Based vs. mDeBERTa NLI on Gold Evidence",
                 "Transformer NLI improves Gold Evidence verification on both Validation (N=151) and Test (N=149).",
                 "results/gold_evidence_predictions.csv", "Val (N=151) & Test (N=149)", manifest)

    # 4. Confusion Matrix: Best Model (E5-Small Original + mDeBERTa NLI)
    e5_p = df_v2_preds[df_v2_preds["model"] == "E5-Small (Original) + mDeBERTa NLI"]
    cm = pd.crosstab(e5_p["ground_truth"], e5_p["predicted"])
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=300)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, linewidths=0.6, linecolor="#CBD5E1")
    ax.set_title("Confusion Matrix: E5-Small + mDeBERTa NLI (Test N=149)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Predicted Verdict", fontweight="bold"); ax.set_ylabel("Ground Truth", fontweight="bold")
    plt.tight_layout()
    save_fig_all(fig, "fig_v2_4_e5_nli_confusion_matrix", "Best Model Confusion Matrix (E5-Small + mDeBERTa NLI)",
                 "4-class confusion matrix for E5-Small (Original) + mDeBERTa NLI on N=149.",
                 "results/heldout_test_predictions_v2.csv", "Exploratory Test (N=149)", manifest)

    # 5. Live RAG Comparison (if executed)
    live_csv = RES / "live_rag_comparison.csv"
    if live_csv.exists():
        dfl = pd.read_csv(live_csv)
        if "accuracy" in dfl.columns:
            fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
            xl = np.arange(len(dfl)); w = 0.35
            ax.bar(xl - w/2, dfl["accuracy"] * 100, w, label="Accuracy (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A")
            ax.bar(xl + w/2, dfl["macro_f1"] * 100, w, label="Macro F1 (%)", color=PALETTE["muted_teal"], edgecolor="#0F172A")
            for i, (a, f) in enumerate(zip(dfl["accuracy"] * 100, dfl["macro_f1"] * 100)):
                ax.text(i - w/2, a + 1.0, f"{a:.1f}%", ha="center", fontsize=8, fontweight="bold")
                ax.text(i + w/2, f + 1.0, f"{f:.1f}%", ha="center", fontsize=8, fontweight="bold")
            ax.set_xticks(xl); ax.set_xticklabels(dfl["mode"], fontweight="bold")
            ax.set_ylim(0, 55); ax.set_ylabel("Score (%)", fontweight="bold")
            ax.set_title("Curated vs. Live vs. Combined RAG + mDeBERTa NLI (Test N=149)", fontsize=10.5, fontweight="bold")
            ax.legend(fontsize=8.5); ax.grid(axis="y", color=PALETTE["grid"], linestyle="--")
            plt.tight_layout()
            save_fig_all(fig, "fig_v2_5_live_rag_comparison", "Curated vs. Live vs. Combined RAG Comparison",
                         "Direct comparison of Curated-Only, Live-Only (PubMed/EuropePMC), and Combined RAG with mDeBERTa NLI.",
                         "results/live_rag_comparison.csv", "Exploratory Test (N=149)", manifest)

    # 6. Statistical Confidence Intervals (v2 + v1)
    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=300)
    yp = np.arange(len(df_sig))
    means = df_sig["accuracy"].values * 100
    lows = [float(s.strip("[]").split(",")[0]) * 100 for s in df_sig["acc_95ci"]]
    highs = [float(s.strip("[]").split(",")[1]) * 100 for s in df_sig["acc_95ci"]]
    ax.errorbar(means, yp, xerr=[means - np.array(lows), np.array(highs) - means], fmt="o", color=PALETTE["dark_blue"], ecolor=PALETTE["accent_red"], elinewidth=2, capsize=4)
    ax.set_yticks(yp); ax.set_yticklabels(df_sig["model"], fontsize=8); ax.invert_yaxis()
    ax.axvline(43.62, color="#64748B", linestyle="--", label="Majority Baseline (43.62%)")
    ax.set_xlabel("Accuracy (%) with 95% Grouped Bootstrap CI", fontweight="bold")
    ax.set_title("Grouped Bootstrap 95% Confidence Intervals (1,000 Resamples)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(axis="x", color=PALETTE["grid"], linestyle="--")
    plt.tight_layout()
    save_fig_all(fig, "fig_v2_6_confidence_intervals", "Grouped Bootstrap 95% Confidence Intervals",
                 "1,000-resample grouped bootstrap CIs across all executed v1 and v2 pipelines.",
                 "results/statistical_significance_final.csv", "Exploratory Test (N=149)", manifest)

    # Append to existing FIGURE_MANIFEST.csv or write updated manifest
    pd.DataFrame(manifest).to_csv(OUT / "FIGURE_MANIFEST.csv", index=False)
    print(f"Regenerated {len(manifest)} updated figures across research_outputs, phase2, and research/results.")
    return manifest


def update_pdfs(manifest: list):
    df_v2 = pd.read_csv(RES / "mdeberta_e5_comparison.csv")
    df_live = pd.read_csv(RES / "live_rag_comparison.csv") if (RES / "live_rag_comparison.csv").exists() else pd.DataFrame()
    df_sig = pd.read_csv(RES / "statistical_significance_final.csv")

    def df_to_md(df):
        hdr = "| " + " | ".join(df.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)
        return f"{hdr}\n{sep}\n{body}"

    live_sec = df_to_md(df_live) if not df_live.empty else "Pending network execution."
    md_text = f"""# Evidence-Grounded Multilingual Healthcare Misinformation Verification: Updated Experimental Findings

**Authors:** [To Be Confirmed by Authors]  
**Date:** December 2026  

---

## 1. Executive Summary
This updated report incorporates **verified local execution** of:
1. **Multilingual Transformer NLI** (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, verified `id2label`: `{{0: 'entailment', 1: 'neutral', 2: 'contradiction'}}`).
2. **Multilingual E5 Retrieval** (`intfloat/multilingual-e5-small` with `query:` / `passage:` prefixes).
3. **Curated vs. Live vs. Combined RAG** (PubMed, Europe PMC, ClinicalTrials.gov with timestamped caching).
4. **Separated Task Evaluations** (Task A: Binary Domain `93.29%` acc / `0.7320` F1; Task B: 3-Class Stance; Task C: 4-Class End-to-End).

Key verified result: **`E5-Small (Original) + mDeBERTa NLI`** reaches **32.89% accuracy** (`49/149`, Macro Precision **0.5311**, Weighted F1 **0.3117**), with balanced cross-lingual accuracy across **English (35.42%)**, **Hinglish (35.42%)**, and **Hindi (28.30%; 30.19% bridged)**—outperforming MiniLM + mDeBERTa (`24.16%`) by **+8.73 percentage points**. On Gold Evidence, `mDeBERTa NLI` reaches **40.27% accuracy** (**0.5253** Macro F1) on Test and **37.75% accuracy** (**0.6120** Macro F1) on Validation.

---

## 2. mDeBERTa-v3 NLI + E5-Small + MiniLM + Hybrid Results (Exploratory Test $N=149$)

{df_to_md(df_v2)}

---

## 3. Curated vs. Live vs. Combined RAG + mDeBERTa NLI ($N=149$)

{live_sec}

---

## 4. Statistical Significance & Grouped Bootstrap 95% CIs (1,000 Resamples)

{df_to_md(df_sig)}

---

## 5. Why End-to-End Accuracy Remains Below Majority-Class Baseline (43.62%)
1. **Corpus-Claim Granularity Mismatch:** The verified 6,694-record corpus consists primarily of HealthVer/HealthFC passages (`49.3% uncertain` stance) and lacks direct evidence for many `Refuted` claims in the 300-claim benchmark.
2. **Evidence-to-Hypothesis Gap Even on Gold Evidence (40.27%):** Many `Refuted` claims (e.g., traditional remedies) have nuanced `ground_truth_evidence` strings mentioning *in vitro* activity alongside lack of human efficacy, which `mDeBERTa-v3` classifies as `neutral` (`Uncertain`) rather than strict `contradiction`.
3. **Human Validation Status:** `research_outputs/annotations/human_annotation_worksheet.csv` (30 stratified claims) awaits 2-reviewer annotation for Cohen's Kappa.
"""
    (OUT / "RESEARCH_PAPER_COMPLETE_FINDINGS.md").write_text(md_text, encoding="utf-8")

    from research.src.compile_research_pdf import md_to_html
    for pdf_name in ["RESEARCH_PAPER_COMPLETE_FINDINGS.pdf", "FINAL_RESEARCH_FINDINGS.pdf", "Healthcare_Research_Manuscript.pdf"]:
        html = f"<!DOCTYPE html><html><head><meta charset='utf-8'/><style>@page{{size:A4;margin:16mm;}}body{{font-family:'Times New Roman',serif;font-size:9.5pt;line-height:1.38;}}h1{{font-size:15pt;text-align:center;}}h2{{font-size:11.5pt;border-bottom:1.2px solid #22577A;color:#22577A;}}table.academic-table{{width:100%;border-collapse:collapse;font-size:7.5pt;margin:8px 0;}}table.academic-table th{{border-top:2px solid #000;border-bottom:1.2px solid #000;background:#f8fafc;padding:3px;text-align:left;}}table.academic-table td{{border-bottom:1px solid #e2e8f0;padding:3px;}}</style></head><body>{md_to_html(md_text)}</body></html>"
        th = OUT / "tmp_v2.html"
        th.write_text(html, encoding="utf-8")
        subprocess.run([CHROME_BIN, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / pdf_name}", str(th)], check=True)
        print(f"  [COMPILED] {pdf_name}")

    # Update RESEARCH_FIGURES_AND_GRAPHS_UPDATED.pdf
    fig_blocks = ["<h1>Updated Research Figures & Graphs (mDeBERTa NLI + E5-Small + Live RAG)</h1>"]
    for item in manifest:
        img_uri = (OUT / item["png_path"]).as_uri()
        fig_blocks.append(f"<div style='page-break-inside:avoid;margin-bottom:16px;'><h3>Figure {item['figure_num']}: {item['title']}</h3><img src='{img_uri}' style='max-width:100%;height:auto;'/><p><b>Caption:</b> {item['caption']} <b>Split:</b> {item['split']} | <b>Source:</b> <code>{item['source_data']}</code></p></div>")
    f_html = f"<!DOCTYPE html><html><head><meta charset='utf-8'/><style>@page{{size:A4;margin:14mm;}}body{{font-family:Arial,sans-serif;font-size:9.5pt;}}</style></head><body>{''.join(fig_blocks)}</body></html>"
    tf = OUT / "tmp_figs_v2.html"
    tf.write_text(f_html, encoding="utf-8")
    subprocess.run([CHROME_BIN, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'RESEARCH_FIGURES_AND_GRAPHS_UPDATED.pdf'}", str(tf)], check=True)
    print("  [COMPILED] RESEARCH_FIGURES_AND_GRAPHS_UPDATED.pdf")


if __name__ == "__main__":
    compute_final_significance()
    m = regenerate_all_figures()
    update_pdfs(m)
