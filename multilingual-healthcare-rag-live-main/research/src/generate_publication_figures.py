"""
Publication-Quality Figure Generator (Phase 8)
==============================================
Generates clean academic figures directly from verified experimental CSVs
using the HealthFC-inspired muted colorblind-friendly palette:
#22577A, #16839B, #4DA997, #79C69A, #CDE68E (Accent: #E63946)
Exports PNG at 300 DPI + vector PDF and SVG.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent.parent
RESEARCH_DIR = ROOT / "research"
DATA_PROC_DIR = RESEARCH_DIR / "data" / "processed"
METRICS_DIR = RESEARCH_DIR / "results" / "metrics"
FIG_DIR = RESEARCH_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "dark_blue": "#22577A",
    "blue_teal": "#16839B",
    "muted_teal": "#4DA997",
    "soft_green": "#79C69A",
    "pale_green": "#CDE68E",
    "accent_red": "#E63946",
    "grid": "#E2E8F0",
    "text": "#0F172A",
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#64748B"
plt.rcParams["axes.linewidth"] = 0.8


def save_all(fig, name: str):
    for ext in ("png", "pdf", "svg"):
        p = FIG_DIR / f"{name}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#ffffff")
        else:
            fig.savefig(p, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"  [SAVED] {name}")


def generate_figures():
    audit = json.loads((METRICS_DIR / "dataset_audit_summary.json").read_text(encoding="utf-8"))
    ev_df = pd.read_csv(DATA_PROC_DIR / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)

    # 1. Dataset source distribution (raw 8,694 vs quarantined MEDIQ)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    srcs = list(audit["source_composition"].keys())
    cnts = list(audit["source_composition"].values())
    cols = [PALETTE["accent_red"] if s == "MEDIQ" else (PALETTE["dark_blue"] if s == "HealthVer" else PALETTE["blue_teal"]) for s in srcs]
    bars = ax.bar(srcs, cnts, color=cols, edgecolor="#0F172A", linewidth=0.8, width=0.5)
    for b, c, s in zip(bars, cnts, srcs):
        lbl = f"{c:,}\n(Quarantined)" if s == "MEDIQ" else f"{c:,}\n({c/8694*100:.1f}%)"
        ax.text(b.get_x() + b.get_width() / 2, c + 100, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("Corpus Source Composition & Quarantine Audit (Total N=8,694)", fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel("Number of Records", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(cnts) * 1.2)
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    save_all(fig, "fig1_dataset_source_distribution")

    # 2. Verified corpus language & stance distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4), dpi=300)
    langs = list(audit["language_distribution_verified"].keys())
    l_cnts = list(audit["language_distribution_verified"].values())
    ax1.bar([l.upper() for l in langs], l_cnts, color=[PALETTE["dark_blue"], PALETTE["muted_teal"], PALETTE["soft_green"]][:len(langs)], edgecolor="#0F172A", width=0.5)
    for i, c in enumerate(l_cnts):
        ax1.text(i, c + 80, f"{c:,}\n({c/6694*100:.1f}%)", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_title("Verified Corpus Language Distribution (N=6,694)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(l_cnts) * 1.2)
    ax1.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    stances = list(audit["stance_distribution_verified"].keys())
    s_cnts = list(audit["stance_distribution_verified"].values())
    ax2.bar([s.title() for s in stances], s_cnts, color=[PALETTE["blue_teal"], PALETTE["soft_green"], PALETTE["accent_red"]][:len(stances)], edgecolor="#0F172A", width=0.5)
    for i, c in enumerate(s_cnts):
        ax2.text(i, c + 60, f"{c:,}\n({c/6694*100:.1f}%)", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_title("Verified Corpus Stance Distribution (N=6,694)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(s_cnts) * 1.2)
    ax2.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout()
    save_all(fig, "fig2_language_and_stance_distribution")

    # 3. Domain Classifier Comparison (Held-out Test Split)
    dom_path = METRICS_DIR / "domain_classifier_comparison.csv"
    if dom_path.exists():
        df_dom = pd.read_csv(dom_path)
        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
        x = np.arange(len(df_dom))
        w = 0.35
        b1 = ax.bar(x - w / 2, df_dom["test_accuracy"] * 100, w, label="Test Accuracy (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A")
        b2 = ax.bar(x + w / 2, df_dom["test_macro_f1"] * 100, w, label="Test Macro F1 (%)", color=PALETTE["muted_teal"], edgecolor="#0F172A")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(df_dom["classifier"], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 110)
        ax.set_title("Healthcare-Domain Classifier Comparison on Held-Out Test Split (N=149)", fontsize=11, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig3_domain_classifier_comparison")

    # 4. Improved Pipeline Comparison (Retrievers + Preprocessing + NLI vs Legacy)
    pipe_path = METRICS_DIR / "improved_pipeline_test_comparison.csv"
    if pipe_path.exists():
        df_p = pd.read_csv(pipe_path)
        labels = [f"{r['retriever']}\n({r['preprocessing']})" for _, r in df_p.iterrows()]
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=300)
        x = np.arange(len(df_p))
        w = 0.35
        b1 = ax.bar(x - w / 2, df_p["legacy_verdict_acc"] * 100, w, label="Legacy Verdict Acc (%)", color="#94A3B8", edgecolor="#0F172A")
        b2 = ax.bar(x + w / 2, df_p["nli_verdict_acc"] * 100, w, label="Improved Polarity-Aware NLI Acc (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, fontweight="600")
        ax.set_ylabel("End-to-End Accuracy (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(df_p["nli_verdict_acc"].max(), df_p["legacy_verdict_acc"].max()) * 125)
        ax.set_title("End-to-End Verdict Accuracy Across Retrievers & Preprocessing (Held-Out Test N=149)", fontsize=11, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig4_retriever_and_nli_comparison")

        # 5. Language-wise Performance across configs
        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
        w = 0.25
        ax.bar(x - w, df_p["acc_english"] * 100, w, label="English", color=PALETTE["dark_blue"], edgecolor="#0F172A")
        ax.bar(x, df_p["acc_hindi"] * 100, w, label="Hindi", color=PALETTE["blue_teal"], edgecolor="#0F172A")
        ax.bar(x + w, df_p["acc_hinglish"] * 100, w, label="Hinglish", color=PALETTE["soft_green"], edgecolor="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_title("Language-Stratified Accuracy on Held-Out Test Split (EN / HI / Hinglish)", fontsize=11, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig5_language_wise_performance")

        # 6. Retrieval Hit@1, Hit@5, MRR
        fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
        ax.bar(x - w, df_p["hit_at_1"] * 100, w, label="Hit@1 (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A")
        ax.bar(x, df_p["hit_at_5"] * 100, w, label="Hit@5 (%)", color=PALETTE["muted_teal"], edgecolor="#0F172A")
        ax.bar(x + w, df_p["mrr"] * 100, w, label="MRR (x100)", color=PALETTE["pale_green"], edgecolor="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Retrieval Score (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.set_title("Topic-Level Retrieval Effectiveness (Held-Out Test N=149)", fontsize=11, fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig6_retrieval_effectiveness")

        # 7. Accuracy vs Latency Scatter
        fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=300)
        for idx, r in df_p.iterrows():
            ax.scatter(r["mean_latency_ms"], r["nli_verdict_acc"] * 100, s=140, color=PALETTE["dark_blue"], edgecolors="#0F172A", zorder=4)
            ax.annotate(f"{r['retriever']} ({r['preprocessing']})", (r["mean_latency_ms"] + 1.5, r["nli_verdict_acc"] * 100 + 0.5), fontsize=7.5, fontweight="bold")
        ax.set_title("Accuracy vs. Mean Query Latency (Held-Out Test N=149)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Query Latency (ms)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("End-to-End Accuracy (%)", fontsize=9.5, fontweight="bold")
        ax.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig7_accuracy_vs_latency")

    # 8. Ablation Study
    ab_path = METRICS_DIR / "ablation_study_verified.csv"
    if ab_path.exists():
        df_ab = pd.read_csv(ab_path)
        fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=300)
        y_pos = np.arange(len(df_ab))
        cols = [PALETTE["dark_blue"] if i == 0 else PALETTE["accent_red"] for i in range(len(df_ab))]
        bars = ax.barh(y_pos, df_ab["macro_f1"] * 100, color=cols, edgecolor="#0F172A", height=0.55)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_ab["configuration"], fontsize=8)
        ax.invert_yaxis()
        for b, v in zip(bars, df_ab["macro_f1"] * 100):
            ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold")
        ax.set_xlabel("Macro F1-Score (%)", fontsize=9.5, fontweight="bold")
        ax.set_title("Controlled Ablation Study on Held-Out Test Split (N=149)", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(df_ab["macro_f1"] * 100) + 12)
        ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig8_ablation_study")

    # 9. Risk-Coverage & Threshold Sensitivity
    rc_path = METRICS_DIR / "risk_coverage_sweep.csv"
    if rc_path.exists():
        df_rc = pd.read_csv(rc_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=300)
        ax1.plot(df_rc["coverage"] * 100, df_rc["selective_risk"] * 100, marker="o", color=PALETTE["dark_blue"], linewidth=2)
        ax1.set_xlabel("Coverage (%)", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel("Selective Error Risk (%)", fontsize=9.5, fontweight="bold")
        ax1.set_title("Risk-Coverage Curve", fontsize=10.5, fontweight="bold")
        ax1.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        ax2.plot(df_rc["threshold_tau"], df_rc["answered_accuracy"] * 100, marker="s", color=PALETTE["soft_green"], linewidth=2, label="Answered Acc (%)")
        ax2.plot(df_rc["threshold_tau"], df_rc["abstention_rate"] * 100, marker="^", color=PALETTE["accent_red"], linewidth=2, linestyle="--", label="Abstention (%)")
        ax2.set_xlabel("Similarity Threshold (tau)", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Rate (%)", fontsize=9.5, fontweight="bold")
        ax2.set_title("Threshold Sensitivity Sweep", fontsize=10.5, fontweight="bold")
        ax2.legend(frameon=True, fontsize=8)
        ax2.grid(True, color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig9_risk_coverage_and_thresholds")

    # 10. Robustness Evaluation
    rob_path = METRICS_DIR / "robustness_verified.csv"
    if rob_path.exists():
        df_r = pd.read_csv(rob_path)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
        cats = [f"{r['category']}\n({r['perturbation_type']})" for _, r in df_r.iterrows()]
        ax.bar(cats, df_r["accuracy"] * 100, color=PALETTE["blue_teal"], edgecolor="#0F172A", width=0.5)
        for i, v in enumerate(df_r["accuracy"] * 100):
            ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 115)
        ax.set_title("Robustness Evaluation: Meaning-Preserving vs. Meaning-Changing Perturbations", fontsize=10.5, fontweight="bold")
        plt.xticks(rotation=15, ha="right", fontsize=8)
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig10_robustness_evaluation")

    # 11. Statistical Confidence Intervals
    sig_path = METRICS_DIR / "statistical_significance_verified.csv"
    if sig_path.exists():
        df_s = pd.read_csv(sig_path)
        fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=300)
        y_pos = np.arange(len(df_s))
        means = df_s["accuracy"].values * 100
        lows = [float(s.strip("[]").split(",")[0]) * 100 for s in df_s["acc_95ci"]]
        highs = [float(s.strip("[]").split(",")[1]) * 100 for s in df_s["acc_95ci"]]
        xerr = [means - np.array(lows), np.array(highs) - means]
        ax.errorbar(means, y_pos, xerr=xerr, fmt="o", color=PALETTE["dark_blue"], ecolor=PALETTE["accent_red"], elinewidth=2, capsize=4, markersize=7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_s["model_variant"], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy (%) with 95% Grouped Bootstrap CI", fontsize=9.5, fontweight="bold")
        ax.set_title("Grouped Bootstrap 95% Confidence Intervals (1,000 Resamples)", fontsize=11, fontweight="bold")
        ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        save_all(fig, "fig11_confidence_intervals")

    print("\n[SUCCESS] All publication figures generated from verified experimental CSVs.")


if __name__ == "__main__":
    generate_figures()
