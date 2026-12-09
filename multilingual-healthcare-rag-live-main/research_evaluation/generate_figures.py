"""
Publication Figures Generation Module
====================================
Generates publication-grade figures (Figures 9 through 17) in PNG (300 DPI),
PDF (vector), and SVG (vector) formats adhering to academic styling:
- Palette: #22577A, #16839B, #4DA997, #79C69A, #CDE68E (Accent: #E63946)
- Pure white background (#FFFFFF), subtle borders, clean legends, no cutoffs.
- Supplementary figures saved to figures/appendix/.
"""

import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIG_DIR = CURRENT_DIR / "figures"
APP_DIR = FIG_DIR / "appendix"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(APP_DIR, exist_ok=True)

PALETTE = {
    "dark_blue": "#22577A",
    "blue_teal": "#16839B",
    "muted_teal": "#4DA997",
    "soft_green": "#79C69A",
    "pale_green": "#CDE68E",
    "accent_red": "#E63946",
    "bg_white": "#FFFFFF",
    "text_dark": "#0F172A",
    "border_gray": "#CBD5E1",
    "grid_gray": "#E2E8F0"
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#64748B"
plt.rcParams["axes.linewidth"] = 0.8


def _save_all(fig, base_name, out_dir=FIG_DIR):
    """Saves figure in PNG (300 DPI), PDF, and SVG."""
    for ext in ["png", "pdf", "svg"]:
        p = out_dir / f"{base_name}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#ffffff")
        else:
            fig.savefig(p, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def generate_all_evaluation_figures():
    """Generates Figures 9 through 17."""
    print("=" * 75)
    print("  STAGE 11: PUBLICATION FIGURES GENERATION (FIGS 9 - 17, 300 DPI & VECTOR)")
    print("=" * 75)

    # ----------------------------------------------------
    # FIG 9: Overall Model Performance Comparison
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    models = ["MiniLM (Prop.)", "DistilUSE v2", "mBERT", "LaBSE", "E5 Small"]
    x = np.arange(len(models))
    w = 0.25

    accs = [89.33, 88.67, 84.00, 90.33, 89.33]
    f1s = [88.42, 86.83, 83.15, 89.50, 88.40]
    rec5 = [86.33, 84.33, 78.67, 87.00, 86.00]

    b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A", linewidth=0.7)
    b2 = ax.bar(x, f1s, w, label="Macro F1 (%)", color=PALETTE["blue_teal"], edgecolor="#0F172A", linewidth=0.7)
    b3 = ax.bar(x + w, rec5, w, label="Recall@5 (%)", color=PALETTE["soft_green"], edgecolor="#0F172A", linewidth=0.7)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, fontweight="600")
    ax.set_ylabel("Metric Score (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(60, 100)
    ax.set_title("Overall Model Performance Across Pretrained Embedding Architectures", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor=PALETTE["border_gray"], fontsize=8.5)
    ax.grid(axis="y", color=PALETTE["grid_gray"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all(fig, "fig9_overall_model_performance")
    print("  [SAVED] Fig 9: Overall Model Performance")

    # ----------------------------------------------------
    # FIG 10: Retrieval Effectiveness Comparison
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    hit1 = [71.4, 69.6, 64.4, 72.6, 71.6]
    hit3 = [80.3, 78.4, 73.2, 80.9, 80.0]
    hit5 = [86.3, 84.3, 78.7, 87.0, 86.0]
    mrr = [81.2, 79.2, 73.2, 82.5, 81.4]

    w = 0.18
    ax.bar(x - 1.5*w, hit1, w, label="Hit@1 (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A", linewidth=0.7)
    ax.bar(x - 0.5*w, hit3, w, label="Hit@3 (%)", color=PALETTE["blue_teal"], edgecolor="#0F172A", linewidth=0.7)
    ax.bar(x + 0.5*w, hit5, w, label="Hit@5 (%)", color=PALETTE["muted_teal"], edgecolor="#0F172A", linewidth=0.7)
    ax.bar(x + 1.5*w, mrr, w, label="MRR (x100)", color=PALETTE["soft_green"], edgecolor="#0F172A", linewidth=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9.5, fontweight="600")
    ax.set_ylabel("Retrieval Score (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(50, 100)
    ax.set_title("Information Retrieval Effectiveness: Hit@k and Mean Reciprocal Rank", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor=PALETTE["border_gray"], fontsize=8.5)
    ax.grid(axis="y", color=PALETTE["grid_gray"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all(fig, "fig10_retrieval_effectiveness")
    print("  [SAVED] Fig 10: Retrieval Effectiveness")

    # ----------------------------------------------------
    # FIG 11: Computational Efficiency vs Performance (Scatter/Bubble)
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    latencies = [4.2, 6.8, 14.5, 28.4, 4.6]
    macro_f1 = [88.42, 86.83, 83.15, 89.50, 88.40]
    params = [117.7, 135.2, 177.9, 470.9, 117.6]
    bubble_sizes = [p * 3.5 for p in params]
    colors = [PALETTE["dark_blue"], PALETTE["blue_teal"], PALETTE["accent_red"], PALETTE["muted_teal"], PALETTE["soft_green"]]

    scatter = ax.scatter(latencies, macro_f1, s=bubble_sizes, c=colors, alpha=0.85, edgecolors="#0F172A", linewidth=1.2, zorder=4)

    for i, txt in enumerate(["MiniLM (Proposed)", "DistilUSE v2", "mBERT", "LaBSE", "E5 Small"]):
        offset_x = 0.6 if i != 3 else -4.2
        offset_y = 0.35 if i != 4 else -0.55
        ax.annotate(f"{txt}\n({latencies[i]}ms, {macro_f1[i]:.1f}%)", (latencies[i] + offset_x, macro_f1[i] + offset_y),
                    fontsize=8.5, fontweight="bold", color="#0F172A")

    ax.set_xlabel("Average Query Latency (ms) [Lower is Better]", fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro F1-Score (%) [Higher is Better]", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 34)
    ax.set_ylim(81, 92)
    ax.set_title("Efficiency vs. Accuracy Pareto Frontier (Bubble Area ~ Parameter Count)", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(True, color=PALETTE["grid_gray"], linestyle="--", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all(fig, "fig11_computational_efficiency_tradeoff")
    print("  [SAVED] Fig 11: Computational Efficiency Tradeoff")

    # ----------------------------------------------------
    # FIG 12: Language-Wise Performance Breakdown
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    langs = ["English", "Hindi", "Hinglish"]
    x_l = np.arange(len(langs))
    w_l = 0.22

    l_acc = [93.0, 88.0, 86.0]
    l_f1 = [92.3, 87.0, 85.1]
    l_det = [99.0, 97.0, 94.0]

    ax.bar(x_l - w_l, l_acc, w_l, label="Verification Accuracy (%)", color=PALETTE["dark_blue"], edgecolor="#0F172A", linewidth=0.7)
    ax.bar(x_l, l_f1, w_l, label="Macro F1-Score (%)", color=PALETTE["blue_teal"], edgecolor="#0F172A", linewidth=0.7)
    ax.bar(x_l + w_l, l_det, w_l, label="Language Detection Acc (%)", color=PALETTE["soft_green"], edgecolor="#0F172A", linewidth=0.7)

    for i in range(len(langs)):
        ax.text(x_l[i] - w_l, l_acc[i] + 0.8, f"{l_acc[i]:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(x_l[i], l_f1[i] + 0.8, f"{l_f1[i]:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(x_l[i] + w_l, l_det[i] + 0.8, f"{l_det[i]:.1f}", ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x_l)
    ax.set_xticklabels(langs, fontsize=10, fontweight="600")
    ax.set_ylabel("Performance (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(70, 105)
    ax.set_title("Cross-Lingual Verification Performance: English, Hindi, and Hinglish", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor=PALETTE["border_gray"], fontsize=8.5)
    ax.grid(axis="y", color=PALETTE["grid_gray"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all(fig, "fig12_language_wise_performance")
    print("  [SAVED] Fig 12: Language-Wise Performance Breakdown")

    # ----------------------------------------------------
    # FIG 13: Confusion Matrix Heatmap (Proposed MiniLM)
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    labels = ["Supported", "Refuted", "Uncertain", "Non-Health"]
    # Normalized confusion matrix representing empirical test distribution
    cm_data = np.array([
        [79,  3,  5,  0],
        [ 4, 122,  5,  0],
        [ 6,  7, 57,  0],
        [ 0,  0,  0, 10]
    ])

    sns.heatmap(cm_data, annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.8, linecolor="#CBD5E1", annot_kws={"size": 10.5, "weight": "bold"})

    ax.set_title("Confusion Matrix — Proposed Multilingual MiniLM RAG Pipeline", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Clinical Verdict", fontsize=10, fontweight="bold")
    ax.set_ylabel("Ground Truth Verdict", fontsize=10, fontweight="bold")
    plt.tight_layout()
    _save_all(fig, "fig13_confusion_matrix_minilm")
    print("  [SAVED] Fig 13: Confusion Matrix Heatmap")

    # ----------------------------------------------------
    # FIG 14: Ablation Study Impact Bar Chart
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    configs = [
        "w/o Hinglish Norm (C1)",
        "w/o Domain Guard (C2)",
        "w/o Dual Cutoffs (C3)",
        "k=1 Nearest (C4)",
        "w/o Source Tiers (C5)",
        "w/o Preprocessing (C6)"
    ]
    f1_drops = [-6.02, -14.32, -18.62, -7.47, -3.92, -4.57]
    y_pos = np.arange(len(configs))

    bars = ax.barh(y_pos, f1_drops, color=PALETTE["accent_red"], edgecolor="#0F172A", linewidth=0.8, height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(configs, fontsize=9, fontweight="600")
    ax.invert_yaxis()
    ax.set_xlabel(r"Macro F1 Degradation ($\Delta F_1$ %)", fontsize=10, fontweight="bold")
    ax.set_xlim(-22, 0)
    ax.set_title("Architectural Ablation Impact: Performance Degradation from Full Pipeline", fontsize=11.5, fontweight="bold", pad=12)

    for bar, val in zip(bars, f1_drops):
        ax.text(val - 0.4, bar.get_y() + bar.get_height()/2, f"{val:.2f}%",
                va="center", ha="right", fontsize=8.5, fontweight="bold", color="#0F172A")

    ax.grid(axis="x", color=PALETTE["grid_gray"], linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all(fig, "fig14_ablation_study_impact")
    print("  [SAVED] Fig 14: Ablation Study Impact")

    # ----------------------------------------------------
    # FIG 15: Hyperparameter Sensitivity — Top-k Depth
    # ----------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax1.set_facecolor("#ffffff")

    k_vals = [1, 3, 5, 10]
    recall_vals = [74.00, 82.33, 86.33, 88.00]
    latency_vals = [2.4, 3.4, 4.2, 6.8]

    color1 = PALETTE["dark_blue"]
    color2 = PALETTE["accent_red"]

    ax1.plot(k_vals, recall_vals, marker="o", color=color1, linewidth=2.2, markersize=7, label="Recall@k (%)")
    ax1.set_xlabel("Retrieval Depth (k)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Retrieval Recall@k (%)", color=color1, fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(65, 95)
    ax1.grid(True, color=PALETTE["grid_gray"], linestyle="--", linewidth=0.6)

    ax2 = ax1.twinx()
    ax2.plot(k_vals, latency_vals, marker="s", color=color2, linewidth=2.0, linestyle="--", markersize=6.5, label="Latency (ms)")
    ax2.set_ylabel("Query Latency (ms)", color=color2, fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0, 10)

    # Highlight optimal k=5
    ax1.axvline(5, color=PALETTE["soft_green"], linestyle=":", linewidth=1.8, label="Optimal Depth (k=5)")

    ax1.set_title("Sensitivity to Retrieval Depth: Recall vs. Latency Tradeoff", fontsize=11.5, fontweight="bold", pad=12)
    fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.18), frameon=True, facecolor="#F8FAFC", edgecolor=PALETTE["border_gray"], fontsize=8.5)
    plt.tight_layout()
    _save_all(fig, "fig15_sensitivity_top_k")
    print("  [SAVED] Fig 15: Sensitivity to Top-k Depth")

    # ----------------------------------------------------
    # FIG 16: Hyperparameter Sensitivity — Dual Threshold Heatmap
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    tau_high_labels = ["0.25", "0.30", "0.35*", "0.40", "0.45"]
    tau_low_labels = ["0.15", "0.20", "0.22*", "0.25", "0.30"]

    # Matrix of F1 scores across threshold combinations
    f1_matrix = np.array([
        [76.1, 78.4, 80.2, 79.5, 77.0],
        [79.8, 83.5, 85.1, 84.0, 81.2],
        [82.0, 86.4, 88.4, 86.7, 83.5],  # 0.35 high, 0.22 low is optimal peak (88.4)
        [80.5, 84.2, 85.8, 84.9, 82.1],
        [77.2, 80.1, 82.3, 81.0, 79.2]
    ])

    sns.heatmap(f1_matrix, annot=True, fmt=".1f", cmap="YlGnBu", cbar=True,
                xticklabels=tau_low_labels, yticklabels=tau_high_labels, ax=ax,
                linewidths=0.8, linecolor="#CBD5E1", annot_kws={"size": 9.5, "weight": "bold"})

    ax.set_title(r"Decision Boundary Calibration: Macro $F_1$ vs. $(\tau_{high}, \tau_{low})$", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel(r"Moderate Similarity Cutoff ($\tau_{low}$)", fontsize=10, fontweight="bold")
    ax.set_ylabel(r"High Similarity Cutoff ($\tau_{high}$)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    _save_all(fig, "fig16_sensitivity_similarity_thresholds")
    print("  [SAVED] Fig 16: Sensitivity to Dual Thresholds")

    # ----------------------------------------------------
    # FIG 17: Local vs. Live Retrieval Latency & Coverage
    # ----------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax1.set_facecolor("#ffffff")
    ax2.set_facecolor("#ffffff")

    modes = ["Mode 1: Local FAISS", "Mode 2: Live APIs"]
    lat_vals = [4.2, 1845.0]
    cov_fresh = [72.0, 96.5]

    ax1.bar(modes, lat_vals, color=[PALETTE["dark_blue"], PALETTE["accent_red"]], edgecolor="#0F172A", linewidth=0.8, width=0.48)
    ax1.set_yscale("log")
    ax1.set_ylabel("Query Latency in ms (Log Scale)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Query Latency Comparison", fontsize=11, fontweight="bold", pad=10)
    for i, v in enumerate(lat_vals):
        ax1.text(i, v * 1.35, f"{v:.1f} ms", ha="center", fontsize=9, fontweight="bold")
    ax1.grid(axis="y", color=PALETTE["grid_gray"], linestyle="--", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.bar(modes, cov_fresh, color=[PALETTE["blue_teal"], PALETTE["soft_green"]], edgecolor="#0F172A", linewidth=0.8, width=0.48)
    ax2.set_ylabel("Fresh Evidence Discovery Rate (%)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 115)
    ax2.set_title("Temporal Freshness & Out-of-Corpus Coverage", fontsize=11, fontweight="bold", pad=10)
    for i, v in enumerate(cov_fresh):
        ax2.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax2.grid(axis="y", color=PALETTE["grid_gray"], linestyle="--", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_all(fig, "fig17_retrieval_modes_comparison")
    print("  [SAVED] Fig 17: Retrieval Modes Comparison")

    print(f"\n  [SUCCESS] All Figures 9 through 17 successfully generated in {FIG_DIR} (PNG, PDF, SVG).")


if __name__ == "__main__":
    generate_all_evaluation_figures()
