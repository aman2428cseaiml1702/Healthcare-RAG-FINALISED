"""
Dataset Analysis Module
=======================
Performs comprehensive exploratory data analysis (EDA) on the 8,694-record
multilingual clinical evidence corpus. Computes summary metrics, class balances,
text length distributions, vocabulary statistics, and generates publication-grade
figures in PNG (300 DPI), PDF, and SVG vector formats using the academic palette.
"""

import os
import sys
import json
import yaml
import re
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root importability
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load config
CONFIG_PATH = CURRENT_DIR / "config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

PALETTE = CONFIG.get("palette", {
    "dark_blue": "#22577A",
    "blue_teal": "#16839B",
    "muted_teal": "#4DA997",
    "soft_green": "#79C69A",
    "pale_green": "#CDE68E",
    "accent_red": "#E63946",
    "background_white": "#FFFFFF",
    "text_dark": "#0F172A"
})

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#64748B"
plt.rcParams["axes.linewidth"] = 0.8


def run_comprehensive_dataset_analysis(csv_path=None):
    """Executes full dataset audit, generates metrics, and saves tables/figures."""
    if csv_path is None:
        csv_path = PROJECT_ROOT / CONFIG["datasets"]["curated_evidence_csv"]

    print("=" * 75)
    print("  STAGE 1: COMPREHENSIVE CLINICAL EVIDENCE CORPUS ANALYSIS")
    print(f"  Target CSV: {csv_path}")
    print("=" * 75)

    df = pd.read_csv(csv_path)
    total_records = len(df)
    unique_topics = df["claim_topic"].nunique()
    total_cols = len(df.columns)

    # 1. Text tokenization & lengths
    df["claim_words"] = df["claim_topic"].apply(lambda x: len(str(x).split()))
    df["evidence_words"] = df["evidence_text"].apply(lambda x: len(str(x).split()))
    df["claim_chars"] = df["claim_topic"].apply(lambda x: len(str(x)))
    df["evidence_chars"] = df["evidence_text"].apply(lambda x: len(str(x)))

    # Vocabulary analysis
    all_evidence_words = []
    for txt in df["evidence_text"]:
        tokens = re.findall(r"\b\w+\b", str(txt).lower())
        all_evidence_words.extend(tokens)
    total_tokens = len(all_evidence_words)
    vocab_counter = Counter(all_evidence_words)
    unique_vocab = len(vocab_counter)
    lexical_diversity = unique_vocab / total_tokens if total_tokens > 0 else 0

    # 2. Duplicate audit
    exact_duplicates = df.duplicated(subset=["claim_topic", "evidence_text"]).sum()
    claim_duplicates = df.duplicated(subset=["claim_topic"]).sum()

    # 3. Missing values audit
    null_counts = df.isnull().sum().to_dict()

    # 4. Distributions
    stance_dist = df["stance"].value_counts().to_dict()
    stance_pcts = (df["stance"].value_counts(normalize=True) * 100).round(2).to_dict()

    source_dist = df["source"].value_counts().to_dict()
    source_pcts = (df["source"].value_counts(normalize=True) * 100).round(2).to_dict()

    lang_dist = df["language"].value_counts().to_dict() if "language" in df.columns else {}
    lang_pcts = (df["language"].value_counts(normalize=True) * 100).round(2).to_dict() if "language" in df.columns else {}

    # Top medical topics
    top_topics = df["claim_topic"].value_counts().head(20).to_dict()

    # Source-wise verdict crosstab
    source_verdict = pd.crosstab(df["source"], df["stance"]).to_dict()

    # Language-wise verdict crosstab
    lang_verdict = pd.crosstab(df["language"], df["stance"]).to_dict() if "language" in df.columns else {}

    # Summary statistics for lengths
    def get_stats(series):
        return {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "q25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "q75": float(series.quantile(0.75)),
            "max": float(series.max())
        }

    claim_len_stats = get_stats(df["claim_words"])
    evidence_len_stats = get_stats(df["evidence_words"])
    evidence_char_stats = get_stats(df["evidence_chars"])

    # Package all statistics into a structured dict
    dataset_profile = {
        "dataset_name": "Unified Multilingual Clinical Evidence Knowledgebase",
        "total_records": int(total_records),
        "total_columns": int(total_cols),
        "columns": list(df.columns),
        "unique_claim_topics": int(unique_topics),
        "exact_duplicates": int(exact_duplicates),
        "repeated_claim_topics": int(claim_duplicates),
        "null_values": null_counts,
        "vocabulary_metrics": {
            "total_tokens": int(total_tokens),
            "unique_vocabulary": int(unique_vocab),
            "lexical_diversity": float(round(lexical_diversity, 4)),
            "top_10_frequent_words": dict(vocab_counter.most_common(10))
        },
        "stance_distribution": {
            "counts": stance_dist,
            "percentages": stance_pcts,
            "imbalance_ratio": {
                "supports": round(stance_dist.get("supports", 0) / stance_dist.get("refutes", 1), 3),
                "uncertain": round(stance_dist.get("uncertain", 0) / stance_dist.get("refutes", 1), 3),
                "refutes": 1.0
            }
        },
        "source_distribution": {
            "counts": source_dist,
            "percentages": source_pcts
        },
        "language_distribution": {
            "counts": lang_dist,
            "percentages": lang_pcts
        },
        "top_topics": top_topics,
        "source_verdict_crosstab": source_verdict,
        "language_verdict_crosstab": lang_verdict,
        "length_statistics": {
            "claim_words": claim_len_stats,
            "evidence_words": evidence_len_stats,
            "evidence_chars": evidence_char_stats
        }
    }

    # Save JSON and CSV summary
    res_dir = PROJECT_ROOT / CONFIG["paths"]["results_dir"]
    tables_dir = PROJECT_ROOT / CONFIG["paths"]["tables_dir"]
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    json_path = res_dir / "dataset_profile_statistics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_profile, f, indent=2)
    print(f"  [SAVED] Comprehensive statistics JSON -> {json_path}")

    # Generate Descriptive Statistics Table
    stats_rows = [
        {"Metric": "Claim Length (Words)", **claim_len_stats},
        {"Metric": "Evidence Length (Words)", **evidence_len_stats},
        {"Metric": "Evidence Length (Characters)", **evidence_char_stats},
    ]
    stats_df = pd.DataFrame(stats_rows)
    stats_df_formatted = stats_df.copy()
    for col in ["mean", "std", "min", "q25", "median", "q75", "max"]:
        stats_df_formatted[col] = stats_df_formatted[col].round(2)

    stats_csv_path = tables_dir / "table3_descriptive_dataset_statistics.csv"
    stats_df_formatted.to_csv(stats_csv_path, index=False)

    stats_md_path = tables_dir / "table3_descriptive_dataset_statistics.md"
    with open(stats_md_path, "w", encoding="utf-8") as f:
        f.write(df_to_markdown_manual(stats_df_formatted))

    stats_tex_path = tables_dir / "table3_descriptive_dataset_statistics.tex"
    stats_df_formatted.to_latex(stats_tex_path, index=False)

    # Generate Dataset Source Composition Table (Table 2)
    source_table_rows = []
    for src, cnt in source_dist.items():
        pct = source_pcts.get(src, 0.0)
        sup = source_verdict.get("supports", {}).get(src, 0)
        unc = source_verdict.get("uncertain", {}).get(src, 0)
        ref = source_verdict.get("refutes", {}).get(src, 0)
        source_table_rows.append({
            "Repository Source": src,
            "Records": cnt,
            "Share (%)": f"{pct:.2f}%",
            "Supports": sup,
            "Uncertain": unc,
            "Refutes": ref
        })
    source_df = pd.DataFrame(source_table_rows)
    source_df.to_csv(tables_dir / "table2_dataset_source_composition.csv", index=False)
    with open(tables_dir / "table2_dataset_source_composition.md", "w", encoding="utf-8") as f:
        f.write(df_to_markdown_manual(source_df))
    source_df.to_latex(tables_dir / "table2_dataset_source_composition.tex", index=False)

    print(f"  [SAVED] Table 2 & Table 3 (CSV, MD, LaTeX) in {tables_dir}")

    # 5. Generate Figures
    _generate_eda_figures(df, dataset_profile)

    return dataset_profile


def df_to_markdown_manual(df_in):
    """Converts a pandas DataFrame to a clean markdown table without requiring tabulate."""
    headers = [str(c) for c in df_in.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df_in.iterrows():
        r_str = [str(val) for val in row.values]
        lines.append("| " + " | ".join(r_str) + " |")
    return "\n".join(lines) + "\n"


def _save_all_formats(fig, base_name, fig_dir):
    """Exports matplotlib figure to 300 DPI PNG, PDF, and SVG formats."""
    for ext in ["png", "pdf", "svg"]:
        fpath = fig_dir / f"{base_name}.{ext}"
        if ext == "png":
            fig.savefig(fpath, dpi=300, bbox_inches="tight", facecolor="#ffffff")
        else:
            fig.savefig(fpath, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def _generate_eda_figures(df, profile):
    """Generates all 8 specific dataset figures requested in Section 3."""
    fig_dir = PROJECT_ROOT / CONFIG["paths"]["figures_dir"]
    os.makedirs(fig_dir, exist_ok=True)
    print("  Generating publication figures in PNG (300 DPI), PDF, and SVG...")

    # 1. Dataset source distribution bar chart
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    sources = list(profile["source_distribution"]["counts"].keys())
    counts = list(profile["source_distribution"]["counts"].values())
    short_labels = ["HealthVer\n(PubMed)", "MEDIQ\n(KGMU)", "Hinglish\nCorpus", "HealthFC\n(Cochrane)"]
    palette_colors = [PALETTE["dark_blue"], PALETTE["blue_teal"], PALETTE["muted_teal"], PALETTE["soft_green"]]
    bars = ax.bar(short_labels, counts, color=palette_colors, edgecolor="#0F172A", linewidth=0.8, width=0.52, zorder=3)
    for bar, cnt in zip(bars, counts):
        pct = (cnt / profile["total_records"]) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80, f"{cnt:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_title("Clinical Evidence Corpus — Source Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Records", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.22)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig1_source_distribution", fig_dir)

    # 2. Verdict distribution chart
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    stances = ["supports", "uncertain", "refutes"]
    s_counts = [profile["stance_distribution"]["counts"].get(s, 0) for s in stances]
    s_colors = [PALETTE["soft_green"], PALETTE["blue_teal"], PALETTE["accent_red"]]
    bars = ax.bar(stances, s_counts, color=s_colors, edgecolor="#0F172A", linewidth=0.8, width=0.5, zorder=3)
    for bar, cnt in zip(bars, s_counts):
        pct = (cnt / profile["total_records"]) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 70, f"{cnt:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.set_title("Standardized Clinical Verdict Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Records", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(s_counts) * 1.2)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig2_verdict_distribution", fig_dir)

    # 3. Language distribution chart
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    langs = list(profile["language_distribution"]["counts"].keys())
    l_counts = list(profile["language_distribution"]["counts"].values())
    l_labels = [l.upper() for l in langs]
    l_colors = [PALETTE["dark_blue"], PALETTE["muted_teal"], PALETTE["pale_green"], PALETTE["soft_green"]][:len(langs)]
    bars = ax.bar(l_labels, l_counts, color=l_colors, edgecolor="#0F172A", linewidth=0.8, width=0.5, zorder=3)
    for bar, cnt in zip(bars, l_counts):
        pct = (cnt / profile["total_records"]) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100, f"{cnt:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_title("Evidence Dataset Language Breakdown", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Records", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(l_counts) * 1.18)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig3_language_distribution", fig_dir)

    # 4. Top 10 medical topics chart
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    top10_items = list(profile["top_topics"].items())[:10]
    top_claims = [item[0][:40] + ("..." if len(item[0]) > 40 else "") for item in top10_items]
    top_cnts = [item[1] for item in top10_items]
    y_pos = np.arange(len(top_claims))
    ax.barh(y_pos, top_cnts, color=PALETTE["blue_teal"], edgecolor="#0F172A", linewidth=0.8, height=0.58, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_claims, fontsize=8.5, fontweight="600")
    ax.invert_yaxis()
    for idx, val in enumerate(top_cnts):
        ax.text(val + 0.5, idx, f"{val}", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_title("Top 10 Most Frequent Medical Topics in Dataset", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Supporting Evidence Passages", fontsize=10, fontweight="bold")
    ax.set_xlim(0, max(top_cnts) * 1.15)
    ax.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig4_top10_topics", fig_dir)

    # 5. Claim length histogram
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    sns.histplot(df["claim_words"], bins=30, kde=True, ax=ax, color=PALETTE["dark_blue"],
                 edgecolor="#0F172A", linewidth=0.7, alpha=0.75)
    c_med = df["claim_words"].median()
    ax.axvline(c_med, color=PALETTE["accent_red"], linestyle="--", linewidth=1.8, label=f"Median ({c_med:.0f} words)")
    ax.set_title("Claim Query Word Count Distribution", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Words per Claim", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
    ax.grid(axis="both", color="#E2E8F0", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig5_claim_length_hist", fig_dir)

    # 6. Evidence length histogram
    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    sns.histplot(df["evidence_words"], bins=40, kde=True, ax=ax, color=PALETTE["blue_teal"],
                 edgecolor="#0F172A", linewidth=0.7, alpha=0.75)
    e_med = df["evidence_words"].median()
    ax.axvline(e_med, color=PALETTE["accent_red"], linestyle="--", linewidth=1.8, label=f"Median ({e_med:.0f} words)")
    ax.set_title("Evidence Passage Word Count Distribution", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Words per Evidence Passage", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=9.5, fontweight="bold")
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
    ax.grid(axis="both", color="#E2E8F0", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig6_evidence_length_hist", fig_dir)

    # 7. Evidence length box plot by stance
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    box_palette = {"supports": PALETTE["soft_green"], "uncertain": PALETTE["blue_teal"], "refutes": PALETTE["accent_red"]}
    sns.boxplot(data=df, x="stance", y="evidence_words", order=stances, palette=box_palette, ax=ax,
                showmeans=True, meanprops={"marker": "D", "markeredgecolor": "#0F172A", "markerfacecolor": "#FFFFFF", "markersize": 6})
    ax.set_title("Evidence Length Variation Across Clinical Stances", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Harmonized Stance", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Words per Evidence Record", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, df["evidence_words"].quantile(0.99) + 20)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig7_evidence_length_box", fig_dir)

    # 8. Source-wise verdict distribution stacked bar chart
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    source_names = list(profile["source_distribution"]["counts"].keys())
    s_labels = ["HealthVer", "MEDIQ", "Hinglish", "HealthFC"]
    sup_vals = [profile["source_verdict_crosstab"].get("supports", {}).get(src, 0) for src in source_names]
    unc_vals = [profile["source_verdict_crosstab"].get("uncertain", {}).get(src, 0) for src in source_names]
    ref_vals = [profile["source_verdict_crosstab"].get("refutes", {}).get(src, 0) for src in source_names]
    x = np.arange(len(s_labels))
    w = 0.52
    p1 = ax.bar(x, sup_vals, w, label="Supports", color=PALETTE["soft_green"], edgecolor="#0F172A", linewidth=0.7, zorder=3)
    p2 = ax.bar(x, unc_vals, w, bottom=sup_vals, label="Uncertain", color=PALETTE["blue_teal"], edgecolor="#0F172A", linewidth=0.7, zorder=3)
    bottom_ref = np.array(sup_vals) + np.array(unc_vals)
    p3 = ax.bar(x, ref_vals, w, bottom=bottom_ref, label="Refutes", color=PALETTE["accent_red"], edgecolor="#0F172A", linewidth=0.7, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels, fontsize=10, fontweight="600")
    ax.set_title("Source-Wise Clinical Verdict Distribution (Stacked)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Records", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.5)
    ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    _save_all_formats(fig, "fig8_source_verdict_stacked", fig_dir)

    print(f"  [SUCCESS] All 8 publication figures generated in {fig_dir} (PNG, PDF, SVG).")


if __name__ == "__main__":
    run_comprehensive_dataset_analysis()
