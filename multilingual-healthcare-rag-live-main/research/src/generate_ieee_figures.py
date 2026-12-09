"""
IEEE Publication Figure & Diagram Generator (Vector PDF + 300 DPI PNG)
======================================================================
Generates clean, non-overlapping IEEE double-column compatible figures
directly from verified CSV results in research_outputs/results/.
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "research_outputs"
RES = OUT / "results"
IEEE_FIG_PDF = OUT / "ieee_figures" / "pdf"
IEEE_FIG_PNG = OUT / "ieee_figures" / "png"
IEEE_FIG_PDF.mkdir(parents=True, exist_ok=True)
IEEE_FIG_PNG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

COLORS = ["#64748B", "#0284C7", "#0F766E", "#B91C1C", "#D97706"]


def save_fig(fig, name: str):
    fig.savefig(IEEE_FIG_PDF / f"{name}.pdf", format="pdf")
    fig.savefig(IEEE_FIG_PNG / f"{name}.png", format="png", dpi=300)
    plt.close(fig)


def draw_box(ax, x, y, w, h, text, fc="#F8FAFC", ec="#1E293B", fs=8.0, bold=False):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                 facecolor=fc, edgecolor=ec, linewidth=1.2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#0F172A", wrap=True)


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    draw_box(ax, 0.3, 4.3, 2.2, 0.8, "Multilingual Claim\n(EN / HI / Hinglish)", fc="#E0F2FE", ec="#0369A1", bold=True)
    draw_box(ax, 3.0, 4.3, 2.6, 0.8, "AI Contextual Layer\n(Interface Ready; Pending Key)\n+ Concept Bridging", fc="#FEF3C7", ec="#B45309")
    draw_box(ax, 6.2, 4.3, 2.2, 0.8, "MiniLM Domain Gate\n(tau=0.35, 93.29% Acc)", fc="#DCFCE7", ec="#15803D", bold=True)
    draw_box(ax, 8.7, 4.3, 1.1, 0.8, "Non-Health\nExit", fc="#FEE2E2", ec="#B91C1C", bold=True)

    draw_box(ax, 0.6, 2.5, 3.6, 1.0, "Curated Dataset RAG\n(6,694 Verified Records)\nE5-Small + MiniLM + BM25", fc="#E0F2FE", ec="#0369A1")
    draw_box(ax, 5.4, 2.5, 4.0, 1.0, "Live Biomedical API RAG\nPubMed | Europe PMC | ClinicalTrials.gov\n(Deduplicated & Cosine-Ranked)", fc="#E0F2FE", ec="#0369A1")

    draw_box(ax, 1.8, 1.2, 6.4, 0.8, "Evidence Deduplication, Source Integration & AI Reranking Interface\n(Top-3 Candidate Passages + Provenance Preservation)", fc="#F1F5F9", ec="#334155")
    draw_box(ax, 0.6, 0.1, 4.2, 0.75, "mDeBERTa-v3 NLI Verification\n(max_decisive Aggregation, tau=0.35)", fc="#DCFCE7", ec="#15803D", bold=True)
    draw_box(ax, 5.4, 0.1, 4.0, 0.75, "Calibrated Verdict + Citations\n(Supported | Refuted | Uncertain)", fc="#EDE9FE", ec="#6D28D9", bold=True)

    arrows = [
        ((2.5, 4.7), (3.0, 4.7)),
        ((5.6, 4.7), (6.2, 4.7)),
        ((8.4, 4.7), (8.7, 4.7)),
        ((7.0, 4.3), (2.4, 3.5)),
        ((7.4, 4.3), (7.4, 3.5)),
        ((2.4, 2.5), (3.6, 2.0)),
        ((7.4, 2.5), (6.2, 2.0)),
        ((4.5, 1.2), (2.7, 0.85)),
        ((4.8, 0.47), (5.4, 0.47)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#334155"))

    ax.set_title("Dual-Mode Multilingual Healthcare Verification Architecture (Implemented & Pending Components)", pad=6)
    save_fig(fig, "fig1_ieee_architecture")


def fig2_methodology():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    stages = [
        ("1. Audit & Split", "6,694 Verified\nVal=151 | Test=149\nIndep=210 (0 Leak)"),
        ("2. Domain Gate", "MiniLM (tau=0.35)\n+ Concept Bridging\n93.29% Domain Acc"),
        ("3. Dual Retrieval", "E5-Small Curated\n+ Live PubMed/EPMC\n/ClinicalTrials.gov"),
        ("4. NLI Inference", "mDeBERTa-v3-base\nmax_decisive Top-3\n(tau=0.35, m=0.05)"),
        ("5. Validation", "Bootstrap 95% CI\nMcNemar + Holm\nECE & Robustness"),
    ]
    for i, (title, body) in enumerate(stages):
        x = 0.2 + i * 1.96
        draw_box(ax, x, 0.45, 1.72, 1.6, f"{title}\n\n{body}", fc="#F8FAFC" if i % 2 == 0 else "#EFF6FF", ec="#1E40AF", fs=7.8, bold=False)
        if i < 4:
            ax.annotate("", xy=(x + 1.94, 1.25), xytext=(x + 1.74, 1.25), arrowprops=dict(arrowstyle="->", lw=1.4, color="#1E40AF"))
    ax.set_title("End-to-End Experimental & Verification Methodology Pipeline", pad=4)
    save_fig(fig, "fig2_methodology_pipeline")


def fig3_dataset_dist():
    ev = pd.read_csv(ROOT / "research" / "data" / "processed" / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ind = pd.read_csv(ROOT / "research" / "data" / "evaluation" / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ct1 = pd.crosstab(ev["language"], ev["stance"])[["supports", "refutes", "uncertain"]]
    ct1.plot(kind="bar", stacked=True, ax=axes[0], color=["#0F766E", "#B91C1C", "#64748B"], edgecolor="white")
    axes[0].set_title("Verified Corpus (N=6,694): Hindi Imbalance")
    axes[0].set_ylabel("Record Count")
    axes[0].set_xlabel("Language")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(["Supported", "Refuted", "Uncertain"], frameon=False)

    ct2 = pd.crosstab(ind["language"], ind["ground_truth_label"])
    ct2.plot(kind="bar", stacked=True, ax=axes[1], color=["#D97706", "#B91C1C", "#0F766E", "#64748B"], edgecolor="white")
    axes[1].set_title("Fresh Independent Benchmark (N=210)")
    axes[1].set_ylabel("Claim Count")
    axes[1].set_xlabel("Language")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig3_dataset_and_language_dist")


def fig4_main_comparison():
    df = pd.read_csv(RES / "VERIFIED_EXPERIMENTAL_RESULTS.csv")
    df = df[~df["model"].str.startswith("Majority")].copy()
    short = {
        "BM25 Baseline": "BM25",
        "MiniLM Baseline": "MiniLM",
        "E5 + mDeBERTa (Baseline)": "E5+NLI\n(Base)",
        "Optimized Pipeline (MiniLM Gate + E5 + max_decisive NLI)": "Optimized\nDual-Mode",
    }
    df["short"] = df["model"].map(short)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, sp, maj in [
        (axes[0], "Exploratory Test (N=149)", 0.4362),
        (axes[1], "Independent Test (N=210)", 0.4048),
    ]:
        sub = df[df["split"] == sp]
        x = np.arange(len(sub))
        w = 0.35
        b1 = ax.bar(x - w / 2, sub["accuracy"], w, label="Accuracy", color="#0284C7")
        b2 = ax.bar(x + w / 2, sub["macro_f1"], w, label="Macro F1", color="#0F766E")
        ax.axhline(maj, ls="--", color="#B91C1C", lw=1.2, label=f"Majority ({maj*100:.1f}%)")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["short"])
        ax.set_ylim(0, 0.62)
        ax.set_title(sp)
        ax.legend(frameon=False, loc="upper left", fontsize=7.5)
        ax.grid(axis="y", ls=":", alpha=0.5)
    axes[0].set_ylabel("Score (0–1)")
    fig.tight_layout()
    save_fig(fig, "fig4_main_model_comparison")


def fig5_language_wise():
    df = pd.read_csv(RES / "LANGUAGE_WISE_RESULTS.csv")
    sub = df[(df["split"] == "Exploratory Test (N=149)") & (df["model"].isin(["MiniLM Baseline", "E5 + mDeBERTa (Baseline)", "Optimized Pipeline (MiniLM Gate + E5 + max_decisive NLI)"]))]
    short = {"MiniLM Baseline": "MiniLM", "E5 + mDeBERTa (Baseline)": "E5+NLI (Base)", "Optimized Pipeline (MiniLM Gate + E5 + max_decisive NLI)": "Optimized"}
    sub = sub.copy()
    sub["short"] = sub["model"].map(short)

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    piv = sub.pivot(index="language", columns="short", values="accuracy")[["MiniLM", "E5+NLI (Base)", "Optimized"]]
    piv.plot(kind="bar", ax=ax, color=["#64748B", "#0284C7", "#0F766E"], edgecolor="white")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7.5, padding=2)
    ax.set_ylim(0, 0.58)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Language")
    ax.set_title("Language-Wise Accuracy on Exploratory Test (N=149)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    save_fig(fig, "fig5_language_wise_performance")


def fig6_live_rag():
    df = pd.read_csv(RES / "LIVE_RAG_COMPARISON.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    x = np.arange(len(df))
    w = 0.28
    b1 = ax.bar(x - w, df["accuracy"], w, label="Accuracy", color="#0284C7")
    b2 = ax.bar(x, df["macro_f1"], w, label="Macro F1", color="#0F766E")
    b3 = ax.bar(x + w, df["coverage"], w, label="Coverage", color="#D97706")
    for b in list(b1) + list(b2) + list(b3):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df["mode"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Dual-Mode Retrieval Comparison (N=90 Stratified Claims)")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    save_fig(fig, "fig6_live_rag_comparison")


def fig7_confusion_matrix():
    p149 = pd.read_csv(RES / "EXPLORATORY_TEST_PREDICTIONS_FINAL.csv")
    sub = p149[p149["model"] == "Optimized Pipeline (MiniLM Gate + E5 + max_decisive NLI)"]
    labels = ["Supported", "Refuted", "Uncertain", "Non-Health"]
    cm = confusion_matrix(sub["ground_truth"], sub["predicted"], labels=labels)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted Verdict")
    ax.set_ylabel("Ground-Truth Verdict")
    ax.set_title("Optimized Pipeline Confusion Matrix (Exploratory Test, N=149)")
    fig.tight_layout()
    save_fig(fig, "fig7_confusion_matrix_final")


def fig8_ablation_and_robustness():
    abl = pd.read_csv(RES / "FINAL_ABLATION_RESULTS.csv")
    rob = pd.read_csv(RES / "ROBUSTNESS_RESULTS.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    y = np.arange(len(abl))
    axes[0].barh(y, abl["macro_f1"], color="#0F766E", alpha=0.85, label="Macro F1")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(abl["configuration"], fontsize=7.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Macro F1 (N=149)")
    axes[0].set_title("Controlled Architecture Ablation")
    for i, v in enumerate(abl["macro_f1"]):
        axes[0].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=7.5)
    axes[0].set_xlim(0, max(abl["macro_f1"]) + 0.08)

    rob_grp = rob.groupby("category")[["minilm_correct", "optimized_correct"]].mean()
    rob_grp.plot(kind="barh", ax=axes[1], color=["#64748B", "#0284C7"])
    axes[1].set_xlabel("Pass Rate (0–1)")
    axes[1].set_ylabel("")
    axes[1].set_title("Multilingual Robustness Suite (N=14)")
    axes[1].legend(["MiniLM Baseline", "Optimized Pipeline"], frameon=False, fontsize=7.5)
    axes[1].set_xlim(0, 1.15)
    fig.tight_layout()
    save_fig(fig, "fig8_ablation_and_robustness")


def fig9_stats_and_calibration():
    st = pd.read_csv(RES / "STATISTICAL_VALIDATION.csv")
    sub = st[st["split"] == "Exploratory Test (N=149)"].copy()
    cal = pd.read_csv(RES / "CALIBRATION_RESULTS.csv")
    csub = cal[cal["split"] == "Exploratory Test (N=149)"]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    short = {
        "BM25 Baseline": "BM25",
        "MiniLM Baseline": "MiniLM",
        "E5 + mDeBERTa (Baseline)": "E5+NLI (Base)",
        "Optimized Pipeline (MiniLM Gate + E5 + max_decisive NLI)": "Optimized",
    }
    sub["short"] = sub["model"].map(short)
    lows = [float(x.strip("[]").split(",")[0]) for x in sub["acc_ci_low"] if "acc_ci_low" in sub.columns] if "acc_ci_low" in sub.columns else [float(s.strip("[]").split(",")[0]) for s in sub["acc_95ci"]]
    highs = [float(s.strip("[]").split(",")[1]) for s in sub["acc_95ci"]]
    means = sub["accuracy"].values
    errs = [means - np.array(lows), np.array(highs) - means]

    axes[0].errorbar(means, np.arange(len(sub)), xerr=errs, fmt="o", color="#0284C7", ecolor="#334155", capsize=4)
    axes[0].axvline(0.4362, ls="--", color="#B91C1C", label="Majority (43.62%)")
    axes[0].set_yticks(np.arange(len(sub)))
    axes[0].set_yticklabels(sub["short"])
    axes[0].set_xlabel("Accuracy (95% Grouped Bootstrap CI)")
    axes[0].set_title("Bootstrap 95% CIs (Exploratory N=149)")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[0].grid(axis="x", ls=":", alpha=0.5)

    csub = csub.copy()
    csub["short"] = csub["model"].map(short)
    x = np.arange(len(csub))
    axes[1].bar(x - 0.18, csub["ece_10bin"], 0.35, label="ECE (10-bin)", color="#D97706")
    axes[1].bar(x + 0.18, csub["brier_score"], 0.35, label="Brier Score", color="#64748B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(csub["short"], rotation=15)
    axes[1].set_ylabel("Calibration Error (Lower = Better)")
    axes[1].set_title("Confidence Calibration (Exploratory N=149)")
    axes[1].legend(frameon=False, fontsize=7.5)
    axes[1].grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    save_fig(fig, "fig9_statistical_ci_and_calibration")


def fig10_error_taxonomy():
    p149 = pd.read_csv(RES / "EXPLORATORY_TEST_PREDICTIONS_FINAL.csv")
    sub = p149[p149["model"] == "Optimized Pipeline (MiniLM Gate + E5 + max_decisive NLI)"]
    errs = sub[sub["ground_truth"] != sub["predicted"]]
    cats = []
    for r in errs.itertuples(index=False):
        if r.predicted == "Uncertain" and r.ground_truth in ("Supported", "Refuted"):
            cats.append("Excessive Uncertainty (NLI Neutral Bias)")
        elif r.ground_truth == "Uncertain" and r.predicted in ("Supported", "Refuted"):
            cats.append("Overconfident Decisive Prediction")
        elif r.ground_truth == "Non-Health" or r.predicted == "Non-Health":
            cats.append("Domain Gate Mismatch")
        else:
            cats.append("Polarity Inversion (Supp <-> Ref)")
    vc = pd.Series(cats).value_counts()
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    vc.plot(kind="barh", ax=ax, color="#B91C1C", alpha=0.85)
    ax.invert_yaxis()
    for i, v in enumerate(vc.values):
        ax.text(v + 0.8, i, f"{v} ({v/len(errs)*100:.1f}%)", va="center", fontsize=8.0)
    ax.set_xlim(0, max(vc.values) + 14)
    ax.set_xlabel("Error Count (Exploratory Test N=149)")
    ax.set_title(f"Error Taxonomy of Optimized Pipeline ({len(errs)}/{len(sub)} Errors)")
    fig.tight_layout()
    save_fig(fig, "fig10_error_taxonomy")


def main():
    fig1_architecture()
    fig2_methodology()
    fig3_dataset_dist()
    fig4_main_comparison()
    fig5_language_wise()
    fig6_live_rag()
    fig7_confusion_matrix()
    fig8_ablation_and_robustness()
    fig9_stats_and_calibration()
    fig10_error_taxonomy()
    print(f"Generated 10 IEEE vector PDF & 300 DPI PNG figures in {IEEE_FIG_PDF.parent}")


if __name__ == "__main__":
    main()
