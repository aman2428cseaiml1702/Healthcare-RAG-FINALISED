"""
Methodology Pipeline Diagram Generator
=====================================
Generates publication-standard black-and-white vector methodology diagrams:
- methodology_pipeline.dot (Graphviz format)
- methodology_pipeline.svg (Clean scalable vector graphics)
- methodology_pipeline.pdf (Vector publication document)
- methodology_pipeline.png (High-resolution 300 DPI raster)
Adheres to strict IEEE/ACM academic specification:
White rectangular boxes, crisp black borders, black typography, directional arrows.
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
FIG_DIR = CURRENT_DIR / "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def generate_methodology_pipeline():
    """Generates DOT, SVG, PDF, and PNG versions of the black-and-white methodology diagram."""
    print("=" * 75)
    print("  STAGE 12: BLACK-AND-WHITE VECTOR METHODOLOGY DIAGRAM GENERATION")
    print("=" * 75)

    # 1. Graphviz DOT specification
    dot_content = """digraph HealthcareRAGPipeline {
    rankdir=TB;
    fontname="Helvetica,Arial,sans-serif";
    node [fontname="Helvetica,Arial,sans-serif", shape=rectangle, style="solid,filled", fillcolor=white, color=black, penwidth=1.2, fontsize=10];
    edge [fontname="Helvetica,Arial,sans-serif", color=black, penwidth=1.0, arrowhead=vee, arrowsize=0.8, fontsize=9];

    // Stage 1: Input
    InputClaim [label="User Input Claim\\n(English, Hindi, or Hinglish)", shape=box];

    // Stage 2: Preprocessing
    subgraph cluster_prep {
        label = "Stage 1: Preprocessing & Language Normalization";
        style = dashed;
        color = black;
        penwidth = 0.8;
        LangDetect [label="Language Identification\\n(Devanagari / Roman Script / Hinglish)"];
        HinglishNorm [label="Phonetic & Morphological\\nNormalization (Hinglish -> Standard Hindi)"];
        TextClean [label="Text Sanitization\\n(Regex Tokenizer, Lowercasing, Noise Strip)"];
    }

    // Stage 3: Domain Filter
    subgraph cluster_domain {
        label = "Stage 2: Clinical Domain Verification Guardrail";
        style = dashed;
        color = black;
        penwidth = 0.8;
        DomainFilter [label="Healthcare Domain Filter\\n(Lexical & Semantic Entity Check)", shape=diamond, style=filled, fillcolor=white];
        NonHealthReject [label="Non-Health Rejection\\n(Early Exit: Risk=None)", shape=box];
    }

    // Stage 4: Dense Vector Retrieval
    subgraph cluster_retrieval {
        label = "Stage 3: Evidence Retrieval & Cascaded Architecture";
        style = dashed;
        color = black;
        penwidth = 0.8;
        Encoder [label="Multilingual MiniLM Encoder\\n(paraphrase-multilingual-MiniLM-L12-v2, 384-D)"];
        L2Norm [label="L2 Vector Normalization\\n(||v||_2 = 1.0)"];
        FAISSIndex [label="Curated Evidence FAISS IndexFlatIP\\n(8,694 Records, PubMed / Cochrane / KGMU)"];
        SimilarityCheck [label="Cosine Similarity Cutoff Filter\\n(High >= 0.35, Moderate >= 0.22)", shape=diamond, style=filled, fillcolor=white];
        LiveRetriever [label="Mode 2 Live Biomedical Egress\\n(PubMed e-utilities, Europe PMC, ClinicalTrials.gov)"];
    }

    // Stage 5: Verdict & Risk
    subgraph cluster_verdict {
        label = "Stage 4: Verdict Arbitration & Clinical Risk Assessment";
        style = dashed;
        color = black;
        penwidth = 0.8;
        CredWeighting [label="Credibility Tier Weighting\\n(Tier 1: Systematic Reviews > Tier 2: Fact-Checks)"];
        VerdictEngine [label="Consensus Stance Arbitration\\n(Supported / Refuted / Uncertain / No Evidence)"];
        RiskEngine [label="Clinical Risk & Impact Scoring\\n(Severity Level: High / Medium / Low / None)"];
        OutputReport [label="Evidence-Grounded Clinical Report\\n(Verdict, Risk Score, Cited References, Recommendation)"];
    }

    // Flow Connections
    InputClaim -> LangDetect;
    LangDetect -> HinglishNorm;
    HinglishNorm -> TextClean;
    TextClean -> DomainFilter;

    DomainFilter -> NonHealthReject [label="No (Non-Health)"];
    DomainFilter -> Encoder [label="Yes (Medical Claim)"];

    Encoder -> L2Norm;
    L2Norm -> FAISSIndex;
    FAISSIndex -> SimilarityCheck;

    SimilarityCheck -> CredWeighting [label="sim >= 0.22 (Mode 1 Match)"];
    SimilarityCheck -> LiveRetriever [label="sim < 0.22 (Corpus Fallback)"];
    LiveRetriever -> CredWeighting [label="Live Abstracts"];

    CredWeighting -> VerdictEngine;
    VerdictEngine -> RiskEngine;
    RiskEngine -> OutputReport;
}
"""
    dot_path = FIG_DIR / "methodology_pipeline.dot"
    with open(dot_path, "w", encoding="utf-8") as f:
        f.write(dot_content)
    print(f"  [SAVED] methodology_pipeline.dot -> {dot_path}")

    # 2. Publication Matplotlib Rendering (Vector PDF, Vector SVG, 300 DPI PNG)
    # Using clean black-and-white publication styling
    fig = plt.figure(figsize=(10, 13.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 135)
    ax.axis("off")

    def draw_box(x, y, w, h, text, shape="rect", is_dashed=False):
        style = "--" if is_dashed else "-"
        if shape == "diamond":
            poly = plt.Polygon([
                [x + w/2, y], [x + w, y + h/2], [x + w/2, y + h], [x, y + h/2]
            ], closed=True, facecolor="#ffffff", edgecolor="#000000", linewidth=1.2, linestyle=style, zorder=3)
            ax.add_patch(poly)
        else:
            rect = patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                facecolor="#ffffff", edgecolor="#000000", linewidth=1.2, linestyle=style, zorder=3
            )
            ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#000000", zorder=4)

    def draw_cluster(x, y, w, h, title):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="square,pad=0.5",
            facecolor="#ffffff", edgecolor="#475569", linewidth=0.9, linestyle="--", zorder=1
        )
        ax.add_patch(rect)
        ax.text(x + 2, y + h - 2.5, title, ha="left", va="top",
                fontsize=9, fontweight="bold", color="#334155", style="italic", zorder=2)

    def draw_arrow(x1, y1, x2, y2, label=None, label_side="right"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.2, mutation_scale=12),
                    zorder=2)
        if label:
            mx, my = (x1 + x2)/2, (y1 + y2)/2
            dx = 1.5 if label_side == "right" else -1.5
            ax.text(mx + dx, my, label, ha="left" if label_side == "right" else "right",
                    va="center", fontsize=7.5, fontweight="bold", color="#000000",
                    bbox=dict(facecolor="#ffffff", edgecolor="none", pad=1), zorder=5)

    # Header title
    ax.text(50, 132, "END-TO-END MULTILINGUAL HEALTHCARE MISINFORMATION VERIFICATION ARCHITECTURE",
            ha="center", va="top", fontsize=11, fontweight="bold", color="#000000")
    ax.text(50, 129.5, "Evidence-Grounded RAG Pipeline with Dual-Mode Cascaded Retrieval & Clinical Risk Assessment",
            ha="center", va="top", fontsize=8.5, style="italic", color="#334155")

    # Input Box
    draw_box(25, 120, 50, 5.5, "INPUT CLAIM\n(Multilingual: English, Hindi, Hinglish)")

    # Cluster 1: Preprocessing & Normalization
    draw_cluster(10, 97, 80, 20, "STAGE 1: PREPROCESSING & LANGUAGE NORMALIZATION")
    draw_box(14, 106, 32, 5.5, "Language Identification\n(Script Heuristic + FastText)")
    draw_box(54, 106, 32, 5.5, "Hinglish Phonetic Normalization\n(Transliterated Lexicon Mapping)")
    draw_box(30, 98.5, 40, 5.0, "Clinical Text Sanitization\n(Whitespace, Punctuation, Regex)")

    draw_arrow(50, 120, 30, 111.5)
    draw_arrow(50, 120, 70, 111.5)
    draw_arrow(30, 106, 50, 103.5)
    draw_arrow(70, 106, 50, 103.5)

    # Cluster 2: Domain Verification Guardrail
    draw_cluster(10, 77, 80, 17, "STAGE 2: CLINICAL DOMAIN VERIFICATION GUARDRAIL")
    draw_box(35, 83.5, 30, 6.5, "Health-Domain\nClassifier Filter", shape="diamond")
    draw_box(70, 83.5, 18, 6.0, "Non-Health Exit\n(Risk: None)")

    draw_arrow(50, 98.5, 50, 90)
    draw_arrow(65, 86.8, 70, 86.8, label="Non-Medical", label_side="right")

    # Cluster 3: Retrieval Pipeline
    draw_cluster(10, 39, 80, 35, "STAGE 3: DENSE EMBEDDING & CASCADED RETRIEVAL")
    draw_box(28, 67, 44, 5.0, "Multilingual MiniLM Embeddings\n(384-D, L2 Normalized)")
    draw_box(14, 57, 34, 6.5, "Mode 1: Dense Vector Index\n(FAISS IndexFlatIP, 8,694 Records)")
    draw_box(52, 57, 34, 6.5, "Dual Cosine Similarity Filter\n(High >= 0.35, Mod >= 0.22)", shape="diamond")
    draw_box(52, 42, 34, 6.5, "Mode 2: Live Biomedical Egress\n(PubMed, Europe PMC, ClinicalTrials)")

    draw_arrow(50, 83.5, 50, 72, label="Medical", label_side="right")
    draw_arrow(50, 67, 31, 63.5)
    draw_arrow(31, 57, 52, 60.2, label="Top-5 Evidence")
    draw_arrow(69, 57, 69, 48.5, label="Sim < 0.22 (Corpus Fallback)", label_side="right")

    # Cluster 4: Verdict & Risk Assessment
    draw_cluster(10, 4, 80, 32, "STAGE 4: VERDICT ARBITRATION & CLINICAL RISK ASSESSMENT")
    draw_box(18, 27, 30, 5.5, "Credibility Tier Weighting\n(Tier 1: Cochrane > Tier 2)")
    draw_box(52, 27, 34, 5.5, "Consensus Stance Arbitration\n(Supported, Refuted, Uncertain)")
    draw_box(30, 18, 40, 5.5, "Clinical Risk Stratification\n(High / Medium / Low / None)")
    draw_box(15, 6, 70, 8.5, "EVIDENCE-GROUNDED CLINICAL SUMMARY\n* Final Verdict Badge  * Confidence & Similarity Scores\n* Cited Biomedical Literature Links  * Actionable Guidance")

    draw_arrow(52, 60.2, 33, 32.5, label="Sim >= 0.22", label_side="left")
    draw_arrow(52, 45, 33, 32.5, label="Live Evidence", label_side="left")
    draw_arrow(48, 29.8, 52, 29.8)
    draw_arrow(69, 27, 50, 23.5)
    draw_arrow(50, 18, 50, 14.5)

    plt.tight_layout()

    # Save PNG (300 DPI), PDF, and SVG
    for ext in ["png", "pdf", "svg"]:
        out_path = FIG_DIR / f"methodology_pipeline.{ext}"
        if ext == "png":
            fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
        else:
            fig.savefig(out_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)

    print(f"  [SAVED] methodology_pipeline.png (300 DPI) -> {FIG_DIR}")
    print(f"  [SAVED] methodology_pipeline.pdf (Vector) -> {FIG_DIR}")
    print(f"  [SAVED] methodology_pipeline.svg (Vector) -> {FIG_DIR}")
    print("  [SUCCESS] All 4 methodology diagram artifacts successfully generated.")


if __name__ == "__main__":
    generate_methodology_pipeline()
