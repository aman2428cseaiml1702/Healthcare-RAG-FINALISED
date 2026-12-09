"""Publish the Phase 2 audit and diagnostics without importing historical figures."""

import json
import shutil
import textwrap
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from research_evaluation.evaluate_all_retrievers import HERE, load_csv

OUT = HERE / "phase2"
PALETTE = ["#22577A", "#16839B", "#4DA997", "#79C69A", "#CDE68E"]


def export(name, table):
    table.to_csv(OUT / (name + ".csv"), index=False, float_format="%.4f")
    (OUT / (name + ".md")).write_text(table.fillna("").to_markdown(index=False, floatfmt=".4f"),
                                     encoding="utf-8")
    (OUT / (name + ".tex")).write_text(table.to_latex(index=False, escape=True, float_format="%.4f"),
                                      encoding="utf-8")


def figure(name, series, xlabel, horizontal=False):
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(series))]
    if horizontal:
        ax.barh(["\n".join(textwrap.wrap(str(label), 42)) for label in series.index], series, color=colors)
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()
    else:
        ax.bar(series.index, series, color=colors)
        ax.set_ylabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if horizontal else "y", alpha=.18)
    ax.set_axisbelow(True)
    for fmt in ["png", "pdf", "svg"]:
        fig.savefig(OUT / "figures" / (name + "." + fmt), dpi=300, facecolor="white")
    plt.close(fig)


def main():
    (OUT / "figures").mkdir(exist_ok=True)
    leakage = json.loads((OUT / "leakage_summary.json").read_text(encoding="utf-8"))
    status = pd.read_csv(OUT / "computational_efficiency.csv")
    diagnostics = pd.read_csv(OUT / "legacy_diagnostic_comparison.csv")
    composition = pd.read_csv(OUT / "dataset_composition.csv")
    preds = pd.read_csv(OUT / "individual_predictions.csv")
    verified = status[["model"]].assign(status="Unavailable",
                reason="No independently verified, split-grouped test labels")
    export("verified_model_comparison", verified)
    export("leakage_analysis", pd.json_normalize(leakage, sep=".").T.reset_index().set_axis(
        ["check", "value"], axis=1))
    reasons = {
        "retrieval_metrics": "No independent evidence-ID relevance judgments",
        "robustness_results": "No independently reviewed transformations or cross-language group IDs",
        "ablation_results": "No controlled paired experiment on reviewed claims",
        "local_vs_live": "No privacy-cleared query set or contemporaneous captured live evidence",
        "statistical_significance": "No verified claim groups or complete paired model predictions",
        "verified_test_dataset": "No independent reviewer and provenance records",
    }
    manifest = json.loads((OUT / "execution_manifest.json").read_text(encoding="utf-8"))
    specs = []
    for model, spec in manifest["config"]["models"].items():
        specs.append(dict(model=model, name=spec["name"], model_id=spec["model_id"],
                          dimensions=spec["dimension"], prefixes=" / ".join(
                              [spec["prefix_query"], spec["prefix_passage"]]).strip(" /"),
                          indexing="FAISS IndexFlatIP, float32",
                          theoretical_vector_bytes=4 * spec["dimension"] * leakage["indexed_rows"]))
    specs.extend([
        dict(model="TF-IDF", name="Word and character TF-IDF", indexing="Sparse document matrices"),
        dict(model="BM25", name="BM25Okapi", indexing="Token frequency tables, k1=1.5, b=0.75"),
    ])
    export("retriever_specifications", pd.DataFrame(specs))
    export("coverage_diagnostics", diagnostics[["suite", "model", "n", "coverage",
           "abstention_rate", "answered_accuracy", "incorrect_answer_rate", "accuracy"]])
    for name, reason in reasons.items():
        unavailable = (verified[["model"]].assign(status="Unavailable", reason=reason)
                       if name == "retrieval_metrics" else
                       pd.DataFrame([{"status": "Unavailable", "reason": reason}]))
        export(name, unavailable)
    errors = preds.loc[(preds.suite == "legacy300") &
                       (preds.reference_verdict != preds.predicted_verdict)].copy()
    errors["error_category"] = errors.predicted_verdict.map({
        "Non-Health": "domain gate disagreement", "No Relevant Evidence": "abstention disagreement"
    }).fillna("verdict disagreement")
    errors["interpretation"] = "Provisional. Compare evidence and adjudicate the legacy label."
    errors = errors.groupby("model").head(10)
    export("qualitative_error_examples", errors.drop(columns=[
        "latency_ms", "query_embedding_ms", "retrieval_ms"]))
    for table in ["legacy_diagnostic_comparison", "language_wise_results", "computational_efficiency",
                  "dataset_statistics", "dataset_composition", "literature_comparison"]:
        export(table, pd.read_csv(OUT / (table + ".csv")))

    corpus = composition[composition.dataset == "corpus"]
    for field, name, horizontal in [("source", "source_distribution", True),
                                    ("language", "language_distribution", False)]:
        counts = corpus[corpus.dimension == field].groupby("group")["count"].sum().sort_values(ascending=False)
        figure(name, counts, "Evidence records", horizontal)
    stance = corpus[corpus.dimension == "source"].groupby("label")["count"].sum()
    figure("verdict_distribution", stance, "Evidence records")
    evidence = load_csv(HERE.parent / "data" / "evidence_dataset.csv")
    from research_evaluation.lexical_baselines import tokens
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    ax.hist(evidence.evidence_text.map(lambda text: len(tokens(text))), bins=35, color=PALETTE[0])
    ax.set(xlabel="Evidence length (Unicode word tokens)", ylabel="Evidence records")
    ax.spines[["top", "right"]].set_visible(False)
    for fmt in ["png", "pdf", "svg"]:
        fig.savefig(OUT / "figures" / ("evidence_length." + fmt), dpi=300, facecolor="white")
    plt.close(fig)
    legacy = diagnostics[diagnostics.suite == "legacy300"].set_index("model")
    figure("diagnostic_verdict_agreement", 100 * legacy.accuracy,
           "Agreement with candidate labels (%)", True)
    figure("diagnostic_macro_f1", legacy.macro_f1, "Macro F1 against candidate labels", True)
    for ext in ["dot", "svg", "pdf"]:
        shutil.copyfile(HERE / "figures" / ("methodology_pipeline." + ext),
                        OUT / ("methodology_pipeline." + ext))

    summary = [
        ("Historical results", "The earlier run log records orchestration completion. The evaluator "
         "hard-codes four dense models' results. Its MiniLM function labels a token-overlap proxy as "
         "retrieval and can use the expected verdict and evidence to construct a prediction. The "
         "previous retrieval table also derives metrics from other scores rather than judging evidence. "
         "All five historical percentages lack valid prediction records. With three equally "
         "sized groups, 93%, 88% and 86% yield 267 correct out of 300, or 89.00%."),
        ("Dataset and overlap", f"The input has {leakage['corpus_rows']:,} records. The Phase 2 "
         f"index has {leakage['indexed_rows']:,} records after quarantining "
         f"{leakage['mediq_quarantined']:,} MEDIQ rows pending provenance and privacy review. "
         f"The text audit excluded {leakage['removed_evidence_rows']} exact or normalized matches "
         f"and flagged {leakage['near_pairs_for_review']} character n-gram pairs. The 35-claim suite "
         f"shares {leakage['normalized_35_300_overlap']} normalized claims with the 300-claim suite. "
         "The loader preserves the candidate labels for reproducibility. The builder uses answer "
         "keywords for some Hindi labels and does not establish independent annotation or translation groups."),
        ("Executed diagnostics", "TF-IDF averages word unigram/bigram cosine and within-word character "
         "3- to 5-gram cosine. BM25Okapi uses k1 = 1.5 and b = 0.75. Both use Unicode NFKC and "
         "case folding and retain Devanagari marks. A strictly positive lexical score qualifies a "
         "candidate for the existing verdict engine. The engine receives a unit eligibility indicator, "
         "while the original score controls rank. This fixed diagnostic rule has no validation-set "
         "calibration. The keyword domain gate is shared and domain accuracy is reported separately."),
        ("Dense execution", f"{len(status[(status.model.str.startswith('model_')) & (status.status == 'legacy diagnostic')])} dense models completed. See the efficiency table for model-level outcomes. "
         "The preliminary "
         "35-claim suite is evaluated separately for each completed model."),
        ("Scientific validity", "Similarity ranks text. Relevance concerns whether a document addresses "
         "the claim. Credibility concerns provenance and trustworthiness, and strength concerns "
         "design, applicability, and certainty of the scientific results. Verdict confidence requires "
         "independent calibration. Clinical harm requires a separate label and assessment."),
        ("Research questions", "RQ1 has descriptive language diagnostics only. RQ2 has two executed "
         "lexical baselines and no dense results. RQ3 lacks dense efficiency measurements. RQ4 needs "
         "paired normalization runs on reviewed groups. RQ5 needs privacy-cleared queries and dated "
         "live snapshots. RQ6 needs independent validation and a frozen threshold. RQ7 needs "
         "independently checked spelling, paraphrase, negation, code-mix, and generalization variants."),
        ("Ethics and scope", "The framework supports evidence discovery and preliminary verification. "
         "Diagnosis and treatment require qualified human oversight. Incorrect verdicts can delay care "
         "or undermine effective interventions. Source age, language coverage and uneven corpus "
         "composition can create differential errors. The public-facing application should avoid "
         "conveying cosine as truth probability, and live retrieval should receive only privacy-cleared "
         "queries. Evidence-quality reranking requires verified study metadata and an evaluation protocol."),
        ("Computational complexity", "Exhaustive FAISS inner-product ranking uses O(Nd) search time "
         "and O(Nd) raw storage for N records of dimension d, or 4Nd bytes for float32. Serialized "
         "size includes representation overhead. Process resident memory snapshots differ from peak "
         "RAM and from model weights alone. TF-IDF stores sparse features and BM25Okapi scores across "
         "the indexed corpus. Hardware and package versions are recorded in the manifest."),
    ]
    for row in diagnostics.itertuples():
        summary.insert(3, (f"{row.model} / {row.suite}",
                          f"Verdict agreement {row.correct}/{row.n} ({row.accuracy:.2%}), macro F1 "
                          f"{row.macro_f1:.4f}, domain agreement {row.domain_accuracy:.2%}."))
    text = "# Final research findings\n\nPhase 2 audit and exploratory diagnostics\n\n"
    text += "\n\n".join(f"## {heading}\n\n{content}" for heading, content in summary)
    (OUT / "FINAL_RESEARCH_FINDINGS.md").write_text(text + "\n", encoding="utf-8")
    styles = getSampleStyleSheet()
    body = [Paragraph("Final research findings", styles["Title"]),
            Paragraph("Phase 2 audit and exploratory diagnostics", styles["Heading3"])]
    for heading, content in summary:
        body.extend([Paragraph(escape(heading), styles["Heading2"]),
                     Paragraph(escape(content), styles["BodyText"]), Spacer(1, 8)])
    SimpleDocTemplate(str(OUT / "FINAL_RESEARCH_FINDINGS.pdf"), title="Final research findings").build(body)
    result = {path.stem: json.loads(pd.read_csv(path).to_json(orient="records"))
              for path in OUT.glob("*.csv") if "worksheet" not in path.name}
    (OUT / "all_experimental_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def package():
    target = OUT / "research_paper_assets.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path != target and "cache" not in path.relative_to(OUT).parts:
                archive.write(path, path.relative_to(OUT))
        for path in sorted(HERE.glob("*.py")):
            if path.name in {"lexical_baselines.py", "advanced_leakage_analysis.py",
                             "evaluate_all_retrievers.py", "generate_research_report.py", "run_all_experiments.py"}:
                archive.write(path, Path("scripts") / path.name)
        for name in ["config.yaml", "requirements.txt", "export_phase2_workbook.mjs"]:
            archive.write(HERE / name, Path("scripts") / name)


if __name__ == "__main__":
    main()
    package()





