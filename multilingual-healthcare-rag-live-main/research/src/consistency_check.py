"""
Automated Consistency Check (Section 24)
========================================
Verifies that key numbers in RESEARCH_PAPER_COMPLETE_FINDINGS.md and
METRIC_VERIFICATION_REPORT.md match the underlying CSVs in research_outputs/results/.
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "research_outputs"
RES = OUT / "results"


def main():
    md = (OUT / "RESEARCH_PAPER_COMPLETE_FINDINGS.md").read_text(encoding="utf-8")
    mvr = (OUT / "METRIC_VERIFICATION_REPORT.md").read_text(encoding="utf-8")
    mc = pd.read_csv(RES / "model_comparison.csv")
    mdeb = pd.read_csv(RES / "mdeberta_e5_comparison.csv")
    live = pd.read_csv(RES / "live_rag_comparison.csv")
    cal = pd.read_csv(RES / "calibration_results.csv")

    checks = []
    # Check E5-Small (Original) + mDeBERTa NLI
    e5 = mdeb[mdeb["model"] == "E5-Small (Original) + mDeBERTa NLI"].iloc[0]
    checks.append((f"E5-Small + mDeBERTa Acc {e5['accuracy']:.4f}", f"{e5['accuracy']:.4f}" in md))
    checks.append((f"E5-Small + mDeBERTa F1 {e5['macro_f1']:.4f}", f"{e5['macro_f1']:.4f}" in md))

    # Check Gold Evidence + mDeBERTa NLI (Test)
    gold_nli = mdeb[mdeb["model"] == "Gold Evidence + mDeBERTa NLI (test)"].iloc[0]
    checks.append((f"Gold + mDeBERTa Test Acc {gold_nli['accuracy']:.4f}", f"{gold_nli['accuracy']:.4f}" in md))
    checks.append((f"Gold + mDeBERTa Test F1 {gold_nli['macro_f1']:.4f}", f"{gold_nli['macro_f1']:.4f}" in md))

    # Check Live RAG Combined accuracy
    comb = live[live["mode"] == "Combined + NLI"].iloc[0]
    checks.append((f"Live RAG Combined Acc {comb['accuracy']:.4f}", f"{comb['accuracy']:.4f}" in md))

    # Check Legacy MiniLM & Calibration ECE in METRIC_VERIFICATION_REPORT.md
    minilm = mc[(mc["scope"] == "Held-Out Test (N=149)") & (mc["model"] == "minilm")].iloc[0]
    checks.append((f"Legacy MiniLM Acc {minilm['accuracy']:.4f} in MVR", f"{minilm['accuracy']:.4f}" in mvr))
    iso_ece = cal[cal["method"].str.contains("Isotonic")].iloc[0]["ece"]
    checks.append((f"Isotonic ECE {iso_ece:.4f} in MVR", f"{iso_ece:.4f}" in mvr))

    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    assert all(ok for _, ok in checks), "Consistency check failed!"
    print("[SUCCESS] All automated consistency checks passed.")


if __name__ == "__main__":
    main()
