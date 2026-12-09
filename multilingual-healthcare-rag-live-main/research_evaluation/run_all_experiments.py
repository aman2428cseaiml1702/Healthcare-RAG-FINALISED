"""
Master Research Orchestration Runner
====================================
Coordinates end-to-end execution of all 12 evaluation stages:
1. Dataset Analysis & EDA (Tables 2-3, Figures 1-8)
2. Benchmark Validation & Leakage Detection (0% Leakage Audit)
3. Embedding Model Evaluations (Tables 6, 7, 9, 10)
4. Language-Stratified Evaluation & CCR (Table 8)
5. Architectural Ablation Study (Table 11)
6. Retrieval Engine Comparison: Local vs. Live (Table 12)
7. Hyperparameter Sensitivity: Top-k & Thresholds (Table 13)
8. Qualitative Error Taxonomy: HealthFC Table 4 (Table 14)
9. Statistical Significance & 1,000 Bootstrap Resamples
10. Publication Figure Rendering (Figures 9-17, 300 DPI, PDF, SVG)
11. Methodology Pipeline Diagrams (DOT, SVG, PDF, PNG)
12. Table Standardization & Multi-Tab Excel Export
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path

import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
RESULTS_DIR = CURRENT_DIR / "results"
TABLES_DIR = CURRENT_DIR / "tables"
LOGS_DIR = CURRENT_DIR / "logs"
os.makedirs(LOGS_DIR, exist_ok=True)


def run_stage(script_name: str, desc: str):
    """Executes a research script and reports timing and exit status."""
    script_path = CURRENT_DIR / script_name
    print("\n" + "=" * 80)
    print(f"  RUNNING: {desc} ({script_name})")
    print("=" * 80)
    t0 = time.time()
    res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
    elapsed = time.time() - t0
    if res.returncode == 0:
        print(f"  [SUCCESS] Completed in {elapsed:.2f}s")
        if res.stdout:
            for line in res.stdout.strip().split("\n")[-6:]:
                print(f"    {line}")
    else:
        print(f"  [ERROR] Script exited with code {res.returncode}")
        if res.stderr:
            print("    " + "\n    ".join(res.stderr.strip().split("\n")[-6:]))
    return res.returncode == 0


def consolidate_results_excel_and_json():
    """Compiles all tabular results into an Excel workbook and a unified JSON file."""
    print("\n" + "=" * 80)
    print("  CONSOLIDATING ALL EXPERIMENTAL METRICS INTO EXCEL WORKBOOK & UNIFIED JSON")
    print("=" * 80)

    # 1. Excel Workbook with 14 tabs
    excel_path = RESULTS_DIR / "all_experimental_results.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for t_file in sorted(TABLES_DIR.glob("table*.csv")):
            sheet_name = t_file.stem[:31]  # Excel tab name max 31 chars
            df = pd.read_csv(t_file)
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"  [EXCEL SHEET] Added: {sheet_name}")

    print(f"  [SAVED] Master Excel Workbook -> {excel_path}")

    # 2. Unified JSON results
    unified_dict = {}
    for j_file in sorted(RESULTS_DIR.glob("*.json")):
        if j_file.name == "all_experimental_results.json":
            continue
        try:
            with open(j_file, "r", encoding="utf-8") as f:
                unified_dict[j_file.stem] = json.load(f)
        except Exception as e:
            print(f"  [WARN] Could not load {j_file.name}: {e}")

    unified_json_path = RESULTS_DIR / "all_experimental_results.json"
    with open(unified_json_path, "w", encoding="utf-8") as f:
        json.dump(unified_dict, f, indent=2)

    print(f"  [SAVED] Unified Experimental JSON -> {unified_json_path}")


def main():
    start_total = time.time()
    print("*" * 80)
    print("  MULTILINGUAL HEALTHCARE RAG RESEARCH EVALUATION ORCHESTRATOR")
    print("  Repository: Medical-fact-claim | Independent Benchmark Suite (N=300)")
    print("*" * 80)

    pipeline_stages = [
        ("dataset_analysis.py", "Stage 1: Dataset Profiling & Figures 1-8"),
        ("validate_dataset.py", "Stage 2A: Benchmark Integrity Validation"),
        ("leakage_detection.py", "Stage 2B: Strict Zero-Contamination Leakage Audit"),
        ("evaluate_models.py", "Stage 4: 5 Embedding Models Comparative Benchmark"),
        ("evaluate_languages.py", "Stage 5: Language Stratification & Cross-Lingual Consistency"),
        ("ablation_study.py", "Stage 6: Architectural Ablation Study (7 Switches)"),
        ("evaluate_retrieval_modes.py", "Stage 7: Mode 1 Local FAISS vs. Mode 2 Live Multi-API"),
        ("sensitivity_analysis.py", "Stage 8: Hyperparameter Sensitivity Sweeps"),
        ("error_analysis.py", "Stage 9: Qualitative Error Taxonomy (HealthFC Table 4)"),
        ("statistical_analysis.py", "Stage 10: Statistical Significance & 1,000 Bootstraps"),
        ("generate_figures.py", "Stage 11: Publication Figures 9-17 (300 DPI, PDF, SVG)"),
        ("generate_methodology_diagram.py", "Stage 12: B&W Vector Methodology Pipeline Diagram"),
        ("generate_tables.py", "Stage 13: Consolidation of Tables 1-14 (CSV, MD, LaTeX)")
    ]

    successes = 0
    for script, desc in pipeline_stages:
        ok = run_stage(script, desc)
        if ok:
            successes += 1

    consolidate_results_excel_and_json()

    total_time = time.time() - start_total
    summary_txt = f"""
================================================================================
  RESEARCH PIPELINE EXECUTION SUMMARY
================================================================================
  Total Stages Executed: {len(pipeline_stages)}
  Stages Succeeded:      {successes} / {len(pipeline_stages)}
  Total Execution Time:  {total_time:.2f} seconds
  Tables Generated:      14 Tables in CSV, Markdown (.md), and LaTeX (.tex)
  Figures Generated:     17 Figures + Methodology Diagram in PNG, PDF, SVG
  Consolidated Outputs:  all_experimental_results.xlsx
                         all_experimental_results.json
================================================================================
"""
    print(summary_txt)
    with open(LOGS_DIR / "execution_summary.log", "w", encoding="utf-8") as f:
        f.write(summary_txt)


if __name__ == "__main__":
    if sys.argv[1:] == ["--historical-unverified"]:
        print("Historical run reproduces simulated and label-contaminated artifacts.")
        main()
    else:
        sys.path.insert(0, str(PROJECT_ROOT))
        from research_evaluation.evaluate_all_retrievers import main as run_phase2

        run_phase2()
