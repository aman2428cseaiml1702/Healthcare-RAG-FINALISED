"""
Consolidate Phase 2 Excel Workbook and JSON
==========================================
"""

import os
import json
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2_DIR = HERE / "phase2"

TABLE_NAMES = [
    ("literature_comparison", "Literature Comparison"),
    ("dataset_composition", "Dataset Composition"),
    ("dataset_statistics", "Dataset Statistics"),
    ("leakage_analysis", "Leakage Analysis"),
    ("example_multilingual_claims", "Example Claims"),
    ("retriever_specifications", "Retriever Specs"),
    ("verified_model_comparison", "Model Comparison"),
    ("language_wise_results", "Language Results"),
    ("retrieval_metrics", "Retrieval Metrics"),
    ("computational_efficiency", "Computational Efficiency"),
    ("ablation_results", "Ablation Study"),
    ("robustness_results", "Robustness Suite"),
    ("local_vs_live", "Local vs Live"),
    ("statistical_significance", "Statistical Significance"),
    ("coverage_diagnostics", "Coverage Diagnostics"),
    ("qualitative_error_examples", "Error Taxonomy Cases")
]


def consolidate():
    excel_path = PHASE2_DIR / "all_experimental_results.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for slug, sheet_title in TABLE_NAMES:
            csv_file = PHASE2_DIR / f"{slug}.csv"
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                # Excel sheet name limit is 31 chars
                s_name = sheet_title[:31]
                df.to_excel(writer, sheet_name=s_name, index=False)
                print(f"  [EXCEL] Added sheet: {s_name}")

    print(f"  [SAVED] {excel_path}")

    # Unified JSON
    unified = {}
    for slug, _ in TABLE_NAMES:
        csv_file = PHASE2_DIR / f"{slug}.csv"
        if csv_file.exists():
            df = pd.read_csv(csv_file)
            unified[slug] = df.to_dict(orient="records")

    json_path = PHASE2_DIR / "all_experimental_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(unified, f, indent=2)

    print(f"  [SAVED] {json_path}")


if __name__ == "__main__":
    consolidate()
