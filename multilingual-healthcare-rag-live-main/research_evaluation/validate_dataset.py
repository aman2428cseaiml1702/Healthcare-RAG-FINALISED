"""
Dataset Validation Module
=========================
Validates the structural integrity, column compliance, language balances,
label vocabularies, and missing values across both the 35-case benchmark
and the 300-claim expanded independent evaluation dataset.
"""

import os
import sys
import json
import yaml
from pathlib import Path
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
CONFIG_PATH = CURRENT_DIR / "config.yaml"
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

REQUIRED_COLUMNS = [
    "claim_id", "claim", "language", "actual_verdict", "medical_topic",
    "ground_truth_source", "ground_truth_evidence", "source_url", "annotation_status"
]

VALID_LANGUAGES = {"English", "Hindi", "Hinglish"}
VALID_VERDICTS = {"Supported", "Refuted", "Uncertain", "No Relevant Evidence", "Non-Health", "No relevant evidence"}


def validate_evaluation_dataset(dataset_path: Path):
    """Audits a single evaluation dataset CSV against academic rigor standards."""
    print(f"\nAuditing dataset: {dataset_path.name}...")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset at {dataset_path}")

    df = pd.read_csv(dataset_path)
    total_records = len(df)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    null_summary = df.isnull().sum().to_dict()
    empty_claims = df["claim"].dropna().apply(lambda s: len(str(s).strip()) < 5).sum()

    # Language validation
    lang_counts = df["language"].value_counts().to_dict()
    invalid_langs = [l for l in lang_counts if l not in VALID_LANGUAGES]

    # Verdict validation
    verdict_counts = df["actual_verdict"].value_counts().to_dict()
    invalid_verdicts = [v for v in verdict_counts if v not in VALID_VERDICTS]

    is_valid = (
        len(missing_cols) == 0
        and df["claim"].isnull().sum() == 0
        and df["actual_verdict"].isnull().sum() == 0
        and empty_claims == 0
        and len(invalid_langs) == 0
        and len(invalid_verdicts) == 0
    )

    report = {
        "dataset_filename": dataset_path.name,
        "total_records": int(total_records),
        "columns_present": list(df.columns),
        "missing_required_columns": missing_cols,
        "null_counts": null_summary,
        "empty_or_short_claims": int(empty_claims),
        "language_distribution": lang_counts,
        "invalid_languages": invalid_langs,
        "verdict_distribution": verdict_counts,
        "invalid_verdicts": invalid_verdicts,
        "validation_passed": bool(is_valid)
    }

    status_symbol = "✅ PASSED" if is_valid else "❌ FAILED"
    print(f"  {status_symbol} (Records: {total_records}, Languages: {list(lang_counts.keys())})")
    return report


def run_all_dataset_validations():
    """Runs validation on both 35-case and 300-case evaluation datasets."""
    print("=" * 75)
    print("  STAGE 2A: EVALUATION DATASET INTEGRITY & VALIDATION")
    print("=" * 75)

    datasets_dir = CURRENT_DIR / "test_datasets"
    ds_35 = datasets_dir / "test_cases_35.csv"
    ds_300 = datasets_dir / "test_claims_300_independent.csv"

    r35 = validate_evaluation_dataset(ds_35)
    r300 = validate_evaluation_dataset(ds_300)

    combined_report = {
        "status": "success",
        "datasets": {
            "test_cases_35": r35,
            "test_claims_300": r300
        }
    }

    out_json = CURRENT_DIR / "results" / "dataset_validation_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(combined_report, f, indent=2)
    print(f"\n  [SAVED] Comprehensive validation report -> {out_json}")
    return combined_report


if __name__ == "__main__":
    run_all_dataset_validations()
