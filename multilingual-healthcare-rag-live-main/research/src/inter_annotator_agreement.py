"""
Inter-Annotator Agreement (IAA) Calculator
==========================================
Computes Cohen's Kappa, percentage agreement, class-wise agreement, and
disagreement distribution once human reviewers complete human_annotation_worksheet.csv.
"""

import json
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent.parent
WORKSHEET = ROOT / "research_outputs" / "annotations" / "human_annotation_worksheet.csv"


def compute_iaa(csv_path: Path = WORKSHEET):
    if not csv_path.exists():
        print(f"Worksheet not found: {csv_path}")
        return
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    done = df[(df["reviewer_1_verdict"].str.strip() != "") & (df["reviewer_2_verdict"].str.strip() != "")]
    if len(done) < 2:
        print(f"Pending human annotation: {len(done)}/{len(df)} rows completed by two reviewers.")
        return

    r1 = done["reviewer_1_verdict"].str.strip().tolist()
    r2 = done["reviewer_2_verdict"].str.strip().tolist()
    kappa = float(cohen_kappa_score(r1, r2))
    pct_agree = float(sum(a == b for a, b in zip(r1, r2)) / len(done))
    labels = sorted(set(r1) | set(r2))
    cm = confusion_matrix(r1, r2, labels=labels).tolist()
    out = {
        "n_annotated": len(done),
        "cohens_kappa": round(kappa, 4),
        "percentage_agreement": round(pct_agree, 4),
        "labels": labels,
        "confusion_matrix": cm,
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    compute_iaa()
