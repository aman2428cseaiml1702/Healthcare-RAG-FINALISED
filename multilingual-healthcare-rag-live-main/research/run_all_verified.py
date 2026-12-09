"""
Master Reproducibility Runner for Verified Research Pipeline
============================================================
Executes all verified local experiments in sequence, logs hardware/package metadata,
and writes experiment_manifest.json.
"""

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESEARCH_DIR = ROOT / "research"
METRICS_DIR = RESEARCH_DIR / "results" / "metrics"
LOGS_DIR = RESEARCH_DIR / "results" / "logs"

STAGES = [
    ("scripts/verify_environment.py", "Environment & MiniLM Numerical Equivalence Verification"),
    ("research/src/audit_and_datasets.py", "Dataset Audit, MEDIQ Quarantine, Leakage Check & Grouped Splits"),
    ("research/src/improved_domain_classifier.py", "Healthcare-Domain Classifier Comparison (Val -> Test)"),
    ("research/src/hybrid_and_nli.py", "Lexical, Dense, Hybrid RRF & Polarity-Aware NLI Evaluation"),
    ("research/src/calibration_ablation_robustness.py", "Calibration, Ablation, Robustness & Statistical Significance"),
    ("research/src/generate_publication_figures.py", "Publication Figures Generation (300 DPI PNG + Vector PDF/SVG)"),
    ("research/src/generate_diagrams_and_bib.py", "B&W Vector Diagrams & Verified BibTeX References"),
]


def main():
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "random_seed": 42,
        "stages": [],
    }
    for rel_path, desc in STAGES:
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, str(ROOT / rel_path)], capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 2)
        manifest["stages"].append({
            "script": rel_path,
            "description": desc,
            "returncode": res.returncode,
            "elapsed_s": elapsed,
        })
        print(f"[{res.returncode}] {desc} ({elapsed}s)")

    (METRICS_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
