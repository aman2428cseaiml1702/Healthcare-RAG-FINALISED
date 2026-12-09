"""
Phase 2 Asset Packaging Module
==============================
Packages all final deliverables into research_evaluation/phase2/research_paper_assets.zip.
"""

import os
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2_DIR = HERE / "phase2"
ZIP_PATH = PHASE2_DIR / "research_paper_assets.zip"


def create_package():
    print("=" * 75)
    print("  PACKAGING FINAL PHASE 2 RESEARCH EVIDENCE ASSETS")
    print(f"  Target: {ZIP_PATH}")
    print("=" * 75)

    count = 0
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. Root phase2 files
        for p in sorted(PHASE2_DIR.glob("*.*")):
            if p.suffix.lower() in [".zip", ".tmp", ".log"]:
                continue
            zf.write(p, arcname=p.name)
            count += 1
            print(f"  [ARCHIVE] {p.name}")

        # 2. Figures directory
        fig_dir = PHASE2_DIR / "figures"
        if fig_dir.exists():
            for fig in sorted(fig_dir.glob("*.*")):
                zf.write(fig, arcname=f"figures/{fig.name}")
                count += 1
            print(f"  [ARCHIVE] figures/* ({len(list(fig_dir.glob('*.*')))} files)")

        # 3. Python scripts
        scripts_to_include = [
            "phase2_runner.py",
            "phase2_experiments.py",
            "phase2_generate_figures.py",
            "phase2_consolidate_results.py",
            "phase2_compile_pdf.py",
            "lexical_baselines.py",
            "evaluate_all_retrievers.py",
            "advanced_leakage_analysis.py"
        ]
        for s in scripts_to_include:
            sp = HERE / s
            if sp.exists():
                zf.write(sp, arcname=f"scripts/{s}")
                count += 1
                print(f"  [ARCHIVE] scripts/{s}")

        # 4. Include execution log
        log_path = PHASE2_DIR / "execution.log"
        if log_path.exists():
            zf.write(log_path, arcname="execution.log")
            count += 1

    size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print("=" * 75)
    print(f"  [SUCCESS] Packaged {count} files into {ZIP_PATH} ({size_mb:.2f} MiB)")
    print("=" * 75)


if __name__ == "__main__":
    create_package()
