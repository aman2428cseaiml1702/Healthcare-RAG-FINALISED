"""
Asset Packaging Module
======================
Zips all publication research tables, figures, diagrams, datasets,
results workbooks, Google Colab notebooks, and the complete academic
research paper into 'research_paper_assets.zip'.
"""

import os
import zipfile
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
ZIP_PATH = CURRENT_DIR / "research_paper_assets.zip"


def create_asset_package():
    print("=" * 75)
    print("  STAGE 15: COMPREHENSIVE ASSET PACKAGING -> research_paper_assets.zip")
    print(f"  Target Archive: {ZIP_PATH}")
    print("=" * 75)

    included_count = 0
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        # 1. Paper and Notebook documents
        for doc in [
            "RESEARCH_PAPER_COMPLETE_FINDINGS.md",
            "RESEARCH_PAPER_COMPLETE_FINDINGS.pdf",
            "Multilingual_Healthcare_Misinformation_RAG_Evaluation.ipynb",
            "config.yaml",
            "requirements.txt"
        ]:
            p = CURRENT_DIR / doc
            if p.exists():
                zf.write(p, arcname=doc)
                included_count += 1
                print(f"  [ARCHIVE] {doc}")

        # 2. Results Directory (Excel, JSONs)
        for res_file in sorted((CURRENT_DIR / "results").glob("*.*")):
            zf.write(res_file, arcname=f"results/{res_file.name}")
            included_count += 1
            print(f"  [ARCHIVE] results/{res_file.name}")

        # 3. Tables Directory (CSV, MD, LaTeX)
        for tbl_file in sorted((CURRENT_DIR / "tables").glob("*.*")):
            zf.write(tbl_file, arcname=f"tables/{tbl_file.name}")
            included_count += 1

        print(f"  [ARCHIVE] tables/* ({len(list((CURRENT_DIR / 'tables').glob('*.*')))} files)")

        # 4. Figures Directory (PNG, PDF, SVG, DOT)
        for fig_file in sorted((CURRENT_DIR / "figures").glob("*.*")):
            zf.write(fig_file, arcname=f"figures/{fig_file.name}")
            included_count += 1

        print(f"  [ARCHIVE] figures/* ({len(list((CURRENT_DIR / 'figures').glob('*.*')))} files)")

        # 5. Test Datasets
        for d_file in sorted((CURRENT_DIR / "test_datasets").glob("*.csv")):
            zf.write(d_file, arcname=f"test_datasets/{d_file.name}")
            included_count += 1
            print(f"  [ARCHIVE] test_datasets/{d_file.name}")

        # 6. Evaluation Code Scripts
        for s_file in sorted(CURRENT_DIR.glob("*.py")):
            zf.write(s_file, arcname=f"scripts/{s_file.name}")
            included_count += 1

        print(f"  [ARCHIVE] scripts/* ({len(list(CURRENT_DIR.glob('*.py')))} Python scripts)")

    size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print("=" * 75)
    print(f"  [SUCCESS] Successfully packaged {included_count} research assets into:")
    print(f"            {ZIP_PATH} ({size_mb:.2f} MiB)")
    print("=" * 75)


if __name__ == "__main__":
    create_asset_package()
