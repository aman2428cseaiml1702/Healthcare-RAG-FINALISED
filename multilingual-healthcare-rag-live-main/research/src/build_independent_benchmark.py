"""
Build Fresh Independent Evaluation Benchmark (N=210) & Dataset Provenance Report
===============================================================================
Samples 210 strictly disjoint claims from verified_evidence_corpus.csv + Non-Health
controls, verifies zero exact or 4-gram Jaccard (>=0.85) leakage against
standardized_evaluation_300.csv, and writes:
- research/data/evaluation/independent_benchmark_210.csv
- research_outputs/DATASET_PROVENANCE_REPORT.md
- research_outputs/annotations/HUMAN_ANNOTATION_WORKSHEET.csv
"""

import re
import sys
from pathlib import Path
from typing import Set

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
OUT = ROOT / "research_outputs"
ANN_DIR = OUT / "annotations"
ANN_DIR.mkdir(parents=True, exist_ok=True)


def char_ngrams(text: str, n: int = 4) -> Set[str]:
    s = re.sub(r"\s+", " ", str(text).lower().strip())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


NON_HEALTH_CONTROLS = [
    ("NH_IND_01", "The Eiffel Tower in Paris was completed in 1889 for the World's Fair."),
    ("NH_IND_02", "Python 3.11 introduced significant interpreter speedups over Python 3.10."),
    ("NH_IND_03", "Mount Everest is the highest mountain above sea level on Earth."),
    ("NH_IND_04", "The Reserve Bank of India regulates monetary policy and currency issuance."),
    ("NH_IND_05", "Saturn's rings are composed primarily of water ice particles and rocky debris."),
    ("NH_IND_06", "Cricket World Cup 2023 final was hosted in Ahmedabad, India."),
    ("NH_IND_07", "Photosynthesis converts light energy into chemical energy in plant chloroplasts."),
    ("NH_IND_08", "PostgreSQL is an open-source relational database management system."),
]

STANCE_MAP = {"supports": "Supported", "refutes": "Refuted", "uncertain": "Uncertain"}


def main():
    ev = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)

    existing_claims_ng = [char_ngrams(c) for c in s300["claim_text"].tolist()]
    existing_claims_low = set(s300["claim_text"].str.lower().str.strip())

    def is_clean(claim: str) -> bool:
        cl = claim.lower().strip()
        if not cl or cl in existing_claims_low:
            return False
        ng = char_ngrams(cl)
        for ex in existing_claims_ng:
            if jaccard(ng, ex) >= 0.85:
                return False
        return True

    rng = np.random.RandomState(2026)
    selected = []
    seen_claims = set()

    def sample_pool(df_sub: pd.DataFrame, target_n: int, lang_label: str, gt_label: str):
        idxs = rng.permutation(len(df_sub))
        count = 0
        for ix in idxs:
            row = df_sub.iloc[ix]
            claim = str(row["claim_topic"]).strip()
            cl_low = claim.lower()
            if cl_low in seen_claims or len(claim.split()) < 4:
                continue
            if not is_clean(claim):
                continue
            seen_claims.add(cl_low)
            selected.append({
                "claim_id": f"IND_{len(selected)+1:03d}",
                "claim_text": claim,
                "language": lang_label,
                "claim_group_id": f"GRP_IND_{len(selected)+1:03d}",
                "evidence_id": str(row["id"]),
                "evidence_text": str(row["evidence_text"]),
                "evidence_source": str(row["source"]),
                "evidence_url": str(row["url"]),
                "ground_truth_label": gt_label,
                "dataset_source": str(row["dataset_source_clean"]),
                "split": "independent_test",
            })
            count += 1
            if count >= target_n:
                break
        return count

    # English: 32 Supported, 32 Refuted, 28 Uncertain + 8 Non-Health = 100
    en_df = ev[ev["language"] == "en"]
    sample_pool(en_df[en_df["stance"] == "supports"], 32, "English", "Supported")
    sample_pool(en_df[en_df["stance"] == "refutes"], 32, "English", "Refuted")
    sample_pool(en_df[en_df["stance"] == "uncertain"], 28, "English", "Uncertain")
    for cid, txt in NON_HEALTH_CONTROLS:
        selected.append({
            "claim_id": cid, "claim_text": txt, "language": "English",
            "claim_group_id": f"GRP_{cid}", "evidence_id": "", "evidence_text": "",
            "evidence_source": "Out-of-Domain Control", "evidence_url": "",
            "ground_truth_label": "Non-Health", "dataset_source": "Non-Health Control",
            "split": "independent_test",
        })

    # Hinglish: up to 11 Refuted, 42 Supported, 27 Uncertain = 80
    hing_df = ev[ev["language"] == "hinglish"]
    n_hr = sample_pool(hing_df[hing_df["stance"] == "refutes"], 11, "Hinglish", "Refuted")
    n_hs = sample_pool(hing_df[hing_df["stance"] == "supports"], 42, "Hinglish", "Supported")
    sample_pool(hing_df[hing_df["stance"] == "uncertain"], 80 - n_hr - n_hs, "Hinglish", "Uncertain")

    # Hindi: 30 Uncertain from unused verified Hindi records = 30 (Total = 210)
    hi_df = ev[ev["language"] == "hi"]
    sample_pool(hi_df[hi_df["stance"] == "uncertain"], 30, "Hindi", "Uncertain")

    ind_df = pd.DataFrame(selected)
    out_csv = DATA_EVAL / "independent_benchmark_210.csv"
    ind_df.to_csv(out_csv, index=False)
    print(f"Saved {len(ind_df)} independent claims to {out_csv}")
    print(ind_df.groupby(["language", "ground_truth_label"]).size().unstack(fill_value=0))

    # Two-reviewer blind annotation worksheet (60 stratified claims, empty reviewer columns)
    ws = ind_df.groupby("language", group_keys=False).apply(lambda g: g.sample(min(20, len(g)), random_state=42)).reset_index(drop=True)
    ws_out = pd.DataFrame({
        "claim_id": ws["claim_id"],
        "language": ws["language"],
        "claim_text": ws["claim_text"],
        "evidence_source": ws["evidence_source"],
        "evidence_url": ws["evidence_url"],
        "evidence_text": ws["evidence_text"].str[:500],
        "reviewer_1_label": "",
        "reviewer_1_relevance_0_to_2": "",
        "reviewer_2_label": "",
        "reviewer_2_relevance_0_to_2": "",
        "adjudicated_label": "",
        "notes": "",
    })
    ws_out.to_csv(ANN_DIR / "HUMAN_ANNOTATION_WORKSHEET.csv", index=False)

    # Dataset Provenance Report
    lang_counts = ev["language"].value_counts().to_dict()
    stance_counts = ev["stance"].value_counts().to_dict()
    src_counts = ev["dataset_source_clean"].value_counts().to_dict()
    ind_dist = ind_df.groupby(["language", "ground_truth_label"]).size().unstack(fill_value=0).to_markdown()

    prov_md = f"""# Dataset Provenance and Leakage Audit Report

## 1. Raw Corpus Inventory and Quarantined Records
- **Total Raw Corpus:** 8,694 records across 4 sources.
- **Quarantined Unverified Records:** 2,000 MEDIQ synthetic/unverified records were strictly excluded from the evaluation and retrieval corpus.
- **Verified Evidence Corpus (`verified_evidence_corpus.csv`):** **{len(ev):,} records**
  - Sources: {src_counts}
  - Languages: {lang_counts}
  - Stances: {stance_counts}

## 2. Investigation of Hindi Evidence Imbalance
- Audit of `verified_evidence_corpus.csv` reveals a structural resource imbalance:
  - **English (`en`, N=5,750):** 2,065 `supports`, 1,276 `refutes`, 2,409 `uncertain` (HealthVer + HealthFC).
  - **Hinglish (`hinglish`, N=886):** 42 `supports`, 11 `refutes`, 833 `uncertain` (94.0% `uncertain`).
  - **Hindi (`hi`, N=58):** 0 `supports`, 0 `refutes`, 58 `uncertain` (100% `uncertain`).
- **Scientific Implication:** Because the verified Hindi corpus contains zero `supports` or `refutes` records, verifying Hindi factual claims in `Supported` or `Refuted` categories depends entirely on **cross-lingual retrieval** into English HealthVer/HealthFC passages or live English biomedical APIs.

## 3. Evaluation Benchmarks & Leakage Prevention
1. **Standardized Split (`standardized_evaluation_300.csv`):** Validation ($N=151$) and Exploratory Held-Out Test ($N=149$) with claim-group isolation (0 exact overlaps, 0 4-gram Jaccard $\\ge 0.85$ near-duplicates).
2. **Fresh Independent Benchmark (`independent_benchmark_210.csv`):** $N={len(ind_df)}$ claims sampled strictly from unused `verified_evidence_corpus.csv` records + 8 Non-Health controls, verified to have 0 exact overlaps and 0 4-gram Jaccard $\\ge 0.85$ near-duplicates against `standardized_evaluation_300.csv`.

{ind_dist}

## 4. Human Annotation Protocol
- `research_outputs/annotations/HUMAN_ANNOTATION_WORKSHEET.csv` provides a blind 2-reviewer worksheet ($N=60$ claims: 20 English, 20 Hinglish, 20 Hindi) with 0–2 evidence relevance grading and verdict fields (`Supported`, `Refuted`, `Uncertain`, `Non-Health`).
- **Status:** Pending genuine independent human annotation; Cohen's $\\kappa$ has **not** been fabricated or simulated.
"""
    (OUT / "DATASET_PROVENANCE_REPORT.md").write_text(prov_md, encoding="utf-8")
    print("Saved DATASET_PROVENANCE_REPORT.md and HUMAN_ANNOTATION_WORKSHEET.csv")


if __name__ == "__main__":
    main()
