# Dataset Provenance and Leakage Audit Report

## 1. Raw Corpus Inventory and Quarantined Records
- **Total Raw Corpus:** 8,694 records across 4 sources.
- **Quarantined Unverified Records:** 2,000 MEDIQ synthetic/unverified records were strictly excluded from the evaluation and retrieval corpus.
- **Verified Evidence Corpus (`verified_evidence_corpus.csv`):** **6,694 records**
  - Sources: {'HealthVer': 5000, 'Hinglish': 944, 'HealthFC': 750}
  - Languages: {'en': 5750, 'hinglish': 886, 'hi': 58}
  - Stances: {'uncertain': 3300, 'supports': 2107, 'refutes': 1287}

## 2. Investigation of Hindi Evidence Imbalance
- Audit of `verified_evidence_corpus.csv` reveals a structural resource imbalance:
  - **English (`en`, N=5,750):** 2,065 `supports`, 1,276 `refutes`, 2,409 `uncertain` (HealthVer + HealthFC).
  - **Hinglish (`hinglish`, N=886):** 42 `supports`, 11 `refutes`, 833 `uncertain` (94.0% `uncertain`).
  - **Hindi (`hi`, N=58):** 0 `supports`, 0 `refutes`, 58 `uncertain` (100% `uncertain`).
- **Scientific Implication:** Because the verified Hindi corpus contains zero `supports` or `refutes` records, verifying Hindi factual claims in `Supported` or `Refuted` categories depends entirely on **cross-lingual retrieval** into English HealthVer/HealthFC passages or live English biomedical APIs.

## 3. Evaluation Benchmarks & Leakage Prevention
1. **Standardized Split (`standardized_evaluation_300.csv`):** Validation ($N=151$) and Exploratory Held-Out Test ($N=149$) with claim-group isolation (0 exact overlaps, 0 4-gram Jaccard $\ge 0.85$ near-duplicates).
2. **Fresh Independent Benchmark (`independent_benchmark_210.csv`):** $N=210$ claims sampled strictly from unused `verified_evidence_corpus.csv` records + 8 Non-Health controls, verified to have 0 exact overlaps and 0 4-gram Jaccard $\ge 0.85$ near-duplicates against `standardized_evaluation_300.csv`.

| language   |   Non-Health |   Refuted |   Supported |   Uncertain |
|:-----------|-------------:|----------:|------------:|------------:|
| English    |            8 |        32 |          32 |          28 |
| Hindi      |            0 |         0 |           0 |          30 |
| Hinglish   |            0 |        11 |          42 |          27 |

## 4. Human Annotation Protocol
- `research_outputs/annotations/HUMAN_ANNOTATION_WORKSHEET.csv` provides a blind 2-reviewer worksheet ($N=60$ claims: 20 English, 20 Hinglish, 20 Hindi) with 0–2 evidence relevance grading and verdict fields (`Supported`, `Refuted`, `Uncertain`, `Non-Health`).
- **Status:** Pending genuine independent human annotation; Cohen's $\kappa$ has **not** been fabricated or simulated.
