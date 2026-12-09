# Dataset Audit & Pre-Colab Safety Report

## 1. Gold-Evidence NLI vs. End-to-End RAG Distinction
- **Important:** `train.csv`, `validation.csv`, and `test.csv` evaluate **Gold-Evidence Stance Classification (NLI)**, where each claim is paired directly with its reference evidence passage.
- Gold-evidence NLI accuracy measures stance reasoning upper bound and **must not** be conflated with End-to-End RAG accuracy (which also depends on corpus retrieval `Hit@5`).

## 2. Semantic & Exact Cross-Split Leakage Audit
- Checked all 16,631 raw training candidates against `validation.csv`, `test.csv`, and `HealthVer-Test`.
- Flagged and removed **4,857** `claim_group_id` groups with exact match or E5 cosine similarity $\ge 0.92$, preserving **10,749** clean training pairs.
- Removed **3** duplicate `(claim, evidence)` pairs from `validation.csv` (**593** unique rows).
- Renamed `independent_test` to `corpus_derived_test` (`N=202`) because it is sampled from previously inspected corpus records rather than newly collected external claims.

## 3. Language & Class Imbalance Disclosure
- **`corpus_derived_test` Hindi Imbalance:** All 30 Hindi claims in `corpus_derived_test` are `Uncertain` (0 `Supported`, 0 `Refuted`) because the original verified Hindi corpus contained only 58 `uncertain` records.
- **Original Hinglish Training Imbalance:** Original non-MT Hinglish records from `hinglish dataset` are heavily skewed toward `Uncertain` (`~94%`); balanced `Supported` and `Refuted` Hindi/Hinglish training coverage comes primarily from the `4,108` machine-translated records (`translation_status="machine_translated_needs_review"`).

## 4. Split Distributions
| split               | language   | stance    |   count |
|:--------------------|:-----------|:----------|--------:|
| corpus_derived_test | English    | Refuted   |      32 |
| corpus_derived_test | English    | Supported |      32 |
| corpus_derived_test | English    | Uncertain |      28 |
| corpus_derived_test | Hindi      | Uncertain |      30 |
| corpus_derived_test | Hinglish   | Refuted   |      11 |
| corpus_derived_test | Hinglish   | Supported |      42 |
| corpus_derived_test | Hinglish   | Uncertain |      27 |
| exploratory_test    | English    | Refuted   |      12 |
| exploratory_test    | English    | Supported |      13 |
| exploratory_test    | English    | Uncertain |      16 |
| exploratory_test    | Hindi      | Refuted   |      24 |
| exploratory_test    | Hindi      | Supported |      18 |
| exploratory_test    | Hindi      | Uncertain |      11 |
| exploratory_test    | Hinglish   | Refuted   |      29 |
| exploratory_test    | Hinglish   | Supported |      10 |
| exploratory_test    | Hinglish   | Uncertain |       9 |
| train               | English    | Refuted   |    1829 |
| train               | English    | Supported |    2702 |
| train               | English    | Uncertain |    2461 |
| train               | Hindi      | Refuted   |     268 |
| train               | Hindi      | Supported |     490 |
| train               | Hindi      | Uncertain |     807 |
| train               | Hinglish   | Refuted   |     268 |
| train               | Hinglish   | Supported |     490 |
| train               | Hinglish   | Uncertain |    1434 |
| validation          | English    | Refuted   |     164 |
| validation          | English    | Supported |     172 |
| validation          | English    | Uncertain |     158 |
| validation          | Hindi      | Refuted   |      26 |
| validation          | Hindi      | Supported |      10 |
| validation          | Hindi      | Uncertain |      11 |
| validation          | Hinglish   | Refuted   |      26 |
| validation          | Hinglish   | Supported |      14 |
| validation          | Hinglish   | Uncertain |      12 |
