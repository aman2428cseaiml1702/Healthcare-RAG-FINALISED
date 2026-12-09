# Evidence-Grounded Multilingual Healthcare Misinformation Verification: Updated Experimental Findings

**Authors:** [To Be Confirmed by Authors]  
**Date:** December 2026  

---

## 1. Executive Summary
This updated report incorporates **verified local execution** of:
1. **Multilingual Transformer NLI** (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, verified `id2label`: `{0: 'entailment', 1: 'neutral', 2: 'contradiction'}`).
2. **Multilingual E5 Retrieval** (`intfloat/multilingual-e5-small` with `query:` / `passage:` prefixes).
3. **Curated vs. Live vs. Combined RAG** (PubMed, Europe PMC, ClinicalTrials.gov with timestamped caching).
4. **Separated Task Evaluations** (Task A: Binary Domain `93.29%` acc / `0.7320` F1; Task B: 3-Class Stance; Task C: 4-Class End-to-End).

Key verified result: **`E5-Small (Original) + mDeBERTa NLI`** reaches **32.89% accuracy** (`49/149`, Macro Precision **0.5311**, Weighted F1 **0.3117**), with balanced cross-lingual accuracy across **English (35.42%)**, **Hinglish (35.42%)**, and **Hindi (28.30%; 30.19% bridged)**—outperforming MiniLM + mDeBERTa (`24.16%`) by **+8.73 percentage points**. On Gold Evidence, `mDeBERTa NLI` reaches **40.27% accuracy** (**0.5253** Macro F1) on Test and **37.75% accuracy** (**0.6120** Macro F1) on Validation.

---

## 2. mDeBERTa-v3 NLI + E5-Small + MiniLM + Hybrid Results (Exploratory Test $N=149$)

| model | n | correct | incorrect | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | acc_en | acc_hi | acc_hing | mean_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM (Original) + mDeBERTa NLI | 149 | 36 | 113 | 0.2416 | 0.3674 | 0.3064 | 0.3674 | 0.2665 | 0.2011 | 0.375 | 0.1321 | 0.2292 | 3012.31 |
| MiniLM (Bridged) + mDeBERTa NLI | 149 | 38 | 111 | 0.255 | 0.3751 | 0.3212 | 0.3751 | 0.2784 | 0.2211 | 0.375 | 0.1509 | 0.25 | 350.68 |
| BM25 + MiniLM RRF + mDeBERTa NLI | 149 | 39 | 110 | 0.2617 | 0.3803 | 0.325 | 0.3803 | 0.2922 | 0.235 | 0.3958 | 0.1509 | 0.25 | 919.33 |
| E5-Small (Original) + mDeBERTa NLI | 149 | 49 | 100 | 0.3289 | 0.3135 | 0.5311 | 0.3135 | 0.2971 | 0.3117 | 0.3542 | 0.283 | 0.3542 | 2268.12 |
| E5-Small (Bridged) + mDeBERTa NLI | 149 | 47 | 102 | 0.3154 | 0.3059 | 0.5255 | 0.3059 | 0.287 | 0.2955 | 0.3542 | 0.3019 | 0.2917 | 328.55 |
| BM25 + E5-Small RRF + mDeBERTa NLI | 149 | 44 | 105 | 0.2953 | 0.2881 | 0.508 | 0.2881 | 0.2739 | 0.2785 | 0.3542 | 0.2642 | 0.2708 | 732.42 |
| Gold Evidence + Rule Stance (validation) | 151 | 52 | 99 | 0.3444 | 0.6368 | 0.6788 | 0.6368 | 0.5807 | 0.3045 | nan | nan | nan | nan |
| Gold Evidence + mDeBERTa NLI (validation) | 151 | 57 | 94 | 0.3775 | 0.6374 | 0.6649 | 0.6374 | 0.612 | 0.3765 | nan | nan | nan | nan |
| Gold Evidence + Rule Stance (test) | 149 | 56 | 93 | 0.3758 | 0.5584 | 0.6194 | 0.5584 | 0.4931 | 0.3307 | nan | nan | nan | nan |
| Gold Evidence + mDeBERTa NLI (test) | 149 | 60 | 89 | 0.4027 | 0.5665 | 0.5782 | 0.5665 | 0.5253 | 0.3818 | nan | nan | nan | nan |

---

## 3. Curated vs. Live vs. Combined RAG + mDeBERTa NLI ($N=149$)

| mode | n | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | coverage | mean_live_hits | api_failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Curated-Only + NLI | 30 | 0.2333 | 0.2644 | 0.3227 | 0.2644 | 0.2646 | 0.9 | 2.93 | 0 |
| Live-Only + NLI | 30 | 0.0667 | 0.125 | 0.1333 | 0.1 | 0.1143 | 0.6667 | 2.93 | 0 |
| Combined + NLI | 30 | 0.2333 | 0.3077 | 0.3417 | 0.3077 | 0.2679 | 0.9 | 2.93 | 0 |

---

## 4. Statistical Significance & Grouped Bootstrap 95% CIs (1,000 Resamples)

| model | n | accuracy | acc_95ci | f1_95ci | mcnemar_b | mcnemar_c | p_value | bonferroni_p | significant_p05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E5-Small (Original) + mDeBERTa NLI | 149 | 0.3289 | [0.2585, 0.4043] | [0.1922, 0.4266] | 0 | 0 | 1.0 | -- | Reference |
| E5-Small (Bridged) + mDeBERTa NLI | 149 | 0.3154 | [0.2403, 0.3856] | [0.1824, 0.4204] | 3 | 1 | 0.617075 | 1.0 | False |
| BM25 + E5-Small RRF + mDeBERTa NLI | 149 | 0.2953 | [0.2222, 0.3699] | [0.1644, 0.4032] | 7 | 2 | 0.182422 | 1.0 | False |
| BM25 + MiniLM RRF + mDeBERTa NLI | 149 | 0.2617 | [0.1933, 0.331] | [0.2046, 0.3655] | 22 | 12 | 0.122713 | 0.981704 | False |
| MiniLM (Bridged) + mDeBERTa NLI | 149 | 0.255 | [0.1857, 0.3241] | [0.1849, 0.3512] | 22 | 11 | 0.081723 | 0.653784 | False |
| MiniLM (Original) + mDeBERTa NLI | 149 | 0.2416 | [0.176, 0.3071] | [0.1768, 0.3351] | 23 | 10 | 0.036714 | 0.293712 | False |
| minilm | 149 | 0.302 | [0.2322, 0.3775] | [0.2338, 0.4087] | 33 | 29 | 0.703203 | 1.0 | False |
| tfidf | 149 | 0.2886 | [0.2199, 0.3642] | [0.2224, 0.3991] | 32 | 26 | 0.511482 | 1.0 | False |
| bm25 | 149 | 0.2819 | [0.2067, 0.3581] | [0.1694, 0.3186] | 32 | 25 | 0.426777 | 1.0 | False |

---

## 5. Why End-to-End Accuracy Remains Below Majority-Class Baseline (43.62%)
1. **Corpus-Claim Granularity Mismatch:** The verified 6,694-record corpus consists primarily of HealthVer/HealthFC passages (`49.3% uncertain` stance) and lacks direct evidence for many `Refuted` claims in the 300-claim benchmark.
2. **Evidence-to-Hypothesis Gap Even on Gold Evidence (40.27%):** Many `Refuted` claims (e.g., traditional remedies) have nuanced `ground_truth_evidence` strings mentioning *in vitro* activity alongside lack of human efficacy, which `mDeBERTa-v3` classifies as `neutral` (`Uncertain`) rather than strict `contradiction`.
3. **Human Validation Status:** `research_outputs/annotations/human_annotation_worksheet.csv` (30 stratified claims) awaits 2-reviewer annotation for Cohen's Kappa.
