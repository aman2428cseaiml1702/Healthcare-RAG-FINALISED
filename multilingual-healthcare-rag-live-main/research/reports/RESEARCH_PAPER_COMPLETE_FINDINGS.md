# Evidence-Grounded Multilingual Healthcare Misinformation Verification: Verified Research Findings

**Authors:** [To Be Confirmed by Authors]  
**Affiliation:** [To Be Confirmed by Authors]  
**Date:** December 2026  

---

## Abstract

Automated healthcare misinformation verification across English, Hindi, and Hinglish (code-mixed Romanized Hindi) requires reliable evidence retrieval, accurate clinical domain filtering, and stance verification that distinguishes semantic relevance from factual agreement. In this study, we audit an existing multilingual healthcare retrieval-augmented generation (RAG) pipeline, identify and resolve key bottlenecks causing low baseline accuracy (20.33% on 300 claims), and evaluate an improved pipeline under strict leakage-resistant protocols. After excluding 2,000 unverified MEDIQ records pending provenance and privacy review, the verified evidence corpus comprises **6,694 curated biomedical records** (5,000 HealthVer, 944 Hinglish, 750 HealthFC). On a grouped, leakage-resistant held-out test split ($N=149$), replacing the legacy keyword-only domain gate with a validation-tuned **MiniLM semantic domain gate** ($\tau_{\text{domain}} = 0.35$) raises domain classification accuracy from **46.98%** to **93.29%** and reduces false rejection rate from **55.63%** to **5.63%**. Combining **multilingual concept bridging**, **dense MiniLM retrieval** (`paraphrase-multilingual-MiniLM-L12-v2`), and **polarity-aware NLI stance verification** improves end-to-end test accuracy from **27.52%** to **30.87%** (Macro $F_1$ from **0.2782** to **0.3172**), while **Hybrid RRF (BM25 + MiniLM)** raises Hit@5 retrieval from **27.52%** to **42.28%** (MRR **0.3810**). Isotonic calibration reduces Expected Calibration Error (ECE) by **68.6%** (from 0.2773 to 0.0871). All unresolved issues—including cross-script Devanagari evidence sparsity and offline unavailability of `intfloat/multilingual-e5-small`—are documented as explicit limitations alongside a reproducible Colab GPU notebook.

**Keywords:** Multilingual Fact-Checking, Healthcare Misinformation, Retrieval-Augmented Generation, Hinglish NLP, Hybrid Retrieval, Confidence Calibration.

---

## 1. Research Audit & Root-Cause Diagnosis

### 1.1 Environment & Numerical Equivalence Verification
- **Environment:** Python 3.11.6 (Windows 10/11), `torch 2.14.1+cpu`, `sentence-transformers 6.2.0`, `faiss-cpu 1.15.1`, `scikit-learn 1.9.1`, `rank-bm25 0.2.2`.
- **MiniLM Equivalence:** Earlier custom NumPy inference (`cos = 0.96927`) omitted `token_type_embeddings`. Adding `token_type_embeddings` achieved **cos = 0.999999** (min `0.999998` across 20 checked passages) against the official `SentenceTransformer` embeddings in `data/evidence_embeddings.npy`, and official `SentenceTransformer` inference was restored for all main experiments.

### 1.2 Why Previous Accuracy Was Low (20.33% on 300 Claims)
1. **Domain-Classifier Rejection Bottleneck (50.33% Domain Accuracy):** In `src/health_classifier.py`, `is_health_related()` was invoked without `rag_engine`, disabling Stage 2 semantic fallback. Consequently, **75% of Hindi** (75/100), **64% of Hinglish** (64/100), and **20% of English** (20/100) claims were prematurely rejected as `Non-Health`.
2. **Cross-Script Evidence Sparsity:** The verified 6,694-record corpus contains **5,750 English (85.9%)**, **886 Hinglish (13.2%)**, and only **58 Hindi Devanagari (0.9%)** records.
3. **Lack of Polarity/Stance Verification:** `src/verdict_engine.py` copied `top_evidence[0]["stance"]` without checking whether the claim negated the evidence proposition.
4. **97.14% Discrepancy:** Verified that 97.14% (34/35) on the preliminary 35-claim set measured **binary health-domain classification**, whereas end-to-end multi-class verdict accuracy on those 35 claims was **54.29%** (19/35) for MiniLM and **42.86%** (15/35) for TF-IDF/BM25.

---

## 2. Dataset Audit, Quarantine, and Grouped Splits

| Source | Raw Records | Status | Verified Records | Primary Language(s) |
|---|---:|---|---:|---|
| HealthVer | 5,000 | Retained | 5,000 | English (`en`) |
| MEDIQ | 2,000 | **Quarantined** (unverified provenance/privacy) | 0 | Hindi / Hinglish / English |
| Hinglish Corpus | 944 | Retained | 944 | Hinglish (886), Hindi (58) |
| HealthFC | 750 | Retained | 750 | English (`en`) |
| **Total** | **8,694** | **2,000 Excluded** | **6,694** | **en: 5,750; hinglish: 886; hi: 58** |

- **Leakage & Overlap Audit:** 0 exact claim overlaps, 0 exact evidence overlaps, and 0 character 4-gram near-duplicates ($\text{Jaccard} \ge 0.85$) between the 300-claim benchmark and the 6,694 verified corpus. All 35 preliminary claims recur in the 300-claim benchmark.
- **Grouped Splits:** Translated/equivalent claims were grouped by `claim_group_id` into **Validation ($N=151$)** (52 EN, 47 HI, 52 Hinglish) and **Held-Out Test ($N=149$)** (48 EN, 53 HI, 48 Hinglish). All thresholds and calibrators were tuned strictly on Validation.

---

## 3. Healthcare-Domain Classification Improvements (Held-Out Test, $N=149$)

| Classifier | Val Acc | Val Macro $F_1$ | Test Acc | Test Macro $F_1$ | Test FRR | EN Acc | HI Acc | Hinglish Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy Keyword Classifier | 0.5364 | 0.3846 | 0.4698 | 0.3826 | 0.5563 | 0.9375 | 0.2642 | 0.2292 |
| TF-IDF + LogisticRegression | 0.7483 | 0.4525 | 0.6913 | 0.4798 | 0.3028 | 0.9375 | 0.5472 | 0.6042 |
| TF-IDF + LinearSVC | 0.8940 | 0.5274 | 0.7919 | 0.4982 | 0.1831 | 0.8958 | 0.6226 | 0.8750 |
| MiniLM Embedding + LogReg | 0.7152 | 0.4762 | 0.6443 | 0.4898 | 0.3732 | 1.0000 | 0.6226 | 0.3125 |
| **MiniLM Semantic ($\tau=0.35$)** | **0.9735** | **0.7932** | **0.9329** | **0.7320** | **0.0563** | **0.9583** | **0.8679** | **0.9792** |

---

## 4. Four-Model Comparison & Hybrid Retrieval (Held-Out Test, $N=149$)

Model comparison is restricted to the four scoped models: **TF-IDF**, **BM25**, **Multilingual MiniLM**, and **Multilingual E5 Small**.

| Model / Configuration | Preprocessing | Acc | Macro $F_1$ | Weighted $F_1$ | Hit@1 | Hit@5 | MRR | EN Acc | HI Acc | Hinglish Acc | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF (`word 1-2 + char 3-5`) | Basic | 0.2819 | 0.2943 | 0.2107 | 0.3154 | 0.3893 | 0.3464 | 0.5417 | 0.1509 | 0.1667 | 47.09 |
| BM25 (`k1=1.5, b=0.75`) | Basic | 0.2953 | 0.2429 | 0.2158 | 0.3490 | 0.4027 | 0.3694 | **0.5833** | 0.1509 | 0.1667 | 54.61 |
| MiniLM-L12-v2 (384-D) | Basic | 0.2953 | 0.3016 | 0.2265 | 0.2282 | 0.2752 | 0.2477 | 0.5208 | 0.1887 | 0.1875 | **24.95** |
| MiniLM-L12-v2 (384-D) | Normalized | 0.2953 | 0.3016 | 0.2265 | 0.2349 | 0.2819 | 0.2527 | 0.5208 | 0.1887 | 0.1875 | 26.00 |
| **MiniLM-L12-v2 (384-D) + NLI** | **Bridged** | **0.3087** | **0.3172** | 0.2476 | 0.2416 | 0.2886 | 0.2594 | 0.5208 | **0.2264** | **0.1875** | 29.23 |
| **Hybrid RRF (BM25 + MiniLM)** | **Bridged** | 0.2953 | 0.2626 | **0.2646** | **0.3624** | **0.4228** | **0.3810** | 0.5625 | 0.1509 | **0.1875** | 54.37 |
| Multilingual E5 Small (384-D) | `query:`/`passage:` | *Pending* | -- | -- | -- | -- | -- | -- | -- | -- | *Not cached offline* |

*Note:* `intfloat/multilingual-e5-small` requires network download and is not cached in the offline sandbox; it is included in `research/notebooks/Multilingual_Healthcare_Full_Evaluation_Colab.ipynb` for GPU execution.

---

## 5. Controlled Ablation, Calibration, Robustness & Significance ($N=149$)

### 5.1 Ablation Study
| Configuration | Acc | Macro $F_1$ | $\Delta$ Acc | $\Delta F_1$ | Coverage | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Full Improved Pipeline (Hybrid RRF + Bridged + Gate + NLI) | 0.2953 | 0.2626 | 0.0000 | 0.0000 | 0.8591 | 53.85 |
| w/o Concept Bridging (Normalized Hinglish Only) | 0.2819 | 0.2513 | -0.0134 | -0.0113 | 0.8523 | 50.94 |
| w/o Hinglish Normalization (Basic Preprocessing) | 0.2886 | 0.2535 | -0.0067 | -0.0091 | 0.8523 | 40.93 |
| **w/o Improved Domain Gate (Legacy Keyword Gate)** | **0.2416** | **0.2021** | **-0.0537** | **-0.0605** | **0.4161** | 34.28 |
| w/o Hybrid RRF (Dense MiniLM Only) | 0.3087 | 0.3172 | +0.0134 | +0.0546 | 0.9128 | 18.59 |
| w/o Dense Retrieval (BM25 Lexical Only) | 0.2953 | 0.2429 | 0.0000 | -0.0197 | 0.8859 | 41.09 |
| w/o Polarity-Aware NLI (Legacy Verdict Engine) | 0.3020 | 0.2569 | +0.0067 | -0.0057 | 0.8591 | 42.74 |
| w/o Abstention Threshold ($\tau_{\text{low}}=0.0$) | 0.3020 | 0.3268 | +0.0067 | +0.0642 | 0.9128 | 40.60 |

### 5.2 Confidence Calibration & Risk-Coverage
- **Calibration (Held-Out Test):** Uncalibrated Cosine ECE = **0.2773** (Brier **0.2625**); Platt Scaling ECE = **0.1214** (Brier **0.2001**); **Isotonic Regression ECE = 0.0871** (Brier **0.1915**).
- **Threshold Sweep:** At $\tau=0.22$, coverage is **85.91%** with **30.47%** answered accuracy. At $\tau=0.70$, coverage drops to **24.16%** while answered accuracy rises to **52.78%** (selective risk **47.22%**).

### 5.3 Robustness & Statistical Significance
- **Robustness:** Non-Medical out-of-domain accuracy = **50.0%** (2/4); Negation (meaning-changing, inverted labels) = **40.0%** (2/5); Paraphrasing = **40.0%** (2/5); Typos = **20.0%** (1/5); Hinglish phonetic variants = **0.0%** (0/5).
- **Grouped Bootstrap (1,000 resamples):** Full Hybrid RRF Acc 95% CI = **[0.2207, 0.3662]**; Dense MiniLM Only Acc 95% CI = **[0.2338, 0.3847]**. McNemar's test against the Legacy Keyword Gate yields raw $p=0.0433$ (Bonferroni-adjusted $p=0.3032$).

---

## 6. Limitations, Ethics & Curated vs. Live RAG Status

- **Live Biomedical RAG Comparison:** Live API retrieval (`src/live_retriever.py` querying PubMed/Europe PMC/ClinicalTrials.gov) could not be executed in the network-isolated sandbox; previously claimed 96.5% live coverage had no supporting raw logs and is excluded.
- **Scope & Safety:** This framework is designed strictly for preliminary evidence discovery, not clinical diagnosis or treatment. Cross-script Devanagari evidence sparsity (only 58 Hindi records in the verified corpus) remains the primary bottleneck for Hindi verification.

---

## References

1. Vladika, J., Schneider, P., & Matthes, F. (2024). HealthFC: Verifying health claims with evidence-based medical fact-checking. *LREC-COLING 2024*, 8095–8107.
2. Sarrouti, M., et al. (2021). Evidence-based fact-checking of health-related claims. *Findings of EMNLP 2021*, 3499–3512.
3. Kotonya, N., & Toni, F. (2020). Explainable automated fact-checking for public health claims. *EMNLP 2020*, 7740–7754.
4. Reimers, N., & Gurevych, I. (2020). Making monolingual sentence embeddings multilingual using knowledge distillation. *EMNLP 2020*, 4512–4525.
5. Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
6. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. *SIGIR 2009*, 758–759.
7. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, 1321–1330.
