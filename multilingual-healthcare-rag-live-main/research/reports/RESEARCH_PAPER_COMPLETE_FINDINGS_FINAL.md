# Evidence-Grounded Multilingual Healthcare Misinformation Verification: Final Verified Research Findings

**Authors:** [To Be Confirmed by Authors]  
**Affiliation:** [To Be Confirmed by Authors]  
**Date:** December 2026  

---

## Abstract

Automated healthcare misinformation verification across English, Hindi, and Hinglish (code-mixed Romanized Hindi) requires accurate clinical domain filtering, cross-lingual evidence retrieval, and stance verification that distinguishes semantic relevance from factual agreement. We audit and improve an existing multilingual healthcare retrieval-augmented generation (RAG) pipeline under strict leakage-resistant protocols. After excluding 2,000 unverified MEDIQ records, the verified corpus comprises **6,694 curated biomedical records** (5,000 HealthVer, 944 Hinglish, 750 HealthFC). On a grouped, leakage-resistant held-out test split ($N=149$), replacing the legacy keyword-only domain gate with a validation-tuned **MiniLM semantic domain gate** ($\tau_{\text{domain}}=0.35$) raises domain classification accuracy from **46.98%** to **93.29%** and reduces false rejection rate from **55.63%** to **5.63%**. Combining **multilingual concept bridging**, **dense MiniLM retrieval**, and **evidence-text stance & polarity verification** improves MiniLM Macro $F_1$ from **0.2782** to **0.3308** (overall accuracy **30.20%**; Hindi **24.53%**, up from 4.0%). Gold-evidence evaluation achieves **37.58%** accuracy (**0.4931** Macro $F_1$ on test; **0.5807** Macro $F_1$ on validation), isolating retrieval mismatch from stance classification errors. Fixing Hybrid RRF selection via validation-tuned dense reranking ($\alpha=0.80$) raises Hybrid Macro $F_1$ from **0.2626** to **0.3227**. Isotonic calibration reduces Expected Calibration Error (ECE) by **68.6%** (`0.2773 -> 0.0871`). Pending components (`intfloat/multilingual-e5-small`, live PubMed API evaluation, and human inter-annotator agreement) are documented with reproducible execution scripts.

---

## 1. Root-Cause Diagnosis & Experimental Validity

### 1.1 Why Initial Verdict Accuracy Was Low (20.33% on 300 Claims)
1. **Domain-Gate Rejection:** `src/health_classifier.py` ran without `rag_engine`, rejecting **75% of Hindi**, **64% of Hinglish**, and **20% of English** claims as `Non-Health`.
2. **Corpus Stance & Language Imbalance:** The verified 6,694-record corpus is **85.9% English** (`5,750`), **13.2% Hinglish** (`886`), and **0.9% Hindi** (`58`), with **49.3% `uncertain`** labels (`3,300/6,694`). Blindly copying corpus stance labels caused over-prediction of `Uncertain`.
3. **Hybrid RRF Selection Bug:** BM25 occasionally ranked low-cosine passages (`cos = 0.092`) at Rank 1, causing the `top_score < 0.22` gate to trigger false abstentions. Fixing this via validation-tuned dense reranking ($\alpha = 0.80 \cdot \text{cos} + 0.20 \cdot \text{norm\_rrf}$) raised Hybrid Macro $F_1$ from `0.2626` to `0.3227`.
4. **Majority-Class Baseline & Leakage Check:** Majority-class (`Refuted`) baseline is **43.71%** on Validation ($N=151$) and **43.62%** on Held-Out Test ($N=149$). Zero exact or near-duplicate ($\text{Jaccard} \ge 0.85$) overlaps exist between the 300-claim benchmark and the 6,694 verified corpus.

---

## 2. Gold-Evidence vs. Retrieved-Evidence & Four-Model Comparison (Held-Out Test, $N=149$)

| Scope / Model | Correct / $N$ | Acc | Macro P | Macro R | Macro $F_1$ | Hit@1 | Hit@5 | MRR | EN Acc | HI Acc | Hinglish Acc | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gold Evidence (Validation)** | 52 / 151 | 0.3444 | 0.6788 | 0.6368 | **0.5807** | -- | -- | -- | -- | -- | -- | -- |
| **Gold Evidence (Test)** | 56 / 149 | **0.3758** | 0.6194 | 0.5584 | **0.4931** | -- | -- | -- | -- | -- | -- | -- |
| TF-IDF (`word 1-2 + char 3-5`) | 43 / 149 | 0.2886 | 0.3849 | 0.4109 | 0.3200 | 0.3356 | 0.4027 | 0.3617 | **0.5417** | 0.1698 | 0.1667 | 37.62 |
| BM25 (`k1=1.5, b=0.75`) | 42 / 149 | 0.2819 | 0.3036 | 0.3274 | 0.2540 | **0.3557** | **0.4295** | **0.3845** | **0.5417** | 0.1509 | 0.1667 | 42.42 |
| **MiniLM-L12-v2 (384-D, Bridged)** | **45 / 149** | **0.3020** | 0.3681 | 0.4239 | **0.3308** | 0.2416 | 0.2886 | 0.2594 | 0.4792 | **0.2453** | **0.1875** | **23.73** |
| Hybrid RRF Fixed ($\alpha=0.80$) | 43 / 149 | 0.2886 | 0.3742 | 0.4101 | 0.3227 | 0.3154 | 0.3356 | 0.3227 | 0.5000 | 0.2264 | 0.1458 | 62.60 |
| Multilingual E5 Small (384-D) | *Pending* | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | *Not cached offline* |

### Confusion Matrix — Hybrid RRF Fixed (Held-Out Test, $N=149$)
| Ground Truth \ Predicted | Non-Health | Refuted | Supported | Uncertain |
|---|---:|---:|---:|---:|
| **Non-Health** | **5** | 0 | 0 | 2 |
| **Refuted** | 2 | **8** | 6 | 49 |
| **Supported** | 2 | 6 | **9** | 24 |
| **Uncertain** | 4 | 1 | 10 | **21** |

*Note:* Test results after fixing evidence-text stance cues and Hybrid reranking are exploratory on the held-out split; independent confirmation on a fresh human-annotated sample (`human_validation_sample_30.csv`) is recommended.

---

## 3. Expanded Robustness Evaluation ($N=30$)

| Perturbation Type | Category | $N$ | Correct | Accuracy | Macro $F_1$ |
|---|---|---:|---:|---:|---:|
| Meaning-Changing | Negation (EN, inverse labels) | 6 | 3 | 0.5000 | 0.4857 |
| Meaning-Preserving | Typos (EN) | 6 | 3 | 0.5000 | 0.4333 |
| Meaning-Preserving | Paraphrase (EN) | 6 | 2 | 0.3333 | 0.2500 |
| Meaning-Preserving | Hindi Paraphrase | 4 | 1 | 0.2500 | 0.2000 |
| Meaning-Preserving | Hinglish Phonetic | 6 | 1 | 0.1667 | 0.1667 |
| Out-of-Domain | Non-Medical | 2 | 1 | 0.5000 | 0.3333 |

---

## 4. Minimal Colab Cell for Pending E5-Small & Live RAG

```python
# Run in Google Colab (with network/GPU) to complete E5-Small & Live RAG
from sentence_transformers import SentenceTransformer
import faiss, pandas as pd, numpy as np

ev_df = pd.read_csv("research/data/processed/verified_evidence_corpus.csv")
test_df = pd.read_csv("research/data/evaluation/standardized_evaluation_300.csv")
test_df = test_df[test_df["split"] == "test"].reset_index(drop=True)

e5 = SentenceTransformer("intfloat/multilingual-e5-small")
p_vecs = e5.encode(["passage: " + t for t in ev_df["evidence_text"]], normalize_embeddings=True)
q_vecs = e5.encode(["query: " + t for t in test_df["claim_text"]], normalize_embeddings=True)
idx = faiss.IndexFlatIP(p_vecs.shape[1]); idx.add(p_vecs.astype(np.float32))
scores, indices = idx.search(q_vecs.astype(np.float32), 5)
```

---

## 5. Contributions, Limitations & Remaining Publication Blockers

- **Experimentally Supported Contributions:** (1) Leakage-resistant audit quarantining 2,000 unverified MEDIQ rows; (2) Semantic domain gate improving domain accuracy from **46.98% to 93.29%**; (3) Evidence-text stance & negation alignment raising MiniLM Macro $F_1$ to **0.3308** (Gold Evidence **0.4931**) and Hybrid RRF Macro $F_1$ to **0.3227**; (4) Isotonic calibration cutting ECE by **68.6%**.
- **Remaining Publication Blockers:** (1) Offline sandbox prevented executing `intfloat/multilingual-e5-small` and `run_live_rag_comparison.py` (PubMed/Europe PMC); (2) `human_validation_sample_30.csv` awaits 2-reviewer annotation for Cohen's Kappa; (3) End-to-end accuracy (30.20%) remains below majority-class baseline (43.62%) due to 85.9% English corpus dominance and rule-based NLI limits—requiring transformer NLI (`mDeBERTa-v3-xnli`) in Colab.
