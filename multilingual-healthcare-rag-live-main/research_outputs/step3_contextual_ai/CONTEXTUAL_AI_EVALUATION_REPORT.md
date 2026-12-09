# Step 3 Contextual AI & Colab Fine-Tuned NLI Evaluation Report

## 1. Executed Configurations
- **LLM Provider / Model:** `gemini` / `gemini-3.5-flash-lite` (`api_calls=266`, `tokens=116554`, estimated cost `\$0.01748`).
- **Colab Fine-Tuned `mDeBERTa-v3` Checkpoint:** `research_outputs/MEDICAL_NLI_TRAINED_RESULTS/model/`.

## 2. Validation Model Comparison (N=151)
| configuration                                              |   n |   accuracy |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |   ece_10bin |   brier_score |   incorrect_decisive_rate |   mean_latency_ms |
|:-----------------------------------------------------------|----:|-----------:|--------------------:|------------------:|---------------:|-----------:|--------------:|------------:|--------------:|--------------------------:|------------------:|
| A. Optimized Baseline (BM25+E5 Dedup + Zero-Shot mDeBERTa) |  30 |     0.4667 |              0.5929 |            0.4936 |         0.5929 |     0.5033 |        0.4691 |      0.5298 |        0.4992 |                    0.4    |           3058.66 |
| B. Hybrid BM25+E5 Dedup + Colab Fine-Tuned mDeBERTa        |  30 |     0.5667 |              0.6637 |            0.5583 |         0.6637 |     0.5826 |        0.5741 |      0.3556 |        0.3547 |                    0.3333 |            428.71 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         |  30 |     0.5667 |              0.6298 |            0.5137 |         0.6298 |     0.5492 |        0.557  |      0.3196 |        0.3166 |                    0.3333 |           1619.48 |
| D. Full Contextual AI Pipeline + Evidence Reranking        |  30 |     0.5667 |              0.6298 |            0.5137 |         0.6298 |     0.5492 |        0.557  |      0.3196 |        0.3166 |                    0.3333 |          17230    |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | 151 |     0.3974 |              0.4329 |            0.336  |         0.4329 |     0.361  |        0.3958 |      0.4683 |        0.462  |                    0.5392 |           6184.16 |
| D. Full Contextual AI Pipeline + Evidence Reranking        | 151 |     0.3907 |              0.4355 |            0.3387 |         0.4355 |     0.3611 |        0.389  |      0.4881 |        0.4778 |                    0.5269 |          14136.1  |

## 3. Retrieval Comparison
| configuration                      |   hit_at_1 |   hit_at_5 |    mrr |   ndcg_at_5 |
|:-----------------------------------|-----------:|-----------:|-------:|------------:|
| B. Hybrid BM25+E5 Dedup (Baseline) |     0.0993 |     0.1987 | 0.1404 |      0.1531 |
| C. Contextual Query Reformulation  |     0.0897 |     0.1931 | 0.1294 |      0.1416 |
| D. Full Contextual AI + Reranking  |     0.0897 |     0.1862 | 0.1257 |      0.1382 |

## 4. Language-Wise Performance
| configuration                                              | language   |   n |   accuracy |   macro_f1 |
|:-----------------------------------------------------------|:-----------|----:|-----------:|-----------:|
| A. Optimized Baseline (BM25+E5 Dedup + Zero-Shot mDeBERTa) | English    |  10 |     0.7    |     0.7    |
| A. Optimized Baseline (BM25+E5 Dedup + Zero-Shot mDeBERTa) | Hindi      |  10 |     0.2    |     0.1667 |
| A. Optimized Baseline (BM25+E5 Dedup + Zero-Shot mDeBERTa) | Hinglish   |  10 |     0.5    |     0.5037 |
| B. Hybrid BM25+E5 Dedup + Colab Fine-Tuned mDeBERTa        | English    |  10 |     0.6    |     0.5595 |
| B. Hybrid BM25+E5 Dedup + Colab Fine-Tuned mDeBERTa        | Hindi      |  10 |     0.4    |     0.3083 |
| B. Hybrid BM25+E5 Dedup + Colab Fine-Tuned mDeBERTa        | Hinglish   |  10 |     0.7    |     0.6571 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | English    |  10 |     0.7    |     0.7292 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | Hindi      |  10 |     0.4    |     0.2857 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | Hinglish   |  10 |     0.6    |     0.4571 |
| D. Full Contextual AI Pipeline + Evidence Reranking        | English    |  10 |     0.7    |     0.7292 |
| D. Full Contextual AI Pipeline + Evidence Reranking        | Hindi      |  10 |     0.4    |     0.2857 |
| D. Full Contextual AI Pipeline + Evidence Reranking        | Hinglish   |  10 |     0.6    |     0.4571 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | English    |  52 |     0.5385 |     0.4613 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | Hindi      |  47 |     0.2766 |     0.2057 |
| C. Contextual Query Reformulation + Fine-Tuned NLI         | Hinglish   |  52 |     0.3654 |     0.3479 |
| D. Full Contextual AI Pipeline + Evidence Reranking        | English    |  52 |     0.5385 |     0.4619 |
| D. Full Contextual AI Pipeline + Evidence Reranking        | Hindi      |  47 |     0.2128 |     0.152  |
| D. Full Contextual AI Pipeline + Evidence Reranking        | Hinglish   |  52 |     0.4038 |     0.3963 |
