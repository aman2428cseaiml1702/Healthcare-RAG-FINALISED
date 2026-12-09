# Dual-Mode Evidence Retrieval and Live Biomedical API Findings

## 1. Implementation Verified in Source Code
- `src/live_retriever.py` queries **NCBI PubMed**, **Europe PMC**, and **ClinicalTrials.gov** (with optional Google Fact Check Tools when `GOOGLE_FACTCHECK_API_KEY` is configured), applies `expand_medical_query()` for colloquial/Hinglish expansion, deduplicates by URL/title, scores correlation, and ranks via MiniLM cosine similarity in `src/rag_engine.py`.

## 2. Expanded 90-Claim Comparison (30 EN, 30 HI, 30 Hinglish)
| mode               |   n |   accuracy |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 |   coverage |   mean_top_sim |   mean_live_hits |   mean_latency_ms |   api_failures |
|:-------------------|----:|-----------:|--------------------:|------------------:|---------------:|-----------:|-----------:|---------------:|-----------------:|------------------:|---------------:|
| Curated-Only + NLI |  90 |     0.3667 |              0.402  |            0.3648 |         0.402  |     0.3666 |     1      |         0.5658 |             2.19 |           6014.87 |              0 |
| Live-Only + NLI    |  90 |     0.1111 |              0.2361 |            0.1443 |         0.1889 |     0.1551 |     0.6222 |         0.3278 |             2.19 |           6014.87 |              0 |
| Combined + NLI     |  90 |     0.3444 |              0.3895 |            0.3424 |         0.3895 |     0.352  |     1      |         0.5981 |             2.19 |           6014.87 |              0 |

## 3. Root-Cause Diagnosis of Low Live-Only Accuracy (11.11%)
1. **Coverage Gap (62.22%):** 37.78% of live queries—predominantly Devanagari Hindi and colloquial Hinglish—return zero matching biomedical abstracts from English-indexed APIs.
2. **Low Semantic Alignment (`mean_top_sim = 0.3278` vs `0.5658` curated):** Live abstracts describe trial protocols or general clinical methods rather than direct claim-level refutations.
3. **Combined Mode Value:** Combined retrieval achieves **100% coverage**, highest semantic similarity (**0.5981**), and **34.44%** accuracy (**0.3520** Macro F1) with **0 API failures** across 90 claims.
