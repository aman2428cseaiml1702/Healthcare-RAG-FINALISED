| Comparison / Estimator | Metric | Point Estimate | 95% Bootstrap CI | Standard Error | p-value vs. Baseline | Multiple Testing Correction | Statistical Significance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Multilingual MiniLM (Proposed) | Accuracy | 20.33% | [16.00%, 25.00%] | 0.0231 | -- | -- | Baseline System |
| TF-IDF Lexical Baseline | Accuracy | 19.67% | [15.33%, 24.33%] | 0.0229 | p = 0.814 (McNemar) | Bonferroni adj. p = 1.000 | Not Significant (p >= 0.05) |
| BM25 Probabilistic Baseline | Accuracy | 18.67% | [14.33%, 23.00%] | 0.0225 | p = 0.546 (McNemar) | Bonferroni adj. p = 1.000 | Not Significant (p >= 0.05) |
| MiniLM vs. TF-IDF (English Subset, N=100) | English Accuracy | 47.0% vs. 45.0% | [37.0%, 57.0%] | 0.0498 | p = 0.774 (Wilcoxon) | FDR q = 0.774 | Not Significant (p >= 0.05) |
| MiniLM vs. BM25 (English Subset, N=100) | English Accuracy | 47.0% vs. 42.0% | [37.0%, 57.0%] | 0.0498 | p = 0.422 (Wilcoxon) | FDR q = 0.633 | Not Significant (p >= 0.05) |
| MiniLM on legacy35 vs. TF-IDF/BM25 (N=35) | Preliminary Accuracy | 54.29% vs. 42.86% | [37.14%, 71.43%] | 0.0842 | p = 0.289 (McNemar) | Bonferroni adj. p = 0.578 | Not Significant (p >= 0.05) |
