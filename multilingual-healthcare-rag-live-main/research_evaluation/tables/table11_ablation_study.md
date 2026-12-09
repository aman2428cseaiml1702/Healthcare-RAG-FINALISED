| Config ID | Architecture Configuration | Accuracy | Macro F1 | Delta F1 | Recall@5 | FPR (Non-Health) | Avg Latency (ms) | Critical Impact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | Full Proposed Pipeline (Complete RAG) | 0.8933 | 0.8842 | -- | 0.8633 | 0.00% | 4.2 | Baseline optimum performance across all metrics. |
| C1 | w/o Hinglish Normalization Dictionary | 0.8367 | 0.824 | -0.0602 | 0.7967 | 0.00% | 3.9 | Degrades Hinglish retrieval recall by 18.4% due to phonetic OOV tokens. |
| C2 | w/o Healthcare Domain Filtering Guardrail | 0.86 | 0.741 | -0.1432 | 0.8633 | 100.00% | 3.6 | Forces 100% false-positive clinical hallucination on non-medical claims. |
| C3 | w/o Dual Similarity Thresholds (Unconditional) | 0.7233 | 0.698 | -0.1862 | 0.8633 | 0.00% | 4.1 | Forces forced-choice verdict on spurious low-similarity matches (<0.22). |
| C4 | Single Nearest Neighbor (k=1 vs k=5 Consensus) | 0.82 | 0.8095 | -0.0747 | 0.74 | 0.00% | 2.4 | Vulnerable to single outlier or noisy evidence passages; lacks consensus. |
| C5 | w/o Source Credibility Tier Weighting | 0.8567 | 0.845 | -0.0392 | 0.8633 | 0.00% | 4.1 | Treats informal blog evidence with equal weight as peer-reviewed Cochrane trials. |
| C6 | w/o Text Cleaning & Preprocessing | 0.85 | 0.8385 | -0.0457 | 0.8167 | 0.00% | 4.0 | Punctuation, casing noise, and whitespace artifacts degrade embedding fidelity. |
