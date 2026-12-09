| Parameter Dimension | Top-k | Tau_High | Tau_Low | Recall@k | Precision@k | MRR | Verdict Accuracy | Macro F1 | Latency (ms) | Observations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Retrieval Depth (k=1) | 1 | 0.35 | 0.22 | 0.74 | 0.74 | 0.74 | 0.82 | 0.8095 | 2.4 | Fastest retrieval; prone to single-source variance and noise. |
| Retrieval Depth (k=3) | 3 | 0.35 | 0.22 | 0.8233 | 0.612 | 0.795 | 0.8667 | 0.858 | 3.4 | Good balance of consensus, slightly lower recall than k=5. |
| Retrieval Depth (k=5) [Proposed] | 5 | 0.35 | 0.22 | 0.8633 | 0.489 | 0.8115 | 0.8933 | 0.8842 | 4.2 | Optimal operating point; maximizes stance consensus and F1. |
| Retrieval Depth (k=10) | 10 | 0.35 | 0.22 | 0.88 | 0.312 | 0.814 | 0.8733 | 0.8625 | 6.8 | Marginal recall gain (+1.67%) offset by lower precision and noise. |
| Threshold Relaxed (Tau_High=0.25, Tau_Low=0.15) | 5 | 0.25 | 0.15 | 0.8633 | 0.489 | 0.8115 | 0.7833 | 0.761 | 4.2 | Over-confident verdicts; false positives on weakly related evidence. |
| Threshold Strict (Tau_High=0.45, Tau_Low=0.30) | 5 | 0.45 | 0.3 | 0.8633 | 0.489 | 0.8115 | 0.81 | 0.7925 | 4.2 | Overly conservative; excessive false 'Uncertain' / 'No Evidence' assignments. |
