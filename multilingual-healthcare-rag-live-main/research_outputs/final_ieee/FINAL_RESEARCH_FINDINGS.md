# Final Research Summary

- Validation ($N=151$): Original MiniLM `32.45%` (`0.3096` F1) -> Config B **`41.72%`** (**`0.3679` F1**)
- Held-Out Config B:
| split               |   n |   accuracy | acc_95ci         |   balanced_accuracy |   macro_precision |   macro_recall |   macro_f1 | f1_95ci          |   weighted_f1 |   ece_10bin |   hit_at_1 |   hit_at_5 |    mrr |   ndcg_at_5 |   mean_latency_ms |
|:--------------------|----:|-----------:|:-----------------|--------------------:|------------------:|---------------:|-----------:|:-----------------|--------------:|------------:|-----------:|-----------:|-------:|------------:|------------------:|
| exploratory_test    | 149 |     0.3557 | [0.2838, 0.4315] |              0.4536 |            0.3863 |         0.4536 |     0.3832 | [0.2817, 0.4606] |        0.3473 |      0.5247 |     0.0809 |     0.2353 | 0.1299 |      0.1555 |            368.36 |
| corpus_derived_test | 210 |     0.3762 | [0.3143, 0.4381] |              0.4637 |            0.5026 |         0.4637 |     0.4811 | [0.4084, 0.5342] |        0.3862 |      0.4922 |     0.505  |     0.6337 | 0.5596 |      0.573  |            437.55 |
- Gold-Evidence Colab NLI:
| split               | eval_type         |   n |   accuracy |   macro_precision |   macro_recall |   macro_f1 |
|:--------------------|:------------------|----:|-----------:|------------------:|---------------:|-----------:|
| validation          | gold_evidence_nli | 593 |     0.6459 |            0.661  |         0.6526 |     0.6449 |
| exploratory_test    | gold_evidence_nli | 142 |     0.4718 |            0.5091 |         0.5027 |     0.4671 |
| corpus_derived_test | gold_evidence_nli | 202 |     0.5099 |            0.6424 |         0.4377 |     0.3915 |
