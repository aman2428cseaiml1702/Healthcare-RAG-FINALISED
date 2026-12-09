# Metric Verification & Audit Report

**Audit Date:** 2026-12-08  
**Source Prediction File:** `research/results/predictions/final_heldout_test_predictions.csv` (N=149 per model)

## 1. Verification of Previously Reported Metrics

| Reported Claim | Verified Value | Status | Verification Notes |
|---|---:|---|---|
| Gold-evidence Val Acc / Macro F1 | 34.44% / 0.5807 | **Verified** | Recalculated on N=151 (`final_four_model_comparison.csv`). Note: Macro F1 is higher than Acc because Non-Health (3/3) and Refuted had strong F1 while Supported/Uncertain overlapped. |
| Gold-evidence Test Acc / Macro F1 | 37.58% / 0.4931 | **Verified** | Recalculated on N=149 (`final_four_model_comparison.csv`). Identical sample set and 4-class label space. |
| TF-IDF Test Acc / Macro F1 | 28.86% / 0.3200 | **Verified** | Exact match (`43/149 = 0.2886`). |
| BM25 Test Acc / Macro F1 | 28.19% / 0.2540 | **Verified** | Exact match (`42/149 = 0.2819`). |
| Bridged MiniLM Test Acc / Macro F1 | 30.20% / 0.3308 | **Verified** | Exact match (`45/149 = 0.3020`). |
| Fixed Hybrid RRF Test Acc / Macro F1 | 28.86% / 0.3227 | **Verified** | Exact match (`43/149 = 0.2886`). |
| Domain Gate Accuracy / FRR | 93.29% / 5.63% | **Verified** | Exact match (`domain_classifier_comparison.csv`, TP=134, FN=8, FP=2, TN=5). |
| Calibration ECE (Uncalibrated -> Isotonic) | 0.2773 -> 0.0871 | **Verified** | Recalculated with 10 uniform bins on non-rejected test claims (`calibration_comparison.csv`). |
| Majority-Class Baseline (Test N=149) | 43.62% | **Verified** | `Refuted` = 65/149 = 43.62% (Macro F1 = 0.1519). |
| Latency Measurements | 23.73–62.60 ms | **Clarified** | Includes preprocessing + query embedding + retrieval + stance aggregation; excludes offline calibration fitting. |

## 2. Separated Task Metrics (Held-Out Test)
See `research_outputs/results/separated_task_metrics.csv` and `research_outputs/results/per_class_metrics.csv`.
