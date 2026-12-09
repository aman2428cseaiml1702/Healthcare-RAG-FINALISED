# Reproducibility and Environment Record

- **Retrieval Models:** `intfloat/multilingual-e5-small` (384-D), `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-D), `BM25Okapi(k1=1.5, b=0.75)`.
- **NLI Model:** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (`id2label`: `{0: entailment, 1: neutral, 2: contradiction}`, `max_length=192`, premise=evidence, hypothesis=claim).
- **Validation-Frozen Hyperparameters:** MiniLM domain gate `tau=0.35`; E5-Small top-`k=3`; `max_decisive` aggregation (`tau_dec=0.35`, `margin=0.05`, `conflict_th=0.35`).
- **Random Seeds:** `seed=42` (bootstrap & splits), `seed=2026` (independent benchmark sampling).
- **Software:** Python 3.11.6, PyTorch 2.14.1+cpu, `sentence-transformers 6.2.0`, `faiss-cpu 1.15.1`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `rank-bm25 0.2.2`.
- **Execution Scripts:**
  1. `research/src/optimize_pipeline_validation.py`
  2. `research/src/build_independent_benchmark.py`
  3. `research/src/run_live_rag_expanded.py`
  4. `research/src/run_final_ieee_evaluation.py`
  5. `research/src/run_robustness_and_extras.py`
  6. `research/src/generate_ieee_figures.py`
  7. `research/src/build_ieee_package.py`
