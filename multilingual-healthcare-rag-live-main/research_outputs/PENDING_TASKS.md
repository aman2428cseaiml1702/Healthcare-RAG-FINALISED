# Pending Tasks (Non-Automated / Credential-Gated)

1. **Two-Reviewer Human Annotation (`HUMAN_ANNOTATION_WORKSHEET.csv`):** Complete blind human labeling ($N=60$) and run `research/src/inter_annotator_agreement.py` to compute genuine Cohen's $\kappa$.
2. **External LLM API Evaluation (`CONTEXT_AWARE_COMPARISON.csv`):** Configure `LLM_API_KEY` in `.env` and run `ContextualAILayer` on the benchmark to measure token cost, latency, and accuracy delta over the deterministic pipeline.
3. **Hindi Curated Corpus Expansion:** Source or human-translate verified `Supported` and `Refuted` Hindi medical claims to resolve the 58-record `uncertain`-only corpus imbalance.
