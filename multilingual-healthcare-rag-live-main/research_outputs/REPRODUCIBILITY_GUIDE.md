# Reproducibility Guide

```powershell
# 1. Verify environment & MiniLM equivalence
.\.venv\Scripts\python.exe scripts/verify_environment.py

# 2. Run unit tests (25 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Run dataset audit, separated task metrics, and full experiments
.\.venv\Scripts\python.exe research/src/audit_and_datasets.py
.\.venv\Scripts\python.exe research/src/improved_stance_and_hybrid.py
.\.venv\Scripts\python.exe research/src/audit_and_separate_tasks.py
```
For Transformer NLI (`mDeBERTa-v3-base-mnli-xnli`), `multilingual-e5-small`, and Live RAG, run `research_outputs/notebooks/Multilingual_Healthcare_Full_Evaluation_Colab.ipynb` on Google Colab.
