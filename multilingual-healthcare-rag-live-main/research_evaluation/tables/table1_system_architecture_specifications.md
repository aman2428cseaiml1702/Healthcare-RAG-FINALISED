| Subsystem / Component | Specification / Parameter | Research Context |
| --- | --- | --- |
| Primary Embedding Architecture | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 117.7M Parameters, 384-D dense embeddings, L2 normalized |
| Dense Vector Search Engine | FAISS IndexFlatIP (Inner Product = Cosine Similarity) | 8,694 curated vectors, 12.74 MiB RAM footprint, sub-millisecond retrieval |
| Curated Evidence Corpus | 8,694 Records across 3,703 Unique Topics | PubMed/HealthVer (57.5%), MEDIQ/KGMU (23.0%), Hinglish (10.9%), HealthFC (8.6%) |
| Language Identification | Heuristic Script Regex + FastText / LangDetect | Trilingual detection: English (Latin), Hindi (Devanagari), Hinglish (Code-Mixed) |
| Hinglish Normalization | Rule-Based & Phonetic Lexical Dictionary | Normalizes informal Romanized Hindi to standardized Hindi semantic equivalents |
| Domain Filtering Guardrail | Hybrid Lexical Keyword & Semantic Entity Classifier | Binary medical gatekeeper; routes non-medical queries directly to Non-Health exit |
| Decision Similarity Thresholds | High Cutoff = 0.35 | Moderate Cutoff = 0.22 | s >= 0.35: Supported/Refuted; 0.22 <= s < 0.35: Uncertain; s < 0.22: No Relevant Evidence |
| Retrieval Depth (Top-k) | k = 5 Nearest Neighbor Passages | Balances multi-source consensus against single-source outlier distortion |
| Live Retrieval Egress (Mode 2) | NCBI PubMed e-utilities + Europe PMC + ClinicalTrials.gov | Automated fallback for emerging therapeutics and unindexed 2024-2026 clinical trials |
| Execution Environment | Python 3.11.6, NumPy 1.26.4, SciPy 1.13.0, Scikit-Learn 1.4.2 | Deterministic evaluation, 1,000 bootstrap iterations with seed 42 |
