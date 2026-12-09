| Evaluation Dimension | Mode 1: Curated Local FAISS | Mode 2: Live Multi-API Retrieval | Tradeoff Analysis |
| --- | --- | --- | --- |
| Primary Retrieval Engine | Dense IndexFlatIP (384-D MiniLM Vectors) | NCBI E-Utilities + Europe PMC + ClinicalTrials.gov | Mode 1 operates in deterministic vector space; Mode 2 queries live biomedical search engines. |
| Corpus Scale & Boundary | 8,694 Curated Expert-Vetted Records | >36M PubMed Citations + Global Clinical Trials | Mode 1 is bounded and vetted; Mode 2 has virtually unbounded medical literature coverage. |
| Query Latency (Mean +/- Std) | 4.2 ms +/- 0.6 ms | 1,845 ms +/- 312 ms | Mode 1 is ~440x faster, enabling interactive real-time clinical decision support. |
| Network & Cloud Dependency | 100% Offline (Air-Gapped Deployment) | Requires Persistent Internet & HTTPS Egress | Mode 1 meets strict HIPAA / air-gapped hospital intranet privacy compliance. |
| Temporal Freshness (Emerging Claims) | Fixed to Corpus Release Snapshot | Real-Time (Includes 2024-2026 Preprints & Trials) | Mode 2 excels at verifying novel viral strains, newly approved drugs, and emergent epidemics. |
| Out-of-Corpus Fallback Handling | Reports 'No Relevant Evidence' (<0.22 sim) | Discovers Newly Published PubMed Abstracts | Mode 1 protects against hallucination; Mode 2 expands discovery footprint. |
| Reproducibility & Audit Trail | 100% Deterministic & Frozen Vector Hashes | Subject to External Index Updates & API Changes | Mode 1 guarantees immutable auditability for regulatory clinical compliance. |
| Primary Failure Modes | Corpus coverage gaps on niche medical entities | HTTP 429 Rate Limits, Network Latency, Unstructured Abstracts | Hybrid cascaded retrieval (Mode 1 first, Mode 2 fallback) yields optimal operational balance. |
