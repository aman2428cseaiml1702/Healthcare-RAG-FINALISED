# Multilingual Healthcare Misinformation Verification with RAG

This research app checks health claims in English, Hindi (हिंदी), and Hinglish. It uses retrieval-augmented generation (RAG) to find relevant clinical evidence and a fine-tuned mDeBERTa-v3 natural language inference (NLI) model to assess whether that evidence supports or contradicts the claim. The Gradio interface reports the verdict, risk level, evidence excerpts, and available citations.

## Retrieval modes

| Mode | How it finds evidence |
| --- | --- |
| Curated | Searches the 8,694 records in `data/evidence_dataset.csv` using multilingual MiniLM embeddings and a FAISS vector index when available. |
| Live | Queries PubMed Central, Europe PMC, ClinicalTrials.gov, and WHO. Google Fact Check is available with an API key. This mode retrieves evidence from external sources. |
| Combined (default) | Retrieves from both the curated corpus and live sources, then ranks the combined results by similarity to the claim. |

The curated corpus draws on HealthVer, MEDIQ, Hinglish health data, and HealthFC. The app uses the CSV above for curated retrieval. The research experiments also evaluate multilingual E5 and hybrid retrieval configurations. The current Gradio interface still labels the curated mode as 6,694 records, while the CSV it loads contains 8,694.

## Claim verification

- Multilingual preprocessing normalizes English, Hindi, and Hinglish input. A health-domain filter screens unrelated claims.
- The default verifier uses the bundled fine-tuned mDeBERTa-v3 checkpoint. It evaluates retrieved evidence for entailment, contradiction, and neutrality. Rule-based stance is available as a separate option and serves as a fallback if NLI fails.
- Optional contextual understanding uses OpenAI, Gemini, or Groq to normalize a claim before retrieval. Enter the selected provider's API key in the Gradio interface to enable it.
- The interface displays **Supported**, **Refuted**, or **Uncertain** for health claims and provides source excerpts where available. This is a research prototype for evidence review. Seek qualified medical advice for care decisions.

## Run locally

Install Python 3.10+ and Git LFS, then run:

```bash
git lfs install
git clone https://github.com/aman2428cseaiml1702/Healthcare-RAG-FINALISED.git
cd Healthcare-RAG-FINALISED/multilingual-healthcare-rag-live-main
python -m pip install -r requirements.txt
python src/app.py
```

Open [the local Gradio app](http://127.0.0.1:7860). The retrieval models load when first used and may need internet access to download the embedding model. Live sources require an internet connection. For Google Fact Check, enter your key in the UI or set the `GOOGLE_FACTCHECK_API_KEY` environment variable.

## Code and research

- [Gradio app](src/app.py) contains the interface and verification workflow.
- [Retrieval engine](src/rag_engine.py) and [live connectors](src/live_retriever.py) handle evidence search.
- [Research code](research/src) contains training and evaluation pipelines, including multilingual E5 retrieval and NLI experiments.
- [Final research findings](research_outputs/final_ieee/FINAL_RESEARCH_FINDINGS.md) report held-out retrieval and verification results separately from NLI evaluated on gold evidence.
- [Repository tests](tests) cover the application and research pipeline.
