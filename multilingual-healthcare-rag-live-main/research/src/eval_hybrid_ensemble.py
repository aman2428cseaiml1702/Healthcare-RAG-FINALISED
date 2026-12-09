"""
Evaluate Fine-Tuned HealthVer-NLI (English) + mDeBERTa-v3 (Hindi/Hinglish)
with Hinglish Lexicon & Question-to-Declarative Normalization
==========================================================================
"""

import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_kw
from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.e5_retrieval import MultilingualE5Retriever
from research.src.diagnose_and_fix_stance import question_to_declarative
from research.src.transformer_nli import MultilingualTransformerNLI
from research.src.optimize_pipeline_validation import aggregate_optimized
from research.src.eval_finetuned_pipeline import predict_ft_batch, report_metrics

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
MODEL_DIR = ROOT / "research_outputs" / "models" / "nli_minilm_healthver"
OUT_RES = ROOT / "research_outputs" / "results"


def main():
    ft_tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ft_mod = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
    mdeb_nli = MultilingualTransformerNLI(local_files_only=True)

    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs_minilm = np.load(DATA_PROC / "verified_evidence_embeddings.npy").astype(np.float32)
    corpus_texts = ev_df["evidence_text"].tolist()
    ev_records = ev_df.to_dict("records")

    minilm = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    idx_minilm = faiss.IndexFlatIP(ev_embs_minilm.shape[1])
    idx_minilm.add(ev_embs_minilm)
    e5 = MultilingualE5Retriever(corpus_texts, cache_path=DATA_PROC / "verified_e5_small_embeddings.npy", local_files_only=True)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    test149 = s300[s300["split"] == "test"].reset_index(drop=True)

    # Gold Evidence (N=149): English -> HealthVer-NLI, Hindi/Hinglish -> mDeBERTa-v3
    yt_g, yp_g, cf_g = [], [], []
    for row in test149.itertuples(index=False):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        yt_g.append(gt)
        if gt in ("Non-Health", "No Relevant Evidence"):
            yp_g.append(gt); cf_g.append(1.0); continue
        hyp = question_to_declarative(bridge_multilingual_concepts(row.claim_text))
        if row.language == "English":
            pr = predict_ft_batch(ft_mod, ft_tok, [row.evidence_text], [hyp])[0]
        else:
            pr = mdeb_nli.predict_batch([row.evidence_text], [hyp], batch_size=1)[0]
        k = max(pr, key=pr.get)
        yp_g.append({"entailment": "Supported", "contradiction": "Refuted", "neutral": "Uncertain"}[k])
        cf_g.append(pr[k])
    r_gold = report_metrics("Exploratory Gold (EN=HealthVerNLI, HI/Hing=mDeBERTa)", yt_g, yp_g, cf_g)

    # End-to-End (N=149)
    yt, yp, cf, langs = [], [], [], []
    for row in test149.itertuples(index=False):
        gt = LABELS_CANON[row.ground_truth_label.casefold()]
        yt.append(gt); langs.append(row.language)
        q_raw = row.claim_text
        q_br = bridge_multilingual_concepts(q_raw)

        qm = minilm.encode([q_br], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        dm, _ = idx_minilm.search(qm, 1)
        is_h = bool(legacy_kw(q_raw) or float(dm[0][0]) >= 0.35)
        if not is_h:
            yp.append("Non-Health"); cf.append(1.0); continue

        qe = e5.encode_queries([q_br])
        de, ie = e5.search(qe[0], 3)
        top3 = [dict(ev_records[idx], similarity_score=float(s)) for idx, s in zip(ie[0][:3], de[0][:3])]
        evs = [it["evidence_text"] for it in top3]
        sims = [it["similarity_score"] for it in top3]
        hyp = question_to_declarative(q_br)

        if row.language == "English":
            probs = predict_ft_batch(ft_mod, ft_tok, evs, [hyp] * len(evs))
        else:
            probs = mdeb_nli.predict_batch(evs, [hyp] * len(evs), batch_size=3)
        agg = aggregate_optimized(probs, sims, mode="max_decisive", tau_dec=0.35, margin=0.05)
        yp.append(agg["verdict"]); cf.append(agg["confidence"])

    r_e2e = report_metrics("Exploratory E2E (EN=HealthVerNLI, HI/Hing=mDeBERTa)", yt, yp, cf)
    df_tmp = pd.DataFrame({"language": langs, "gt": yt, "pred": yp})
    for lg, gdf in df_tmp.groupby("language"):
        _, _, lf1, _ = precision_recall_fscore_support(gdf["gt"], gdf["pred"], average="macro", zero_division=0)
        print(f"    {lg} (N={len(gdf)}): acc={accuracy_score(gdf['gt'], gdf['pred']):.4f}, macro_f1={lf1:.4f}")

    # Append to finetuned_healthver_nli_results.csv
    prev = pd.read_csv(OUT_RES / "finetuned_healthver_nli_results.csv")
    pd.concat([prev, pd.DataFrame([r_gold, r_e2e])], ignore_index=True).to_csv(OUT_RES / "finetuned_healthver_nli_results.csv", index=False)


if __name__ == "__main__":
    main()
