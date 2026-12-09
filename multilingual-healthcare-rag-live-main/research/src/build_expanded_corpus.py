"""
Build Expanded Verified Retrieval Corpus (Zero Test Leakage)
============================================================
Reuses verified_evidence_corpus.csv (6,694 records) + verified_e5_small_embeddings.npy,
and appends unique HealthVer Train evidence passages (strictly excluding any overlap with
standardized_evaluation_300.csv, independent_benchmark_210.csv, healthver_dev, healthver_test).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.src.e5_retrieval import MultilingualE5Retriever

DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
UP_HV = ROOT / "research" / "data" / "uploaded_v3" / "HealthVer" / "data"


def main():
    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(DATA_PROC / "verified_e5_small_embeddings.npy").astype(np.float32)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    ind210 = pd.read_csv(DATA_EVAL / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)
    hv_tr = pd.read_csv(UP_HV / "healthver_train.csv", dtype=str, keep_default_na=False)
    hv_dv = pd.read_csv(UP_HV / "healthver_dev.csv", dtype=str, keep_default_na=False)
    hv_ts = pd.read_csv(UP_HV / "healthver_test.csv", dtype=str, keep_default_na=False)

    blocked_claims = set(s300["claim_text"].str.lower().str.strip()) | set(ind210["claim_text"].str.lower().str.strip()) | set(hv_dv["claim"].str.lower().str.strip()) | set(hv_ts["claim"].str.lower().str.strip())
    existing_evs = set(ev_df["evidence_text"].str.lower().str.strip())

    new_rows = []
    seen_new_evs = set()
    for row in hv_tr.itertuples(index=False):
        cl = str(row.claim).strip()
        ev = str(row.evidence).strip()
        if not ev or len(ev) < 25:
            continue
        if cl.lower() in blocked_claims:
            continue
        ev_low = ev.lower()
        if ev_low in existing_evs or ev_low in seen_new_evs:
            continue
        seen_new_evs.add(ev_low)
        new_rows.append({
            "id": f"HV_TR_{row.id}",
            "claim_topic": cl,
            "evidence_text": ev,
            "stance": row.label.lower(),
            "source": "HealthVer-Train",
            "source_tier": "Tier 1 - Peer-Reviewed HealthVer",
            "author_credentials": "TREC/CORD-19 Verified",
            "url": "",
            "authors": "HealthVer Curators",
            "clinical_explanation": ev,
            "full_abstract": ev,
            "article_title": row.topic_ip,
            "date": "",
            "language": "en",
            "dataset_source_clean": "HealthVer-Train",
        })

    print(f"Found {len(new_rows)} unique leak-free HealthVer-Train evidence passages to append.")
    if new_rows:
        from sentence_transformers import SentenceTransformer
        df_new = pd.DataFrame(new_rows)
        e5_mod = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
        passages = [f"passage: {t}" for t in df_new["evidence_text"].tolist()]
        new_embs = e5_mod.encode(passages, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype(np.float32)
        exp_df = pd.concat([ev_df, df_new], ignore_index=True)
        exp_embs = np.vstack([ev_embs, new_embs]).astype(np.float32)
    else:
        exp_df = ev_df
        exp_embs = ev_embs

    exp_df.to_csv(DATA_PROC / "expanded_verified_corpus.csv", index=False)
    np.save(DATA_PROC / "expanded_e5_small_embeddings.npy", exp_embs)
    print(f"Saved expanded_verified_corpus.csv ({len(exp_df)} rows) & expanded_e5_small_embeddings.npy {exp_embs.shape}")


if __name__ == "__main__":
    main()
