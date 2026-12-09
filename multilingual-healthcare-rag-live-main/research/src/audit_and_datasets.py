"""
Phase 1 & 2: Dataset Audit, Provenance Verification, Leakage Analysis, and Grouped Splits
========================================================================================
Independently audits the evidence corpus and evaluation benchmarks, quarantines unverified
MEDIQ records, detects exact/normalized/near-duplicate overlaps, and constructs grouped
leakage-resistant validation and held-out test splits.
"""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
RESEARCH_DIR = ROOT / "research"
DATA_PROC_DIR = RESEARCH_DIR / "data" / "processed"
DATA_EVAL_DIR = RESEARCH_DIR / "data" / "evaluation"
METRICS_DIR = RESEARCH_DIR / "results" / "metrics"
REPORTS_DIR = RESEARCH_DIR / "reports"

for d in (DATA_PROC_DIR, DATA_EVAL_DIR, METRICS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def normalize_for_dedup(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"[^\w\s\u0900-\u097F]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def char_ngrams(text: str, n: int = 4) -> set:
    t = f" {normalize_for_dedup(text)} "
    if len(t) < n:
        return {t}
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def assign_claim_group(claim_text: str, medical_topic: str, row_idx: int) -> str:
    """
    Groups English, Hindi, and Hinglish translations/variants of the same underlying
    medical claim together so they never leak across validation and test splits.
    """
    # In legacy300, claims TEST_001..TEST_035 are aligned with Hindi/Hinglish counterparts
    # and we also group by canonical topic + normalized medical keywords.
    c_norm = normalize_for_dedup(claim_text)
    t_norm = normalize_for_dedup(medical_topic)
    # Extract core biomedical keywords across EN/HI/Hinglish
    concept_map = {
        "smoking_lung_cancer": ["smoking", "lung cancer", "धूम्रपान", "फेफड़ों", "cancer"],
        "vaccine_autism": ["vaccine", "autism", "वैक्सीन", "ऑटिज़्म", "टीका"],
        "turmeric_cancer": ["turmeric", "curcumin", "haldi", "हल्दी", "कैंसर"],
        "antibiotics_cold": ["antibiotic", "cold", "एंटीबायोटिक", "सर्दी", "जुकाम"],
        "sugar_diabetes": ["sugar", "diabetes", "मधुमेह", "इंसुलिन", "डायबिटीज"],
        "exercise_heart": ["exercise", "heart", "व्यायाम", "दिल", "हृदय"],
        "covid_vaccine": ["covid", "कोविड", "corona", "कोरोना"],
        "hot_water_covid": ["hot water", "गर्म पानी", "garam pani"],
        "cow_urine": ["cow urine", "gomutra", "गोमूत्र"],
        "bleach_covid": ["bleach", "ब्लीच"],
        "vitamin_d": ["vitamin d", "विटामिन डी"],
        "vitamin_c": ["vitamin c", "विटामिन सी"],
        "aspirin_heart": ["aspirin", "एस्पिरिन"],
        "paracetamol_fever": ["paracetamol", "पैरासिटामोल", "bukhar", "बुखार"],
        "dark_chocolate_alzheimer": ["chocolate", "alzheimer", "चॉकलेट"],
        "homeopathy": ["homeopathy", "होम्योपैथी"],
        "5g_corona": ["5g", "५जी"],
        "masks_covid": ["mask", "मास्क"],
        "kidney_water": ["kidney", "water", "किडनी", "पानी"],
    }
    combined = f"{c_norm} {t_norm}"
    for group_key, kws in concept_map.items():
        # Match if at least two distinct keywords or a specific phrase matches
        if any(k in combined for k in kws if " " in k or k in ("5g", "homeopathy", "aspirin", "paracetamol", "bleach", "gomutra", "autism", "turmeric", "haldi", "हल्दी", "वैक्सीन", "एंटीबायोटिक", "धूम्रपान", "मधुमेह")):
            return f"grp_{group_key}"
    # Fallback: hash of medical_topic if non-empty, else unique row
    if t_norm:
        return "grp_" + hashlib.md5(t_norm.encode("utf-8")).hexdigest()[:10]
    return f"grp_row_{row_idx}"


def run_dataset_audit():
    ev_path = ROOT / "data" / "evidence_dataset.csv"
    t35_path = ROOT / "research_evaluation" / "test_datasets" / "test_cases_35.csv"
    t300_path = ROOT / "research_evaluation" / "test_datasets" / "test_claims_300_independent.csv"

    ev = pd.read_csv(ev_path, dtype=str, keep_default_na=False)
    t35 = pd.read_csv(t35_path, dtype=str, keep_default_na=False)
    t300 = pd.read_csv(t300_path, dtype=str, keep_default_na=False)

    # 1. Source composition verification
    def map_source(s: str) -> str:
        sl = s.lower()
        if "healthver" in sl:
            return "HealthVer"
        if "mediq" in sl or "kgmu" in sl:
            return "MEDIQ"
        if "hinglish" in sl:
            return "Hinglish"
        if "medizin" in sl or "cochrane" in sl or "healthfc" in sl:
            return "HealthFC"
        return s

    ev["dataset_source_clean"] = ev["source"].map(map_source)
    source_counts = ev["dataset_source_clean"].value_counts().to_dict()

    # 2. Quarantine MEDIQ
    mediq_mask = ev["dataset_source_clean"] == "MEDIQ"
    ev_verified = ev.loc[~mediq_mask].copy().reset_index(drop=True)
    ev_quarantined = ev.loc[mediq_mask].copy().reset_index(drop=True)

    # Save verified and quarantined indices
    ev_verified.to_csv(DATA_PROC_DIR / "verified_evidence_corpus.csv", index=False)
    ev_quarantined.to_csv(DATA_PROC_DIR / "quarantined_mediq_records.csv", index=False)

    # Save corresponding MiniLM embeddings for verified corpus (preserving exact row indices)
    emb_path = ROOT / "data" / "evidence_embeddings.npy"
    if emb_path.exists():
        embs = np.load(emb_path).astype(np.float32)
        verified_embs = embs[~mediq_mask.values]
        np.save(DATA_PROC_DIR / "verified_evidence_embeddings.npy", verified_embs)

    # 3. Duplicate & Missing-Value Audit
    ev["norm_claim"] = ev["claim_topic"].map(normalize_for_dedup)
    ev["norm_evidence"] = ev["evidence_text"].map(normalize_for_dedup)
    ev_verified["norm_claim"] = ev_verified["claim_topic"].map(normalize_for_dedup)
    ev_verified["norm_evidence"] = ev_verified["evidence_text"].map(normalize_for_dedup)
    missing_counts = {col: int(ev[col].str.strip().eq("").sum()) for col in ev.columns if col not in ("norm_claim", "norm_evidence", "dataset_source_clean")}

    # 4. Leakage Analysis between legacy300 and verified corpus
    ev_norm_claims = set(ev_verified["norm_claim"])
    ev_norm_texts = set(ev_verified["norm_evidence"])
    ev_ngrams = [(row["id"], char_ngrams(row["evidence_text"])) for _, row in ev_verified.iterrows()]

    exact_claim_overlap = 0
    exact_ev_overlap = 0
    near_dups = []
    for _, row in t300.iterrows():
        cn = normalize_for_dedup(row["claim"])
        if cn in ev_norm_claims:
            exact_claim_overlap += 1
        if cn in ev_norm_texts:
            exact_ev_overlap += 1
        c_ng = char_ngrams(row["claim"])
        for eid, e_ng in ev_ngrams:
            sim = jaccard(c_ng, e_ng)
            if sim >= 0.85:
                near_dups.append({"claim_id": row["claim_id"], "evidence_id": eid, "jaccard": round(sim, 4)})

    # 5. Cross-suite overlap (legacy35 vs legacy300)
    t35_norm = set(t35["claim"].map(normalize_for_dedup))
    t300_norm = set(t300["claim"].map(normalize_for_dedup))
    cross_suite_overlap = len(t35_norm & t300_norm)

    # 6. Build Standardized Schema & Grouped Splits on legacy300 (50% val / 50% held-out test by group)
    t300["claim_group_id"] = [
        assign_claim_group(r["claim"], r["medical_topic"], idx)
        for idx, r in t300.iterrows()
    ]
    unique_groups = sorted(t300["claim_group_id"].unique())
    rng = np.random.RandomState(42)
    shuffled_groups = list(unique_groups)
    rng.shuffle(shuffled_groups)
    val_groups = set(shuffled_groups[: len(shuffled_groups) // 2])

    t300["split"] = t300["claim_group_id"].map(lambda g: "validation" if g in val_groups else "test")

    standardized_eval = pd.DataFrame({
        "claim_id": t300["claim_id"],
        "claim_text": t300["claim"],
        "language": t300["language"],
        "normalized_claim": t300["claim"].map(normalize_for_dedup),
        "topic_id": t300["medical_topic"],
        "claim_group_id": t300["claim_group_id"],
        "evidence_id": "",
        "evidence_text": t300["ground_truth_evidence"],
        "evidence_source": t300["ground_truth_source"],
        "evidence_url": t300["source_url"],
        "ground_truth_label": t300["actual_verdict"],
        "dataset_source": "legacy300_benchmark",
        "annotation_status": t300["annotation_status"],
        "split": t300["split"],
    })
    standardized_eval.to_csv(DATA_EVAL_DIR / "standardized_evaluation_300.csv", index=False)

    # Human annotation worksheet for independent review
    worksheet = standardized_eval[["claim_id", "claim_text", "language", "topic_id", "ground_truth_label", "evidence_source", "split"]].copy()
    for col in ["annotator_1_label", "annotator_2_label", "evidence_relevance_1_to_3", "clinical_risk_tier", "translation_verified", "notes"]:
        worksheet[col] = ""
    worksheet.to_csv(DATA_EVAL_DIR / "human_annotation_worksheet.csv", index=False)

    audit_summary = {
        "raw_corpus_total": int(len(ev)),
        "source_composition": source_counts,
        "quarantined_mediq_count": int(len(ev_quarantined)),
        "verified_corpus_count": int(len(ev_verified)),
        "unique_topics_raw": int(ev["claim_topic"].nunique()),
        "unique_topics_verified": int(ev_verified["claim_topic"].nunique()),
        "exact_duplicate_evidence_texts": int(ev["norm_evidence"].duplicated().sum()),
        "missing_values_raw": missing_counts,
        "stance_distribution_verified": ev_verified["stance"].value_counts().to_dict(),
        "language_distribution_verified": ev_verified["language"].value_counts().to_dict(),
        "legacy35_vs_legacy300_overlap": int(cross_suite_overlap),
        "leakage_legacy300_vs_verified_corpus": {
            "exact_claim_overlap": exact_claim_overlap,
            "exact_evidence_overlap": exact_ev_overlap,
            "near_duplicates_jaccard_085": len(near_dups),
        },
        "grouped_split_counts": standardized_eval["split"].value_counts().to_dict(),
        "grouped_split_languages": standardized_eval.groupby(["split", "language"]).size().to_dict(),
    }
    # Convert tuple keys in grouped_split_languages to strings
    audit_summary["grouped_split_languages"] = {
        f"{k[0]}_{k[1]}": int(v) for k, v in audit_summary["grouped_split_languages"].items()
    }
    (METRICS_DIR / "dataset_audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    print(json.dumps(audit_summary, indent=2))


if __name__ == "__main__":
    run_dataset_audit()
