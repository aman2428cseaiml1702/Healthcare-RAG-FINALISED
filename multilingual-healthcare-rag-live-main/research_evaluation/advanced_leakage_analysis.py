"""Structural and textual overlap audit. Candidate pairs require adjudication."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from research_evaluation.lexical_baselines import normalize_text, tokens


def key(text):
    return " ".join(tokens(text))


def audit(corpus, suites, near_threshold):
    topics = corpus.claim_topic.map(key)
    embedded_claims = corpus.evidence_text.str.extract(
        r"(?i)^claim:\s*(.*?)\s*\|\s*finding:", expand=False
    ).fillna("")
    fields = {"claim_topic": corpus.claim_topic, "embedded_claim": embedded_claims}
    overlaps = {}
    removed = set()
    for suite, claims in suites.items():
        keys = {key(claim) for claim in claims.claim} - {""}
        exact = set()
        normalized = set()
        for values in fields.values():
            exact.update(corpus.loc[values.isin(set(claims.claim) - {""}), "id"])
            normalized.update(corpus.loc[values.map(key).isin(keys), "id"])
        removed.update(normalized)
        overlaps[suite] = {
            "exact_evidence_rows": len(exact),
            "normalized_evidence_rows": len(normalized),
            "literal_topic_matches": len(set(claims.medical_topic.map(key)) & set(topics) - {""}),
        }

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 preprocessor=normalize_text)
    texts = pd.concat(list(fields.values()), ignore_index=True)
    index = vectorizer.fit_transform(texts)
    candidate_pairs = set()
    for suite, claims in suites.items():
        scores = (vectorizer.transform(claims.claim) @ index.T).tocoo()
        for row, column, score in zip(scores.row, scores.col, scores.data):
            evidence_id = corpus.id.iloc[column % len(corpus)]
            if score >= near_threshold and evidence_id not in removed:
                candidate_pairs.add((suite, claims.claim_id.iloc[row], evidence_id))
    near = sorted(candidate_pairs)
    overlap_35_300 = set(suites["legacy35"].claim.map(key)) & set(suites["legacy300"].claim.map(key))
    summary = {"suites": overlaps, "normalized_35_300_overlap": len(overlap_35_300 - {""}),
               "removed_evidence_rows": len(removed), "near_pairs_for_review": len(near),
               "near_threshold": near_threshold,
               "semantic_and_translation_checks": "Unavailable: no executed semantic audit or reviewed group IDs",
               "calibration_overlap": "Unavailable: no separate reviewed calibration set"}
    return corpus.loc[~corpus.id.isin(removed)].copy(), summary, near

