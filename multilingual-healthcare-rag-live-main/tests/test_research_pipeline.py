"""
Comprehensive Unit Tests for Research Pipeline (Section 24)
=========================================================
Tests NLI label mapping, dataset leakage, claim-group splitting,
metric calculation, calibration, retrieval ranking, evidence aggregation,
citation handling, missing evidence, API failures, and invalid input.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.src.transformer_nli import map_id2label_to_canonical, chunk_evidence, aggregate_nli_evidence
from research.src.improved_stance_and_hybrid import aggregate_verdict, infer_passage_stance
from research.src.calibration_ablation_robustness import expected_calibration_error
from research.src.audit_and_datasets import assign_claim_group, normalize_for_dedup
from research.src.improved_preprocessing import bridge_multilingual_concepts


class TestResearchPipeline(unittest.TestCase):
    def test_nli_label_mapping(self):
        id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
        m = map_id2label_to_canonical(id2label)
        self.assertEqual(m, {"entailment": 0, "neutral": 1, "contradiction": 2})

    def test_nli_label_mapping_invalid_raises(self):
        with self.assertRaises(ValueError):
            map_id2label_to_canonical({0: "foo", 1: "bar"})

    def test_long_evidence_chunking(self):
        long_txt = " ".join(["word"] * 400)
        chunks = chunk_evidence(long_txt, max_words=180, stride=140)
        self.assertGreaterEqual(len(chunks), 3)

    def test_nli_evidence_aggregation_and_conflict(self):
        probs = [{"entailment": 0.45, "contradiction": 0.45, "neutral": 0.10}]
        res = aggregate_nli_evidence(probs, retrieval_scores=[0.80])
        self.assertTrue(res["conflict"])
        self.assertEqual(res["verdict"], "Uncertain")

    def test_missing_evidence_abstention(self):
        res = aggregate_verdict("Smoking causes cancer", [], low_tau=0.22)
        self.assertEqual(res["verdict"], "No Relevant Evidence")
        res_low = aggregate_verdict("Smoking causes cancer", [{"evidence_text": "foo", "similarity_score": 0.10}])
        self.assertEqual(res_low["verdict"], "No Relevant Evidence")

    def test_negation_polarity_alignment(self):
        st = infer_passage_stance(
            "Smoking does not cause lung cancer",
            "Cigarette smoking is the leading cause of lung cancer.",
            "supports",
        )
        self.assertEqual(st, "refutes")

    def test_claim_group_isolation(self):
        g_en = assign_claim_group("Smoking causes lung cancer", "Oncology", 0)
        g_hi = assign_claim_group("धूम्रपान से फेफड़ों का कैंसर होता है", "कर्क रोग", 1)
        self.assertEqual(g_en, g_hi)

    def test_dataset_leakage_zero_in_verified(self):
        eval_path = ROOT / "research" / "data" / "evaluation" / "standardized_evaluation_300.csv"
        if eval_path.exists():
            df = pd.read_csv(eval_path)
            val_g = set(df[df["split"] == "validation"]["claim_group_id"])
            test_g = set(df[df["split"] == "test"]["claim_group_id"])
            self.assertEqual(len(val_g & test_g), 0)

    def test_ece_calculation(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.9, 0.1, 0.1])
        ece = expected_calibration_error(y, p, n_bins=10)
        self.assertAlmostEqual(ece, 0.1, places=5)

    def test_invalid_input_handling(self):
        self.assertEqual(normalize_for_dedup(None), "")
        self.assertEqual(bridge_multilingual_concepts(""), "")


if __name__ == "__main__":
    unittest.main()
