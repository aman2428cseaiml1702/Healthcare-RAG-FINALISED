# evaluate_metrics.py
"""Utility script to evaluate language detection and health‑claim classification.

It computes **accuracy** for language detection and **accuracy, precision, recall, F1‑score**
for the binary health‑claim classifier.

Place this file under the project's ``scripts`` folder and run it from the repository root:

```bash
python scripts/evaluate_metrics.py
```
"""

import csv
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ---------------------------------------------------------------------
# 1️⃣ Load the test set (CSV with columns: id, text, true_lang, true_health)
# ---------------------------------------------------------------------
TEST_CSV = Path(__file__).parent.parent / "test_cases.csv"  # adjust as needed

def load_test_set() -> List[Tuple[str, str, int, int]]:
    """Return a list of (id, text, true_lang_index, true_health_bool)."""
    lang_map = {"hindi": 0, "hinglish": 1, "english": 2}
    data = []
    with open(TEST_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            txt = row["text"]
            true_lang = lang_map[row["true_lang"].lower()]
            true_health = int(row["true_health"])
            data.append((row["id"], txt, true_lang, true_health))
    return data

# ---------------------------------------------------------------------
# 2️⃣ Import project modules (adjust PYTHONPATH if needed)
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.language_detector import detect_language
from src.health_classifier import is_health_related, HealthcareRAGEngine

# ---------------------------------------------------------------------
# 3️⃣ Initialise the (optional) RAG engine – heavy once only
# ---------------------------------------------------------------------
rag_engine = None  # Skip RAG engine for quick evaluation (no local dataset)

# ---------------------------------------------------------------------
# 4️⃣ Run predictions over the whole test set
# ---------------------------------------------------------------------
MAX_TEXT_LEN = 500  # truncate inputs to 500 characters to avoid overly long texts

def run_predictions(test_set):
    lang_preds = []
    health_preds = []
    for _id, txt, _, _ in test_set:
        txt_trunc = txt[:MAX_TEXT_LEN]
        lang_preds.append(detect_language(txt_trunc))
        health_preds.append(is_health_related(txt_trunc, rag_engine=rag_engine))
    return np.array(lang_preds), np.array(health_preds)

# ---------------------------------------------------------------------
# 5️⃣ Encode language strings to the same numeric scheme as the ground truth
# ---------------------------------------------------------------------
def encode_lang(preds: np.ndarray) -> np.ndarray:
    mapping = {"Hindi": 0, "Hinglish": 1, "English": 2}
    return np.vectorize(mapping.get)(preds)

# ---------------------------------------------------------------------
# 6️⃣ Compute and print metrics
# ---------------------------------------------------------------------
def compute_metrics(true_lang, pred_lang, true_health, pred_health):
    # Language detection
    acc_lang = accuracy_score(true_lang, pred_lang)
    print("\n=== Language Detection ===")
    print(f"Accuracy: {acc_lang:.4f}")

    # Health‑claim classification (binary)
    acc_health = accuracy_score(true_health, pred_health)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_health, pred_health, average="binary", zero_division=0
    )
    print("\n=== Health‑Claim Classification ===")
    print(f"Accuracy : {acc_health:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1‑Score : {f1:.4f}")

if __name__ == "__main__":
    test_set = load_test_set()
    true_lang = np.array([t[2] for t in test_set])
    true_health = np.array([t[3] for t in test_set])
    pred_lang_str, pred_health = run_predictions(test_set)
    pred_lang = encode_lang(pred_lang_str)
    compute_metrics(true_lang, pred_lang, true_health, pred_health)
