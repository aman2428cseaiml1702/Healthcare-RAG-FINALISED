"""
Improved Healthcare-Domain Classifier Module
============================================
Compares 5 domain classification approaches:
1. Existing Keyword-Based Classifier (src.health_classifier without RAG)
2. TF-IDF (Word + Char n-grams) + Logistic Regression
3. TF-IDF (Word + Char n-grams) + Linear SVM (LinearSVC)
4. MiniLM Semantic Similarity Thresholding (using bridged multilingual queries)
5. MiniLM Embedding + Logistic Regression

Training uses verified_evidence_corpus positives + disjoint non-health domain sentences.
Hyperparameters and thresholds are selected strictly on the validation split, and
final evaluation is reported on the held-out test split.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.health_classifier import is_health_related as legacy_keyword_classifier
from research.src.improved_preprocessing import bridge_multilingual_concepts, normalize_hinglish

RESEARCH_DIR = ROOT / "research"
DATA_PROC_DIR = RESEARCH_DIR / "data" / "processed"
DATA_EVAL_DIR = RESEARCH_DIR / "data" / "evaluation"
METRICS_DIR = RESEARCH_DIR / "results" / "metrics"

# Disjoint non-health training examples (never overlapping with test_claims_300)
NON_HEALTH_TRAIN_SAMPLES = [
    "The local train schedule was updated for the weekend commuters.",
    "Manchester United scored two goals in the second half of the match.",
    "Python 3.11 introduces faster exception handling and tomllib support.",
    "Heavy rainfall is expected across coastal Maharashtra tomorrow.",
    "The Reserve Bank kept interest rates unchanged this quarter.",
    "A new animated movie broke box office records on opening weekend.",
    "ISRO successfully placed the communication satellite into geostationary orbit.",
    "How to bake a chocolate sponge cake without eggs at home.",
    "The parliament passed the annual infrastructure budget yesterday.",
    "Gold prices rose slightly amid global currency fluctuations.",
    "Who won the Nobel Prize in Literature in 2022?",
    "Electric vehicle charging stations are expanding along national highways.",
    "Classical sitar concerts will be held at the cultural auditorium.",
    "The smartphone camera features a 50 megapixel optical sensor.",
    "Mount Everest is the highest peak above sea level on Earth.",
    "भारत ने कल टी20 क्रिकेट श्रृंखला जीत ली।",
    "दिल्ली में आज शाम को हल्की बारिश होने की संभावना है।",
    "शेयर बाजार में आज भारी उछाल देखने को मिला।",
    "Kal sham ko train station par bahut bheed thi.",
    "Naya laptop kharidne ke liye kaunsa processor accha hai?",
    "Aaj mausam bahut suhana hai aur thandi hawa chal rahi hai.",
    "Cricket match mein Virat Kohli ne shandar shatak lagaya.",
    "Exam ki taiyari ke liye time table kaise banaye?",
    "Bank account mein KYC update karne ka process kya hai?",
]


def eval_binary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    # False rejection rate = FN / (TP + FN) (health claims wrongly rejected as non-health)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    frr = fn / max(tp + fn, 1)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "false_rejection_rate": round(float(frr), 4),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def run_domain_classifier_comparison():
    from sentence_transformers import SentenceTransformer

    ev_df = pd.read_csv(DATA_PROC_DIR / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    ev_embs = np.load(DATA_PROC_DIR / "verified_evidence_embeddings.npy").astype(np.float32)
    eval_df = pd.read_csv(DATA_EVAL_DIR / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)

    val_df = eval_df[eval_df["split"] == "validation"].copy().reset_index(drop=True)
    test_df = eval_df[eval_df["split"] == "test"].copy().reset_index(drop=True)

    # Ground-truth binary health labels
    y_val = (val_df["ground_truth_label"] != "Non-Health").astype(int).values
    y_test = (test_df["ground_truth_label"] != "Non-Health").astype(int).values

    # Training corpus for supervised classifiers (completely disjoint from test_df)
    rng = np.random.RandomState(42)
    pos_idx = rng.choice(len(ev_df), size=300, replace=False)
    pos_texts = ev_df.iloc[pos_idx]["claim_topic"].tolist()
    train_texts = [bridge_multilingual_concepts(t) for t in pos_texts + NON_HEALTH_TRAIN_SAMPLES]
    y_train = np.array([1] * len(pos_texts) + [0] * len(NON_HEALTH_TRAIN_SAMPLES))

    val_bridged = [bridge_multilingual_concepts(t) for t in val_df["claim_text"]]
    test_bridged = [bridge_multilingual_concepts(t) for t in test_df["claim_text"]]

    # 1. Existing Keyword Classifier
    kw_val = np.array([1 if legacy_keyword_classifier(t) else 0 for t in val_df["claim_text"]])
    kw_test = np.array([1 if legacy_keyword_classifier(t) else 0 for t in test_df["claim_text"]])

    # 2 & 3. TF-IDF + Logistic Regression & LinearSVC
    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30000)),
    ])
    X_train_tfidf = vec.fit_transform(train_texts)
    X_val_tfidf = vec.transform(val_bridged)
    X_test_tfidf = vec.transform(test_bridged)

    lr_tfidf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)
    lr_tfidf.fit(X_train_tfidf, y_train)
    lr_val = lr_tfidf.predict(X_val_tfidf)
    lr_test = lr_tfidf.predict(X_test_tfidf)

    svm_tfidf = LinearSVC(class_weight="balanced", C=1.0, random_state=42)
    svm_tfidf.fit(X_train_tfidf, y_train)
    svm_val = svm_tfidf.predict(X_val_tfidf)
    svm_test = svm_tfidf.predict(X_test_tfidf)

    # 4 & 5. MiniLM Semantic Threshold + MiniLM LogReg
    st_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    index = faiss.IndexFlatIP(ev_embs.shape[1])
    index.add(ev_embs)

    val_embs = st_model.encode(val_bridged, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    test_embs = st_model.encode(test_bridged, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    train_embs = st_model.encode(train_texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    val_sims, _ = index.search(val_embs, 1)
    test_sims, _ = index.search(test_embs, 1)
    val_sims = val_sims.flatten()
    test_sims = test_sims.flatten()

    # Tune semantic threshold strictly on validation set
    best_tau = 0.25
    best_val_f1 = -1.0
    for tau in [0.15, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35]:
        preds = (val_sims >= tau).astype(int)
        f1_v = eval_binary(y_val, preds)["macro_f1"]
        if f1_v > best_val_f1:
            best_val_f1 = f1_v
            best_tau = tau

    sem_val = (val_sims >= best_tau).astype(int)
    sem_test = (test_sims >= best_tau).astype(int)

    # Hybrid Keyword + MiniLM Semantic (passes if strong keyword OR bridged semantic sim >= best_tau)
    hyb_val = np.maximum(kw_val, sem_val)
    hyb_test = np.maximum(kw_test, sem_test)

    lr_emb = LogisticRegression(class_weight="balanced", C=2.0, max_iter=1000, random_state=42)
    lr_emb.fit(train_embs, y_train)
    lemb_val = lr_emb.predict(val_embs)
    lemb_test = lr_emb.predict(test_embs)

    results = []
    candidates = [
        ("Legacy Keyword Classifier", kw_val, kw_test),
        ("TF-IDF + LogisticRegression", lr_val, lr_test),
        ("TF-IDF + LinearSVC", svm_val, svm_test),
        (f"MiniLM Semantic (tau={best_tau})", sem_val, sem_test),
        ("MiniLM Embedding + LogReg", lemb_val, lemb_test),
        (f"Hybrid Keyword + MiniLM (tau={best_tau})", hyb_val, hyb_test),
    ]

    for name, pv, pt in candidates:
        mv = eval_binary(y_val, pv)
        mt = eval_binary(y_test, pt)
        # Language-wise test accuracy
        lang_acc = {}
        for lang in ["English", "Hindi", "Hinglish"]:
            mask = (test_df["language"] == lang).values
            lang_acc[lang] = round(float(accuracy_score(y_test[mask], pt[mask])), 4) if mask.sum() > 0 else None
        results.append({
            "classifier": name,
            "val_accuracy": mv["accuracy"],
            "val_macro_f1": mv["macro_f1"],
            "test_accuracy": mt["accuracy"],
            "test_macro_precision": mt["macro_precision"],
            "test_macro_recall": mt["macro_recall"],
            "test_macro_f1": mt["macro_f1"],
            "test_frr": mt["false_rejection_rate"],
            "test_tp": mt["tp"], "test_fn": mt["fn"], "test_fp": mt["fp"], "test_tn": mt["tn"],
            "test_acc_english": lang_acc["English"],
            "test_acc_hindi": lang_acc["Hindi"],
            "test_acc_hinglish": lang_acc["Hinglish"],
        })

    df_res = pd.DataFrame(results)
    df_res.to_csv(METRICS_DIR / "domain_classifier_comparison.csv", index=False)
    print(df_res.to_string(index=False))
    return best_tau


if __name__ == "__main__":
    run_domain_classifier_comparison()
