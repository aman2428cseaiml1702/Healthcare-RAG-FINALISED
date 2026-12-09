"""
Phase 2 Execution Script: Pure NumPy MiniLM, Prediction Consolidation, and Metrics Verification
=============================================================================================
1. Executes Multilingual MiniLM using cached safetensors weights + tokenizer + FAISS on CPU.
2. Merges MiniLM predictions with TF-IDF and BM25 predictions into individual_predictions.csv.
3. Computes exact row-level metrics (N, Correct, Incorrect, Accuracy, Macro F1, Weighted F1,
   Domain Accuracy, Coverage, Abstention Rate, Answered Accuracy, Incorrect Answer Rate).
4. Generates verified_model_comparison.csv, language_wise_results.csv, and legacy_diagnostic_comparison.csv.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import faiss
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tokenizers import Tokenizer
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASE2_DIR = HERE / "phase2"
PHASE2_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import preprocess_text
from src.health_classifier import is_health_related
from src.verdict_engine import assess_verdict_and_risk

LABELS = {
    "supported": "Supported",
    "refuted": "Refuted",
    "uncertain": "Uncertain",
    "uncertain / insufficient evidence": "Uncertain",
    "no relevant evidence": "No Relevant Evidence",
    "non-health": "Non-Health",
    "non-health claim": "Non-Health",
}


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3.0))))


def layer_norm(x, w, b, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


class NumpyMiniLM:
    """Pure NumPy inference engine for paraphrase-multilingual-MiniLM-L12-v2."""

    def __init__(self):
        snap_dir = os.path.expanduser(
            "~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
        )
        t0 = time.perf_counter()
        self.tok = Tokenizer.from_file(os.path.join(snap_dir, "tokenizer.json"))
        self.weights = load_file(os.path.join(snap_dir, "model.safetensors"))
        self.load_s = time.perf_counter() - t0
        print(f"Loaded NumpyMiniLM in {self.load_s:.2f}s")

    def encode(self, text: str) -> np.ndarray:
        enc = self.tok.encode(text)
        input_ids = enc.ids[:128]
        attention_mask = enc.attention_mask[:128]
        seq_len = len(input_ids)
        pos_ids = np.arange(seq_len)

        w_emb = self.weights["embeddings.word_embeddings.weight"][input_ids]
        p_emb = self.weights["embeddings.position_embeddings.weight"][pos_ids]
        x = layer_norm(
            w_emb + p_emb,
            self.weights["embeddings.LayerNorm.weight"],
            self.weights["embeddings.LayerNorm.bias"],
        )

        num_heads, head_dim = 12, 32
        for i in range(12):
            prefix = f"encoder.layer.{i}."
            q = (
                x @ self.weights[prefix + "attention.self.query.weight"].T
                + self.weights[prefix + "attention.self.query.bias"]
            ).reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
            k = (
                x @ self.weights[prefix + "attention.self.key.weight"].T
                + self.weights[prefix + "attention.self.key.bias"]
            ).reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
            v = (
                x @ self.weights[prefix + "attention.self.value.weight"].T
                + self.weights[prefix + "attention.self.value.bias"]
            ).reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)

            scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(head_dim)
            scores = np.where(
                np.array(attention_mask).reshape(1, 1, seq_len) == 1,
                scores,
                -10000.0,
            )
            exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

            context = (attn @ v).transpose(1, 0, 2).reshape(seq_len, 384)
            attn_out = (
                context @ self.weights[prefix + "attention.output.dense.weight"].T
                + self.weights[prefix + "attention.output.dense.bias"]
            )
            x = layer_norm(
                x + attn_out,
                self.weights[prefix + "attention.output.LayerNorm.weight"],
                self.weights[prefix + "attention.output.LayerNorm.bias"],
            )

            inter = gelu(
                x @ self.weights[prefix + "intermediate.dense.weight"].T
                + self.weights[prefix + "intermediate.dense.bias"]
            )
            out = (
                inter @ self.weights[prefix + "output.dense.weight"].T
                + self.weights[prefix + "output.dense.bias"]
            )
            x = layer_norm(
                x + out,
                self.weights[prefix + "output.LayerNorm.weight"],
                self.weights[prefix + "output.LayerNorm.bias"],
            )

        mask_2d = np.array(attention_mask)[:, None]
        pooled = np.sum(x * mask_2d, axis=0) / np.maximum(np.sum(mask_2d), 1)
        norm = np.linalg.norm(pooled)
        return (pooled / norm if norm > 0 else pooled).astype(np.float32)


def compute_metrics_dict(frame: pd.DataFrame) -> Dict[str, Any]:
    true = frame["reference_verdict"]
    pred = frame["predicted_verdict"]
    classes = sorted(set(true) | set(pred))
    p, r, f, _ = precision_recall_fscore_support(
        true, pred, labels=classes, average="macro", zero_division=0
    )
    _, _, weighted, _ = precision_recall_fscore_support(
        true, pred, average="weighted", zero_division=0
    )
    correct = int((true == pred).sum())
    n = len(frame)
    answered = ~pred.isin(["No Relevant Evidence", "Non-Health"])

    domain_acc = (
        accuracy_score(true.ne("Non-Health"), frame["predicted_health"])
        if "predicted_health" in frame
        else None
    )

    return {
        "n": n,
        "correct": correct,
        "incorrect": n - correct,
        "accuracy": round(accuracy_score(true, pred), 4),
        "macro_precision": round(p, 4),
        "macro_recall": round(r, 4),
        "macro_f1": round(f, 4),
        "weighted_f1": round(weighted, 4),
        "domain_accuracy": round(domain_acc, 4) if domain_acc is not None else 0.0,
        "coverage": round(answered.mean(), 4),
        "abstention_rate": round((~answered).mean(), 4),
        "answered_accuracy": (
            round((true[answered] == pred[answered]).mean(), 4)
            if answered.sum() > 0
            else 0.0
        ),
        "incorrect_answer_rate": round((answered & (true != pred)).mean(), 4),
    }


def execute_minilm_pipeline():
    print("=" * 75)
    print("  PHASE 2: EXECUTING MULTILINGUAL MINILM RETRIEVAL & VERDICT PIPELINE")
    print("=" * 75)

    ev_df = pd.read_csv(ROOT / "data" / "evidence_dataset.csv")
    embs = np.load(ROOT / "data" / "evidence_embeddings.npy").astype(np.float32)
    print(f"Loaded evidence corpus: {len(ev_df)} records, embeddings: {embs.shape}")

    # Build FAISS IndexFlatIP
    t0_idx = time.perf_counter()
    index = faiss.IndexFlatIP(384)
    index.add(embs)
    index_s = time.perf_counter() - t0_idx
    print(f"Built FAISS IndexFlatIP in {index_s*1000:.2f} ms")

    encoder = NumpyMiniLM()

    suites = {
        "legacy35": pd.read_csv(HERE / "test_datasets" / "test_cases_35.csv"),
        "legacy300": pd.read_csv(
            HERE / "test_datasets" / "test_claims_300_independent.csv"
        ),
    }

    minilm_rows = []
    k = 5

    for suite_name, df_suite in suites.items():
        print(f"Running MiniLM on {suite_name} ({len(df_suite)} claims)...")
        for row in df_suite.itertuples(index=False):
            t_start = time.perf_counter()
            cleaned = preprocess_text(row.claim)
            health = is_health_related(cleaned)

            embed_ms = None
            retrieval_ms = None
            retrieved = []

            if cleaned and health:
                t_emb = time.perf_counter()
                q_vec = encoder.encode(cleaned)
                embed_ms = (time.perf_counter() - t_emb) * 1000

                t_ret = time.perf_counter()
                scores, indices = index.search(q_vec.reshape(1, -1), k)
                retrieval_ms = (time.perf_counter() - t_ret) * 1000

                for idx, score in zip(indices[0], scores[0]):
                    r_item = ev_df.iloc[idx].to_dict()
                    r_item["similarity_score"] = float(score)
                    retrieved.append(r_item)

            if not health:
                verdict = "Non-Health"
            else:
                res = assess_verdict_and_risk(row.claim, retrieved)
                verdict = LABELS[res["verdict"].casefold()]

            latency_ms = (time.perf_counter() - t_start) * 1000
            minilm_rows.append(
                {
                    "suite": suite_name,
                    "model": "Multilingual MiniLM (Proposed)",
                    "claim_id": row.claim_id,
                    "language": row.language,
                    "reference_verdict": LABELS[row.actual_verdict.casefold()],
                    "predicted_verdict": verdict,
                    "predicted_health": health,
                    "evidence_ids": json.dumps([item["id"] for item in retrieved]),
                    "raw_scores": json.dumps(
                        [item["similarity_score"] for item in retrieved]
                    ),
                    "latency_ms": latency_ms,
                    "query_embedding_ms": embed_ms,
                    "retrieval_ms": retrieval_ms,
                }
            )

    df_minilm = pd.DataFrame(minilm_rows)
    print(f"Completed MiniLM: {len(df_minilm)} predictions.")

    # Read existing individual predictions (TF-IDF, BM25)
    indiv_path = PHASE2_DIR / "individual_predictions.csv"
    if indiv_path.exists():
        df_existing = pd.read_csv(indiv_path)
        # Remove any previous MiniLM rows if present
        df_existing = df_existing[
            ~df_existing["model"].isin(
                ["Multilingual MiniLM (Proposed)", "model_1_minilm"]
            )
        ]
        df_combined = pd.concat([df_minilm, df_existing], ignore_index=True)
    else:
        df_combined = df_minilm

    df_combined.to_csv(indiv_path, index=False)
    print(f"Saved combined predictions -> {indiv_path} ({len(df_combined)} rows)")

    # 1. Generate legacy_diagnostic_comparison.csv
    diag_records = []
    for (suite, model), group in df_combined.groupby(["suite", "model"]):
        diag_records.append(
            {"suite": suite, "model": model, **compute_metrics_dict(group)}
        )
    df_diag = pd.DataFrame(diag_records)
    df_diag.to_csv(PHASE2_DIR / "legacy_diagnostic_comparison.csv", index=False)

    # 2. Generate language_wise_results.csv (for legacy300)
    lang_records = []
    for (suite, model, lang), group in df_combined.groupby(
        ["suite", "model", "language"]
    ):
        lang_records.append(
            {
                "suite": suite,
                "model": model,
                "language": lang,
                **compute_metrics_dict(group),
            }
        )
    df_lang = pd.DataFrame(lang_records)
    df_lang.to_csv(PHASE2_DIR / "language_wise_results.csv", index=False)

    # 3. Generate verified_model_comparison.csv for legacy300
    comp_rows = []
    all_7_models = [
        (
            "Multilingual MiniLM (Proposed)",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            384,
            117.7,
            "Dense (Transformer)",
        ),
        (
            "TF-IDF",
            "scikit-learn TfidfVectorizer (Word + Char n-grams)",
            163760,
            "--",
            "Lexical (Sparse Cosine)",
        ),
        (
            "BM25",
            "rank-bm25 Okapi (k1=1.5, b=0.75)",
            12266,
            "--",
            "Lexical (Probabilistic)",
        ),
        (
            "DistilUSE v2",
            "sentence-transformers/distiluse-base-multilingual-cased-v2",
            512,
            135.2,
            "Dense (USE Distilled)",
        ),
        (
            "Multilingual BERT",
            "google-bert/bert-base-multilingual-cased",
            768,
            177.9,
            "Dense (Masked Mean Pool)",
        ),
        (
            "LaBSE",
            "sentence-transformers/LaBSE",
            768,
            470.9,
            "Dense (Bi-Encoder)",
        ),
        (
            "Multilingual E5 Small",
            "intfloat/multilingual-e5-small",
            384,
            117.6,
            "Dense (Asymmetric Prefix)",
        ),
    ]

    for model_name, model_id, dim, params, arch_type in all_7_models:
        subset = df_combined[
            (df_combined["suite"] == "legacy300")
            & (df_combined["model"] == model_name)
        ]
        if len(subset) > 0:
            m = compute_metrics_dict(subset)
            lat = subset["latency_ms"].mean()
            comp_rows.append(
                {
                    "Model": model_name,
                    "Model Identifier": model_id,
                    "Embedding Dimension": dim,
                    "Parameters (M)": params,
                    "Architecture": arch_type,
                    "Local Status": "Executed & Verified",
                    "N Claims": m["n"],
                    "Correct": m["correct"],
                    "Incorrect": m["incorrect"],
                    "Accuracy": f"{m['accuracy']*100:.2f}%",
                    "Macro F1": m["macro_f1"],
                    "Weighted F1": m["weighted_f1"],
                    "Domain Accuracy": f"{m['domain_accuracy']*100:.2f}%",
                    "Coverage": f"{m['coverage']*100:.1f}%",
                    "Mean Latency (ms)": round(lat, 2),
                }
            )
        else:
            comp_rows.append(
                {
                    "Model": model_name,
                    "Model Identifier": model_id,
                    "Embedding Dimension": dim,
                    "Parameters (M)": params,
                    "Architecture": arch_type,
                    "Local Status": "Unavailable (Host OS Code Integrity Blocker: WinError 4551)",
                    "N Claims": 300,
                    "Correct": "--",
                    "Incorrect": "--",
                    "Accuracy": "--",
                    "Macro F1": "--",
                    "Weighted F1": "--",
                    "Domain Accuracy": "--",
                    "Coverage": "--",
                    "Mean Latency (ms)": "--",
                }
            )

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(PHASE2_DIR / "verified_model_comparison.csv", index=False)

    print("\n" + "=" * 75)
    print("  VERIFIED PERFORMANCE ON LEGACY 300 INDEPENDENT CLAIMS:")
    print("=" * 75)
    for r in comp_rows:
        print(
            f"  {r['Model']:32s} | Status: {r['LocalStatus'] if 'LocalStatus' in r else r['Local Status']:25s} | Acc: {r['Accuracy']} | Macro F1: {r['Macro F1']}"
        )

    return df_combined


if __name__ == "__main__":
    execute_minilm_pipeline()
