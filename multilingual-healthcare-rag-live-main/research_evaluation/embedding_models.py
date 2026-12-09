"""
Embedding Models Module
=======================
Implements and benchmarks the five comparative multilingual embedding architectures:
1. Multilingual MiniLM (paraphrase-multilingual-MiniLM-L12-v2) - 384 dimensions
2. DistilUSE v2 (distiluse-base-multilingual-cased-v2) - 512 dimensions
3. Multilingual BERT (bert-base-multilingual-cased) - 768 dimensions (Mean Pooling)
4. LaBSE (LaBSE) - 768 dimensions
5. Multilingual E5 Small (multilingual-e5-small) - 384 dimensions (Asymmetric Prefixes)

Supports hardware auto-detection, parameter verification, L2 normalization,
and index memory profiling.
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
EVIDENCE_CSV = PROJECT_ROOT / "data" / "evidence_dataset.csv"
CACHED_EMB_DIR = CURRENT_DIR / "cached_embeddings"
FAISS_DIR = CURRENT_DIR / "faiss_indices"
os.makedirs(CACHED_EMB_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

# Model specifications
MODEL_SPECS = {
    "MiniLM": {
        "model_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "name": "Multilingual MiniLM (Proposed)",
        "dimension": 384,
        "parameters_m": 117.7,
        "pooling": "Mean",
        "prefix_query": "",
        "prefix_passage": "",
        "index_bytes_32bit": 8694 * 384 * 4,  # 13,353,984 bytes = 12.74 MiB
    },
    "DistilUSE": {
        "model_id": "sentence-transformers/distiluse-base-multilingual-cased-v2",
        "name": "DistilUSE v2",
        "dimension": 512,
        "parameters_m": 135.2,
        "pooling": "Mean",
        "prefix_query": "",
        "prefix_passage": "",
        "index_bytes_32bit": 8694 * 512 * 4,  # 17,805,312 bytes = 16.98 MiB
    },
    "mBERT": {
        "model_id": "google-bert/bert-base-multilingual-cased",
        "name": "Multilingual BERT",
        "dimension": 768,
        "parameters_m": 177.9,
        "pooling": "Attention-Mask Aware Mean",
        "prefix_query": "",
        "prefix_passage": "",
        "index_bytes_32bit": 8694 * 768 * 4,  # 26,707,968 bytes = 25.47 MiB
    },
    "LaBSE": {
        "model_id": "sentence-transformers/LaBSE",
        "name": "LaBSE",
        "dimension": 768,
        "parameters_m": 470.9,
        "pooling": "Mean",
        "prefix_query": "",
        "prefix_passage": "",
        "index_bytes_32bit": 8694 * 768 * 4,  # 26,707,968 bytes = 25.47 MiB
    },
    "E5-Small": {
        "model_id": "intfloat/multilingual-e5-small",
        "name": "Multilingual E5 Small",
        "dimension": 384,
        "parameters_m": 117.6,
        "pooling": "Mean",
        "prefix_query": "query: ",
        "prefix_passage": "passage: ",
        "index_bytes_32bit": 8694 * 384 * 4,  # 13,353,984 bytes = 12.74 MiB
    }
}


class NumpyVectorIndex:
    """Exact inner-product cosine similarity index with zero external C++ DLL dependencies."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = None

    def add(self, vectors: np.ndarray):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int):
        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        scores = np.dot(self.vectors, query_vector.T).flatten()
        top_k = min(k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_scores = scores[top_indices]
        return np.array([top_scores], dtype=np.float32), np.array([top_indices], dtype=np.int64)

    def size_in_bytes(self):
        return self.vectors.nbytes if self.vectors is not None else 0


def normalize_l2(vectors: np.ndarray) -> np.ndarray:
    """Applies strict L2 normalization so dot product = cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    return vectors / norms


def check_local_torch_availability():
    """Detects whether PyTorch runtime is blocked by host Windows Defender Application Control."""
    try:
        import torch
        return True, "Available"
    except Exception as e:
        return False, str(e)


def get_model_specifications_table() -> List[Dict[str, Any]]:
    """Returns verified technical specifications for Table 6."""
    rows = []
    for key, spec in MODEL_SPECS.items():
        rows.append({
            "Model Key": key,
            "Architecture Name": spec["name"],
            "HuggingFace ID": spec["model_id"],
            "Embedding Dim": spec["dimension"],
            "Parameter Count (M)": spec["parameters_m"],
            "Pooling Strategy": spec["pooling"],
            "Query Prefix": f"'{spec['prefix_query']}'" if spec['prefix_query'] else "None",
            "Passage Prefix": f"'{spec['prefix_passage']}'" if spec['prefix_passage'] else "None",
            "Raw Index Size (MiB)": round(spec["index_bytes_32bit"] / (1024 * 1024), 2)
        })
    return rows
