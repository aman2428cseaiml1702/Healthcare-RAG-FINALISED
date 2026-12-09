"""
Multilingual E5-Small Retrieval Module
======================================
Model: intfloat/multilingual-e5-small (384-D)
Follows model card requirements:
- 'passage: ' prefix for corpus evidence passages
- 'query: ' prefix for user claims
- Mean pooling + L2 normalization
- Caches corpus embeddings to disk to avoid recomputation
"""

from pathlib import Path
from typing import List
import faiss
import numpy as np


class MultilingualE5Retriever:
    def __init__(
        self,
        corpus_texts: List[str],
        cache_path: Path,
        model_id: str = "intfloat/multilingual-e5-small",
        local_files_only: bool = True,
        batch_size: int = 32,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_id, device=self.device, local_files_only=local_files_only)

        if cache_path.exists():
            self.corpus_embeddings = np.load(cache_path).astype(np.float32)
            if self.corpus_embeddings.shape[0] != len(corpus_texts):
                self.corpus_embeddings = self._encode_passages(corpus_texts, batch_size, cache_path)
        else:
            self.corpus_embeddings = self._encode_passages(corpus_texts, batch_size, cache_path)

        self.index = faiss.IndexFlatIP(self.corpus_embeddings.shape[1])
        self.index.add(self.corpus_embeddings)

    def _encode_passages(self, texts: List[str], batch_size: int, cache_path: Path) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        embs = self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
        return embs

    def encode_queries(self, queries: List[str], batch_size: int = 32) -> np.ndarray:
        prefixed = [f"query: {q}" for q in queries]
        return self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

    def search(self, query_emb: np.ndarray, k: int = 5):
        return self.index.search(query_emb.reshape(1, -1), k)
