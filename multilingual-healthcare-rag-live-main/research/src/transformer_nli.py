"""
Transformer-Based Multilingual NLI Stance Verification Module
===========================================================
Primary Model: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
- Explicitly inspects model.config.id2label instead of assuming label indices.
- Supports batched CPU/GPU inference, long-evidence chunking, evidence-level
  probabilities, multi-evidence aggregation, conflict detection, and abstention.
"""

from typing import Dict, List, Optional
import numpy as np


def map_id2label_to_canonical(id2label: Dict[int, str]) -> Dict[str, int]:
    """
    Explicitly verifies and maps HuggingFace id2label configuration to canonical NLI indices:
    entailment -> Supported, contradiction -> Refuted, neutral -> Uncertain.
    """
    mapping = {}
    for idx, name in id2label.items():
        low = str(name).strip().lower()
        if "entail" in low or "support" in low:
            mapping["entailment"] = int(idx)
        elif "contradict" in low or "refut" in low:
            mapping["contradiction"] = int(idx)
        elif "neutral" in low or "uncertain" in low:
            mapping["neutral"] = int(idx)
    if len(mapping) != 3:
        raise ValueError(f"Incomplete NLI label mapping from id2label={id2label}: {mapping}")
    return mapping


def chunk_evidence(text: str, max_words: int = 180, stride: int = 140) -> List[str]:
    """Splits long evidence passages into overlapping chunks for NLI truncation safety."""
    words = str(text).split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else [""]
    chunks = []
    for start in range(0, len(words), stride):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


def aggregate_nli_evidence(
    evidence_probs: List[Dict[str, float]],
    retrieval_scores: Optional[List[float]] = None,
    conf_threshold: float = 0.45,
    conflict_threshold: float = 0.35,
) -> Dict:
    """
    Aggregates evidence-level NLI probabilities across retrieved passages:
    - Computes retrieval-weighted average of entailment, contradiction, neutral.
    - Detects conflict if both entailment and contradiction >= conflict_threshold.
    - Abstains ('No Relevant Evidence') if max retrieval score < 0.22.
    """
    if not evidence_probs:
        return {"verdict": "No Relevant Evidence", "confidence": 0.0, "conflict": False}

    if retrieval_scores is not None and max(retrieval_scores) < 0.22:
        return {"verdict": "No Relevant Evidence", "confidence": float(max(retrieval_scores)), "conflict": False}

    weights = np.array(retrieval_scores if retrieval_scores is not None else [1.0] * len(evidence_probs), dtype=np.float64)
    weights = np.maximum(weights, 0.0)
    if weights.sum() == 0:
        weights = np.ones(len(evidence_probs), dtype=np.float64)
    weights = weights / weights.sum()

    p_ent = float(sum(w * p["entailment"] for w, p in zip(weights, evidence_probs)))
    p_con = float(sum(w * p["contradiction"] for w, p in zip(weights, evidence_probs)))
    p_neu = float(sum(w * p["neutral"] for w, p in zip(weights, evidence_probs)))

    has_conflict = (p_ent >= conflict_threshold) and (p_con >= conflict_threshold)
    if has_conflict:
        return {"verdict": "Uncertain", "confidence": max(p_ent, p_con), "conflict": True,
                "probs": {"entailment": p_ent, "contradiction": p_con, "neutral": p_neu}}

    max_p = max(p_ent, p_con, p_neu)
    if p_ent == max_p and p_ent >= conf_threshold:
        verdict = "Supported"
    elif p_con == max_p and p_con >= conf_threshold:
        verdict = "Refuted"
    else:
        verdict = "Uncertain"

    return {
        "verdict": verdict,
        "confidence": round(max_p, 4),
        "conflict": False,
        "probs": {"entailment": round(p_ent, 4), "contradiction": round(p_con, 4), "neutral": round(p_neu, 4)},
    }


class MultilingualTransformerNLI:
    """Wrapper for MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (requires local cache or network)."""

    def __init__(self, model_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", device: Optional[str] = None, local_files_only: bool = True):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, local_files_only=local_files_only).to(self.device).eval()
        self.label_map = map_id2label_to_canonical(self.model.config.id2label)
        self.torch = torch

    def predict_batch(self, premises: List[str], hypotheses: List[str], batch_size: int = 8) -> List[Dict[str, float]]:
        if not premises:
            return []
        # Sort by combined length to minimize padding overhead on CPU without altering outputs
        indexed = sorted(enumerate(zip(premises, hypotheses)), key=lambda x: len(x[1][0]) + len(x[1][1]))
        out = [None] * len(premises)
        with self.torch.inference_mode():
            for i in range(0, len(indexed), batch_size):
                chunk = indexed[i : i + batch_size]
                enc = self.tokenizer(
                    [c[1][0] for c in chunk],
                    [c[1][1] for c in chunk],
                    padding=True, truncation=True, max_length=192, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs = self.torch.softmax(logits, dim=-1).cpu().numpy()
                for (orig_idx, _), row in zip(chunk, probs):
                    out[orig_idx] = {
                        "entailment": float(row[self.label_map["entailment"]]),
                        "contradiction": float(row[self.label_map["contradiction"]]),
                        "neutral": float(row[self.label_map["neutral"]]),
                    }
        return out
