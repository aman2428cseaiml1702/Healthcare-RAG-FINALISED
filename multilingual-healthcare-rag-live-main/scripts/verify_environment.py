"""
Environment Verification and MiniLM Numerical Equivalence Script
================================================================
1. Checks Python, OS, CPU/GPU, and installed library versions.
2. Checks whether PyTorch DLLs load or are blocked by OS Application Control.
3. Verifies numerical equivalence between the pure-NumPy MiniLM engine
   (with token_type_embeddings) and the official SentenceTransformer
   precomputed embeddings in data/evidence_embeddings.npy.
"""

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "research" / "results" / "logs" / "environment_verification.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def check_library(name: str):
    if name in ("torch", "sentence_transformers"):
        import subprocess
        try:
            res = subprocess.run(
                [sys.executable, "-c", f"import {name}; print(getattr({name}, '__version__', 'unknown'))"],
                capture_output=True, text=True, timeout=6
            )
            if res.returncode == 0:
                return {"available": True, "version": res.stdout.strip(), "error": None}
            err_lines = [l for l in res.stderr.strip().splitlines() if l.strip()]
            return {"available": False, "version": None, "error": err_lines[-1] if err_lines else "Import failed"}
        except Exception as exc:
            return {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"}
    try:
        mod = __import__(name)
        return {"available": True, "version": getattr(mod, "__version__", "unknown"), "error": None}
    except Exception as exc:
        return {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"}


def verify_minilm_equivalence():
    from tokenizers import Tokenizer
    from safetensors.numpy import load_file

    snap_dir = Path(os.path.expanduser(
        "~/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    ))
    if not snap_dir.exists():
        return {"verified": False, "reason": "Cached MiniLM snapshot not found"}

    tok = Tokenizer.from_file(str(snap_dir / "tokenizer.json"))
    weights = load_file(str(snap_dir / "model.safetensors"))

    def gelu(x):
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3.0))))

    def layer_norm(x, w, b, eps=1e-5):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + eps) * w + b

    def encode_text(text: str) -> np.ndarray:
        enc = tok.encode(text)
        input_ids = enc.ids[:128]
        attention_mask = enc.attention_mask[:128]
        seq_len = len(input_ids)
        pos_ids = np.arange(seq_len)
        tt_ids = np.zeros(seq_len, dtype=np.int64)
        x = layer_norm(
            weights["embeddings.word_embeddings.weight"][input_ids]
            + weights["embeddings.position_embeddings.weight"][pos_ids]
            + weights["embeddings.token_type_embeddings.weight"][tt_ids],
            weights["embeddings.LayerNorm.weight"],
            weights["embeddings.LayerNorm.bias"],
        )
        num_heads, head_dim = 12, 32
        for i in range(12):
            p = f"encoder.layer.{i}."
            q = (x @ weights[p + "attention.self.query.weight"].T + weights[p + "attention.self.query.bias"]).reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
            k = (x @ weights[p + "attention.self.key.weight"].T + weights[p + "attention.self.key.bias"]).reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
            v = (x @ weights[p + "attention.self.value.weight"].T + weights[p + "attention.self.value.bias"]).reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(head_dim)
            scores = np.where(np.array(attention_mask).reshape(1, 1, seq_len) == 1, scores, -10000.0)
            exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
            context = (attn @ v).transpose(1, 0, 2).reshape(seq_len, 384)
            attn_out = context @ weights[p + "attention.output.dense.weight"].T + weights[p + "attention.output.dense.bias"]
            x = layer_norm(x + attn_out, weights[p + "attention.output.LayerNorm.weight"], weights[p + "attention.output.LayerNorm.bias"])
            inter = gelu(x @ weights[p + "intermediate.dense.weight"].T + weights[p + "intermediate.dense.bias"])
            out = inter @ weights[p + "output.dense.weight"].T + weights[p + "output.dense.bias"]
            x = layer_norm(x + out, weights[p + "output.LayerNorm.weight"], weights[p + "output.LayerNorm.bias"])
        mask_2d = np.array(attention_mask)[:, None]
        pooled = np.sum(x * mask_2d, axis=0) / np.maximum(np.sum(mask_2d), 1)
        return (pooled / np.linalg.norm(pooled)).astype(np.float32)

    ev = pd.read_csv(ROOT / "data" / "evidence_dataset.csv")
    embs = np.load(ROOT / "data" / "evidence_embeddings.npy").astype(np.float32)
    cosines = []
    for idx in range(20):
        vec = encode_text(str(ev.iloc[idx]["evidence_text"]))
        cosines.append(float(np.dot(vec, embs[idx])))

    return {
        "verified": True,
        "samples_checked": len(cosines),
        "min_cosine": round(min(cosines), 6),
        "mean_cosine": round(float(np.mean(cosines)), 6),
        "max_cosine": round(max(cosines), 6),
        "all_above_0_99999": all(c >= 0.99999 for c in cosines),
    }


def main():
    libs = [
        "numpy", "pandas", "scipy", "sklearn", "faiss", "rank_bm25",
        "matplotlib", "seaborn", "yaml", "psutil", "transformers",
        "tokenizers", "safetensors", "torch", "sentence_transformers",
    ]
    report = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "libraries": {lib: check_library(lib) for lib in libs},
        "minilm_equivalence": verify_minilm_equivalence(),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
