"""
Train 768-D Medical Stance Head over Frozen mDeBERTa-v3 Hidden States
=====================================================================
Extracts final-layer [CLS] hidden states (768-D) + 3 NLI logits + negation features
from MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (zero transformer backprop) on:
  - HealthVer Train (balanced 1,500 pairs: 500 Supports, 500 Refutes, 500 Neutral)
  - NLI4CT Train (balanced 600 pairs: 300 Entailment->Supported, 300 Contradiction->Refuted)
Fits a regularized MLP / LogisticRegression head, evaluates on HealthVer Dev (N=300)
and our Validation Gold Evidence (N=146), and saves the best medical stance head.
"""

import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.transformer_nli import map_id2label_to_canonical
from research.src.diagnose_and_fix_stance import extract_stance_features, question_to_declarative

DATA_EVAL = ROOT / "research" / "data" / "evaluation"
UP_V3 = ROOT / "research" / "data" / "uploaded_v3"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def extract_cls_and_logits(model, tokenizer, label_map: Dict[str, int], premises: List[str], hypotheses: List[str], batch_size: int = 16, max_length: int = 160) -> np.ndarray:
    indexed = sorted(enumerate(zip(premises, hypotheses)), key=lambda x: len(x[1][0]) + len(x[1][1]))
    feats = [None] * len(premises)
    with torch.inference_mode():
        for i in range(0, len(indexed), batch_size):
            chunk = indexed[i : i + batch_size]
            enc = tokenizer(
                [c[1][0] for c in chunk],
                [c[1][1] for c in chunk],
                padding=True, truncation=True, max_length=max_length, return_tensors="pt",
            )
            out = model(**enc, output_hidden_states=True)
            cls_vecs = out.hidden_states[-1][:, 0, :].cpu().numpy()  # (B, 768)
            probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
            for j, (orig_idx, (prem, hyp)) in enumerate(chunk):
                pr = {
                    "entailment": float(probs[j, label_map["entailment"]]),
                    "neutral": float(probs[j, label_map["neutral"]]),
                    "contradiction": float(probs[j, label_map["contradiction"]]),
                }
                extra = np.array(extract_stance_features(pr, hyp, prem), dtype=np.float32)
                feats[orig_idx] = np.concatenate([cls_vecs[j].astype(np.float32), extra])
    return np.vstack(feats)


def load_nli4ct_train(limit: int = 600) -> pd.DataFrame:
    nli_dir = UP_V3 / "NLI4CT"
    ct_dir = nli_dir / "CT json"
    raw = json.loads((nli_dir / "train.json").read_text(encoding="utf-8"))
    rows = []
    for k, item in raw.items():
        ct_path = ct_dir / f"{item['Primary_id']}.json"
        if not ct_path.exists():
            continue
        ct = json.loads(ct_path.read_text(encoding="utf-8"))
        sec = ct.get(item["Section_id"], [])
        if isinstance(sec, list):
            ev = " ".join(str(x) for x in sec[:8])
        else:
            ev = str(sec)
        lbl = "Supported" if item["Label"] == "Entailment" else "Refuted"
        rows.append({"claim": item["Statement"], "evidence": ev[:900], "gt": lbl})
        if len(rows) >= limit:
            break
    return pd.DataFrame(rows)


def eval_m(yt: List[str], yp: List[str]) -> Dict:
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    return {"n": len(yt), "accuracy": round(float(acc), 4), "balanced_accuracy": round(float(bal), 4), "macro_f1": round(float(mf1), 4)}


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(model_id, local_files_only=True).eval()
    lmap = map_id2label_to_canonical(mod.config.id2label)

    # 1. Balanced HealthVer Train (600) + NLI4CT Train (150)
    hv_tr = pd.read_csv(UP_V3 / "HealthVer" / "data" / "healthver_train.csv", dtype=str, keep_default_na=False)
    hv_tr["gt"] = hv_tr["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    hv_bal = hv_tr.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(200, len(g)), random_state=42)).reset_index(drop=True)
    nli4ct_df = load_nli4ct_train(150)
    train_df = pd.concat([hv_bal[["claim", "evidence", "gt"]], nli4ct_df], ignore_index=True)

    # 2. HealthVer Dev (300) + Val Gold (146)
    hv_dv = pd.read_csv(UP_V3 / "HealthVer" / "data" / "healthver_dev.csv", dtype=str, keep_default_na=False)
    hv_dv["gt"] = hv_dv["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    hv_dv_sub = hv_dv.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(100, len(g)), random_state=42)).reset_index(drop=True)

    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_hc = s300[(s300["split"] == "validation") & (~s300["ground_truth_label"].isin(["Non-Health", "No Relevant Evidence"]))].reset_index(drop=True)
    val_hc["gt"] = val_hc["ground_truth_label"].map(lambda x: LABELS_CANON[x.casefold()])

    cache_dir = OUT_RES / "cls_cache"
    cache_dir.mkdir(exist_ok=True)
    p_tr, p_dv, p_val = cache_dir / "X_tr.npy", cache_dir / "X_dv.npy", cache_dir / "X_val.npy"

    if p_tr.exists():
        X_tr = np.load(p_tr)
    else:
        print(f"[1/3] Extracting 776-D features on Train (N={len(train_df)})...", flush=True)
        tr_decl = [question_to_declarative(c) for c in train_df["claim"].tolist()]
        X_tr = extract_cls_and_logits(mod, tok, lmap, train_df["evidence"].tolist(), tr_decl, max_length=128)
        np.save(p_tr, X_tr)
    y_tr = train_df["gt"].values

    if p_dv.exists() and p_val.exists():
        X_dv = np.load(p_dv)
        X_val = np.load(p_val)
    else:
        print(f"[2/3] Extracting 776-D features on HealthVer Dev (N={len(hv_dv_sub)}) & Val Gold (N={len(val_hc)})...", flush=True)
        dv_decl = [question_to_declarative(c) for c in hv_dv_sub["claim"].tolist()]
        X_dv = extract_cls_and_logits(mod, tok, lmap, hv_dv_sub["evidence"].tolist(), dv_decl, max_length=128)
        np.save(p_dv, X_dv)

        val_decl = [question_to_declarative(bridge_multilingual_concepts(c)) for c in val_hc["claim_text"].tolist()]
        X_val = extract_cls_and_logits(mod, tok, lmap, val_hc["evidence_text"].tolist(), val_decl, max_length=128)
        np.save(p_val, X_val)

    print("[3/3] Fitting LogisticRegression & MLP heads...", flush=True)
    best_model, best_score, best_name = None, -1.0, ""
    for name, est in [
        ("LogReg_C0.05", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42))),
        ("LogReg_C0.2", make_pipeline(StandardScaler(), LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=42))),
        ("MLP_128_64", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.5, early_stopping=True, max_iter=200, random_state=42))),
    ]:
        est.fit(X_tr, y_tr)
        m_dv = eval_m(hv_dv_sub["gt"].tolist(), est.predict(X_dv).tolist())
        m_val = eval_m(val_hc["gt"].tolist(), est.predict(X_val).tolist())
        print(f"  {name} -> HealthVer Dev: {m_dv} | Val Gold: {m_val}", flush=True)
        if m_val["macro_f1"] > best_score:
            best_score = m_val["macro_f1"]
            best_model = est
            best_name = name

    with open(OUT_RES / "medical_stance_head_776d.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print(f"Saved best 776-D stance head ({best_name}, Val Gold F1={best_score})")


if __name__ == "__main__":
    main()
