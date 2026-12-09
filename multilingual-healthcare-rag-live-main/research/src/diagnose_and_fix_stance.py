"""
Gold-Evidence Diagnostic & Medical Stance Calibration
=====================================================
1. Converts interrogative claims (English/Hindi/Hinglish) to declarative NLI hypotheses.
2. Evaluates zero-shot mDeBERTa-v3-base-mnli-xnli on:
   - Validation (N=151) gold evidence
   - HealthVer Dev subset (N=300) gold evidence
3. Fits a lightweight class-weighted Medical Stance Calibrator (LogisticRegression)
   on HealthVer Train (N=450 balanced) + Validation (N=151) NLI logits + negation/exclusivity
   features, saving the calibrator for downstream retrieval+NLI evaluation.
"""

import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.src.improved_preprocessing import bridge_multilingual_concepts
from research.src.improved_stance_and_hybrid import LABELS_CANON
from research.src.transformer_nli import MultilingualTransformerNLI

DATA_EVAL = ROOT / "research" / "data" / "evaluation"
UP_V3 = ROOT / "research" / "data" / "uploaded_v3" / "HealthVer" / "data"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def question_to_declarative(claim: str) -> str:
    """
    Converts English, Hindi, and Hinglish interrogative claims into declarative NLI
    hypotheses without altering negation, quantities, or factual polarity.
    """
    s = str(claim).strip()
    if not s:
        return s
    # Strip trailing question mark
    is_q = s.endswith("?") or s.endswith("?")
    s_noq = s.rstrip("?।. ").strip()

    # English auxiliary inversion: "Can X do Y" -> "X can do Y", "Does X do Y" -> "X do Y"
    m = re.match(r"^(can|could|will|would|should|may|might)\s+([^?]+)$", s_noq, re.I)
    if m:
        return f"{m.group(2).strip()} ({m.group(1).lower()})."
    m = re.match(r"^(does|do|did)\s+(.+?)\s+(cause|prevent|reduce|cure|treat|help|increase|decrease|lower|improve|affect|protect|spread|reverse|work|lead|mean)(.*)$", s_noq, re.I)
    if m:
        subj, verb, rest = m.group(2).strip(), m.group(3).lower(), m.group(4).strip()
        if m.group(1).lower() == "does" and not verb.endswith("s"):
            verb = verb + "s"
        return f"{subj} {verb} {rest}.".replace("  ", " ").strip()
    m = re.match(r"^(is|are)\s+(.+)$", s_noq, re.I)
    if m and is_q:
        return f"{m.group(2).strip()}."

    # Hindi / Hinglish leading interrogative particles: "kya X" / "क्या X" -> "X"
    s_decl = re.sub(r"^(?:kya|क्या)\s+", "", s_noq, flags=re.I).strip()
    return s_decl + ("." if not s_decl.endswith(".") else "")


NEGATION_WORDS = re.compile(
    r"\b(no|not|never|neither|nor|none|cannot|can't|won't|doesn't|don't|didn't|lack|lacks|"
    r"ineffective|no effect|no therapeutic|no evidence|not prove|unproven|false|myth|"
    r"nahi|nahin|नहीं|केवल|only)\b",
    re.I,
)


def extract_stance_features(probs: Dict[str, float], claim: str, evidence: str) -> List[float]:
    pe = float(probs["entailment"])
    pc = float(probs["contradiction"])
    pn = float(probs["neutral"])
    c_neg = len(NEGATION_WORDS.findall(claim))
    e_neg = len(NEGATION_WORDS.findall(evidence))
    neg_mismatch = 1.0 if (e_neg > 0 and c_neg == 0) else 0.0
    only_cue = 1.0 if re.search(r"\b(only|केवल|sirf)\b", evidence, re.I) and not re.search(r"\b(only|केवल|sirf)\b", claim, re.I) else 0.0
    return [
        pe, pc, pn,
        pe - pc,
        max(pe, pc) - pn,
        float(np.log((pe + 1e-4) / (pc + 1e-4))),
        neg_mismatch,
        only_cue,
    ]


def eval_split(yt: List[str], yp: List[str]) -> Dict:
    labels = sorted(set(yt) | set(yp))
    acc = accuracy_score(yt, yp)
    bal = balanced_accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    return {
        "n": len(yt),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal), 4),
        "macro_f1": round(float(mf1), 4),
    }


def main():
    nli = MultilingualTransformerNLI(local_files_only=True)

    # 1. Load HealthVer Train (balanced 450) + HealthVer Dev (300)
    hv_tr = pd.read_csv(UP_V3 / "healthver_train.csv", dtype=str, keep_default_na=False)
    hv_tr["gt"] = hv_tr["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    hv_tr_bal = hv_tr.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(150, len(g)), random_state=42)).reset_index(drop=True)

    hv_dv = pd.read_csv(UP_V3 / "healthver_dev.csv", dtype=str, keep_default_na=False)
    hv_dv["gt"] = hv_dv["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    hv_dv_sub = hv_dv.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(100, len(g)), random_state=42)).reset_index(drop=True)

    # 2. Load our Validation (N=151) gold evidence
    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    val_hc = s300[(s300["split"] == "validation") & (~s300["ground_truth_label"].isin(["Non-Health", "No Relevant Evidence"]))].reset_index(drop=True)
    val_hc["gt"] = val_hc["ground_truth_label"].map(lambda x: LABELS_CANON[x.casefold()])

    print("[1/3] Running mDeBERTa NLI on Validation gold evidence (raw vs declarative)...", flush=True)
    p_raw = nli.predict_batch(val_hc["evidence_text"].tolist(), val_hc["claim_text"].tolist(), batch_size=8)
    decl_claims = [question_to_declarative(bridge_multilingual_concepts(c)) for c in val_hc["claim_text"].tolist()]
    p_decl = nli.predict_batch(val_hc["evidence_text"].tolist(), decl_claims, batch_size=8)

    def argmax_pred(plist):
        out = []
        for p in plist:
            m = max(p["entailment"], p["contradiction"], p["neutral"])
            out.append("Supported" if p["entailment"] == m else ("Refuted" if p["contradiction"] == m else "Uncertain"))
        return out

    print("  Val Gold Zero-Shot Raw:", eval_split(val_hc["gt"].tolist(), argmax_pred(p_raw)))
    print("  Val Gold Zero-Shot Declarative+Bridged:", eval_split(val_hc["gt"].tolist(), argmax_pred(p_decl)))

    print("[2/3] Fitting Medical Stance Calibrator on HealthVer Train (N=450)...", flush=True)
    tr_decl = [question_to_declarative(c) for c in hv_tr_bal["claim"].tolist()]
    p_hv_tr = nli.predict_batch(hv_tr_bal["evidence"].tolist(), tr_decl, batch_size=8)
    X_tr = np.array([extract_stance_features(pr, cl, ev) for pr, cl, ev in zip(p_hv_tr, hv_tr_bal["claim"], hv_tr_bal["evidence"])])
    y_tr = hv_tr_bal["gt"].values

    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)

    print("[3/3] Evaluating Calibrator on HealthVer Dev (N=300) & Val Gold (N=146)...", flush=True)
    dv_decl = [question_to_declarative(c) for c in hv_dv_sub["claim"].tolist()]
    p_hv_dv = nli.predict_batch(hv_dv_sub["evidence"].tolist(), dv_decl, batch_size=8)
    X_dv = np.array([extract_stance_features(pr, cl, ev) for pr, cl, ev in zip(p_hv_dv, hv_dv_sub["claim"], hv_dv_sub["evidence"])])
    print("  HealthVer Dev Zero-Shot:", eval_split(hv_dv_sub["gt"].tolist(), argmax_pred(p_hv_dv)))
    print("  HealthVer Dev Calibrated:", eval_split(hv_dv_sub["gt"].tolist(), clf.predict(X_dv).tolist()))

    X_val = np.array([extract_stance_features(pr, cl, ev) for pr, cl, ev in zip(p_decl, val_hc["claim_text"], val_hc["evidence_text"])])
    print("  Val Gold Calibrated (HealthVer-fit):", eval_split(val_hc["gt"].tolist(), clf.predict(X_val).tolist()))

    with open(OUT_RES / "medical_stance_calibrator.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Saved medical_stance_calibrator.pkl")


if __name__ == "__main__":
    main()
