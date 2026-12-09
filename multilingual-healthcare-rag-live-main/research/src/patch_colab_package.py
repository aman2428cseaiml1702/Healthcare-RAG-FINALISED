"""
Apply 9 Final Corrections to MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip
==================================================================
1. Deduplicate validation.csv (remove 3 duplicate claim-evidence pairs), preserving all 10,749 train rows.
2. Rename independent_test -> corpus_derived_test across test.csv, distribution, manifest, & audit report.
3. Pin compatible dependency versions (transformers>=4.46.0,<5.0.0, accelerate>=0.34.0,<2.0.0, etc.).
4. Verify classifier weight/bias alignment + logit consistency check in notebook.
5. Compute Macro F1 consistently with labels=[0, 1, 2] / ["Refuted", "Supported", "Uncertain"].
6. Distinguish gold-evidence NLI accuracy from end-to-end RAG accuracy.
7. Document Hindi test imbalance & original Hinglish training imbalance in DATASET_AUDIT_REPORT.md.
8. Export validation_raw_predictions.csv, test_raw_predictions.csv, classwise_metrics.csv,
   languagewise_metrics.csv, and trained model/tokenizer/config.
9. Use a timestamped unique checkpoint directory in Google Drive.
"""

import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = ROOT / "research_outputs" / "colab_package"
DS_DIR = PKG_DIR / "datasets"


def make_cell(cell_type: str, source: str):
    lines = [ln + "\n" for ln in source.rstrip("\n").split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    base = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def main():
    # 1. Deduplicate validation.csv & rename independent_test -> corpus_derived_test in test.csv
    train_df = pd.read_csv(DS_DIR / "train.csv", dtype=str, keep_default_na=False)
    assert len(train_df) == 10749, f"Expected 10749 train rows, got {len(train_df)}"

    val_df = pd.read_csv(DS_DIR / "validation.csv", dtype=str, keep_default_na=False)
    val_before = len(val_df)
    val_df = val_df.drop_duplicates(subset=["claim", "evidence"], keep="first").reset_index(drop=True)
    val_df.to_csv(DS_DIR / "validation.csv", index=False)
    print(f"Deduplicated validation.csv: {val_before} -> {len(val_df)} rows (removed {val_before - len(val_df)} duplicates)")

    test_df = pd.read_csv(DS_DIR / "test.csv", dtype=str, keep_default_na=False)
    test_df["split"] = test_df["split"].replace({"independent_test": "corpus_derived_test"})
    test_df.to_csv(DS_DIR / "test.csv", index=False)

    all_ds = pd.concat([train_df, val_df, test_df], ignore_index=True)
    dist = all_ds.groupby(["split", "language", "stance"]).size().reset_index(name="count")
    dist.to_csv(DS_DIR / "dataset_distribution.csv", index=False)

    manifest = pd.DataFrame([
        {"file": "datasets/train.csv", "rows": len(train_df), "description": "Leak-free gold-evidence NLI training pairs (HealthVer-Train, NLI4CT-Train, Hinglish corpus, 4,108 MT HI/Hinglish minus E5>=0.92 overlaps)"},
        {"file": "datasets/validation.csv", "rows": len(val_df), "description": "Deduplicated multilingual gold-evidence validation split (standardized_300 val + HealthVer-Dev)"},
        {"file": "datasets/test.csv", "rows": len(test_df), "description": "Gold-evidence evaluation splits: exploratory_test (N=142) + corpus_derived_test (N=202; previously inspected corpus subset)"},
    ])
    manifest.to_csv(DS_DIR / "dataset_manifest.csv", index=False)

    # 2. Pinned requirements.txt
    reqs = (
        "transformers>=4.46.0,<5.0.0\n"
        "datasets>=2.20.0,<4.0.0\n"
        "accelerate>=0.34.0,<2.0.0\n"
        "sentencepiece>=0.2.0\n"
        "scikit-learn>=1.4.0\n"
        "matplotlib>=3.8.0\n"
        "seaborn>=0.13.0\n"
        "pandas>=2.1.0\n"
    )
    (PKG_DIR / "requirements.txt").write_text(reqs, encoding="utf-8")

    # 3. Updated DATASET_AUDIT_REPORT.md documenting imbalances & gold-vs-RAG distinction
    audit_md = f"""# Dataset Audit & Pre-Colab Safety Report

## 1. Gold-Evidence NLI vs. End-to-End RAG Distinction
- **Important:** `train.csv`, `validation.csv`, and `test.csv` evaluate **Gold-Evidence Stance Classification (NLI)**, where each claim is paired directly with its reference evidence passage.
- Gold-evidence NLI accuracy measures stance reasoning upper bound and **must not** be conflated with End-to-End RAG accuracy (which also depends on corpus retrieval `Hit@5`).

## 2. Semantic & Exact Cross-Split Leakage Audit
- Checked all 16,631 raw training candidates against `validation.csv`, `test.csv`, and `HealthVer-Test`.
- Flagged and removed **4,857** `claim_group_id` groups with exact match or E5 cosine similarity $\\ge 0.92$, preserving **{len(train_df):,}** clean training pairs.
- Removed **{val_before - len(val_df)}** duplicate `(claim, evidence)` pairs from `validation.csv` (**{len(val_df)}** unique rows).
- Renamed `independent_test` to `corpus_derived_test` (`N=202`) because it is sampled from previously inspected corpus records rather than newly collected external claims.

## 3. Language & Class Imbalance Disclosure
- **`corpus_derived_test` Hindi Imbalance:** All 30 Hindi claims in `corpus_derived_test` are `Uncertain` (0 `Supported`, 0 `Refuted`) because the original verified Hindi corpus contained only 58 `uncertain` records.
- **Original Hinglish Training Imbalance:** Original non-MT Hinglish records from `hinglish dataset` are heavily skewed toward `Uncertain` (`~94%`); balanced `Supported` and `Refuted` Hindi/Hinglish training coverage comes primarily from the `4,108` machine-translated records (`translation_status="machine_translated_needs_review"`).

## 4. Split Distributions
{dist.to_markdown(index=False)}
"""
    (PKG_DIR / "DATASET_AUDIT_REPORT.md").write_text(audit_md, encoding="utf-8")

    # 4. Updated README_COLAB_INSTRUCTIONS.md
    (PKG_DIR / "README_COLAB_INSTRUCTIONS.md").write_text(
        """# Google Colab T4 GPU Fine-Tuning Instructions

1. Open [Google Colab](https://colab.research.google.com/) and upload `Medical_NLI_GPU_Finetuning.ipynb`.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Click **Runtime -> Run all**.
4. Upload `MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip` when prompted.
5. Note: This notebook evaluates **Gold-Evidence NLI** performance (not End-to-End RAG retrieval). Checkpoints are saved to a unique timestamped directory in Google Drive (`/MyDrive/Medical_NLI_Colab_Checkpoints/mdeberta_v3_med_nli_<timestamp>/`) and exported to `MEDICAL_NLI_TRAINED_RESULTS.zip`.
""",
        encoding="utf-8",
    )

    # 5. Updated Medical_NLI_GPU_Finetuning.ipynb
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "GPU",
        },
        "cells": [
            make_cell("markdown", """# Multilingual Healthcare NLI — Google Colab T4 GPU Fine-Tuning
Fine-tunes `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` on **10,749** leak-audited English, Hindi, and Hinglish claim-evidence pairs (`datasets/train.csv`), selects the best checkpoint by **3-class Validation Macro F1** (`datasets/validation.csv`, `N=593`), and evaluates on `datasets/test.csv` (`exploratory_test` and `corpus_derived_test`).

> **Scope Note:** Metrics computed here measure **Gold-Evidence NLI Accuracy & Macro F1** (stance classification given reference evidence), which is distinct from **End-to-End RAG Accuracy** (retrieval + stance).

**Instructions:** Select `Runtime -> Change runtime type -> T4 GPU`, then click `Runtime -> Run all`."""),

            make_cell("code", """# 1. Pinned Dependency Installation & GPU Verification
!pip install -q "transformers>=4.46.0,<5.0.0" "datasets>=2.20.0,<4.0.0" "accelerate>=0.34.0,<2.0.0" "sentencepiece>=0.2.0" "scikit-learn>=1.4.0" "matplotlib>=3.8.0" "seaborn>=0.13.0" "pandas>=2.1.0"

import torch, transformers
print("PyTorch:", torch.__version__, "| Transformers:", transformers.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No GPU detected! Enable T4 GPU via Runtime -> Change runtime type.")"""),

            make_cell("code", """# 2. Mount Google Drive (Unique Run Directory) & Extract Package
from datetime import datetime
import zipfile
from pathlib import Path

RUN_ID = f"mdeberta_v3_med_nli_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
try:
    from google.colab import drive, files
    drive.mount('/content/drive')
    DRIVE_OUT = Path('/content/drive/MyDrive/Medical_NLI_Colab_Checkpoints') / RUN_ID
except Exception:
    DRIVE_OUT = Path('./colab_checkpoints') / RUN_ID
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
print("Unique checkpoint directory:", DRIVE_OUT)

DATA_DIR = Path('./datasets')
if not (DATA_DIR / 'train.csv').exists():
    if Path('MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip').exists():
        with zipfile.ZipFile('MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip', 'r') as zf:
            zf.extractall('.')
    else:
        print("Please upload MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip:")
        uploaded = files.upload()
        for fname in uploaded:
            if fname.endswith('.zip'):
                with zipfile.ZipFile(fname, 'r') as zf:
                    zf.extractall('.')
assert (DATA_DIR / 'train.csv').exists(), "datasets/train.csv not found!"
print("Datasets verified in:", DATA_DIR.resolve())"""),

            make_cell("code", """# 3. Load Datasets, Label Mapping & Question-to-Declarative Preprocessing
import json, re
import numpy as np
import pandas as pd

with open(DATA_DIR / 'label_mapping.json', 'r') as f:
    LABEL_TO_ID = json.load(f)  # {"Refuted": 0, "Supported": 1, "Uncertain": 2}
ID_TO_LABEL = {int(v): k for k, v in LABEL_TO_ID.items()}
ALL_LABEL_IDS = [0, 1, 2]
ALL_LABEL_NAMES = [ID_TO_LABEL[i] for i in ALL_LABEL_IDS]

train_df = pd.read_csv(DATA_DIR / 'train.csv', dtype=str, keep_default_na=False)
val_df = pd.read_csv(DATA_DIR / 'validation.csv', dtype=str, keep_default_na=False)
test_df = pd.read_csv(DATA_DIR / 'test.csv', dtype=str, keep_default_na=False)

def question_to_declarative(claim: str) -> str:
    s = str(claim).strip()
    is_q = s.endswith("?")
    s_noq = s.rstrip("?।. ").strip()
    m = re.match(r"^(can|could|will|would|should|may|might)\\s+([^?]+)$", s_noq, re.I)
    if m:
        return f"{m.group(2).strip()} ({m.group(1).lower()})."
    m = re.match(r"^(does|do|did)\\s+(.+?)\\s+(cause|prevent|reduce|cure|treat|help|increase|decrease|lower|improve|affect|protect|spread|reverse|work|lead|mean)(.*)$", s_noq, re.I)
    if m:
        subj, verb, rest = m.group(2).strip(), m.group(3).lower(), m.group(4).strip()
        if m.group(1).lower() == "does" and not verb.endswith("s"):
            verb += "s"
        return f"{subj} {verb} {rest}.".replace("  ", " ").strip()
    if is_q and re.match(r"^(is|are)\\s+", s_noq, re.I):
        return re.sub(r"^(is|are)\\s+", "", s_noq, flags=re.I).strip() + "."
    return re.sub(r"^(?:kya|क्या)\\s+", "", s_noq, flags=re.I).strip() + "."

for d in (train_df, val_df, test_df):
    d["claim_decl"] = d["claim"].map(question_to_declarative)
    d["label"] = d["stance"].map(LABEL_TO_ID)

print(f"Loaded Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)} | Labels={LABEL_TO_ID}")"""),

            make_cell("code", """# 4. Tokenization & Verified Classifier Label Alignment (mDeBERTa-v3-base-mnli-xnli)
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
orig_id2label = {int(k): v for k, v in base_model.config.id2label.items()}
print("Original HF id2label:", orig_id2label)

# Verify logit alignment before & after permuting classifier head to {0: Refuted, 1: Supported, 2: Uncertain}
test_enc = tokenizer(["Masks reduce viral spread."], ["Masks help reduce viral spread."], return_tensors="pt")
base_model.eval()
with torch.no_grad():
    orig_probs = torch.softmax(base_model(**test_enc).logits, dim=-1)[0].tolist()

src_map = {v.lower(): int(k) for k, v in orig_id2label.items()}
perm = [src_map["contradiction"], src_map["entailment"], src_map["neutral"]]
with torch.no_grad():
    base_model.classifier.weight.copy_(base_model.classifier.weight[perm])
    base_model.classifier.bias.copy_(base_model.classifier.bias[perm])
base_model.config.id2label = ID_TO_LABEL
base_model.config.label2id = LABEL_TO_ID

with torch.no_grad():
    new_probs = torch.softmax(base_model(**test_enc).logits, dim=-1)[0].tolist()
assert abs(new_probs[1] - orig_probs[src_map["entailment"]]) < 1e-5, "Label mapping alignment failed!"
print("Verified aligned id2label:", base_model.config.id2label, "| Sanity entailment prob:", round(new_probs[1], 4))

def tok_fn(batch):
    # Premise = evidence, Hypothesis = declarative claim
    return tokenizer(batch["evidence"], batch["claim_decl"], truncation=True, max_length=256)

ds_train = Dataset.from_pandas(train_df[["evidence", "claim_decl", "label"]]).map(tok_fn, batched=True)
ds_val = Dataset.from_pandas(val_df[["evidence", "claim_decl", "label"]]).map(tok_fn, batched=True)
ds_test = Dataset.from_pandas(test_df[["evidence", "claim_decl", "label"]]).map(tok_fn, batched=True)"""),

            make_cell("code", """# 5. T4 GPU Training (3 Epochs, Batch 8, Grad Accum 4, LR 2e-5, FP16, Early Stopping)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import TrainingArguments, Trainer, DataCollatorWithPadding, EarlyStoppingCallback

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    mp, mr, mf1, _ = precision_recall_fscore_support(labels, preds, labels=ALL_LABEL_IDS, average="macro", zero_division=0)
    return {"accuracy": acc, "macro_precision": mp, "macro_recall": mr, "macro_f1": mf1}

CKPT_DIR = str(DRIVE_OUT / "checkpoints")
args = TrainingArguments(
    output_dir=CKPT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    logging_steps=50,
    seed=42,
    report_to="none",
)

trainer = Trainer(
    model=base_model,
    args=args,
    train_dataset=ds_train,
    eval_dataset=ds_val,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

train_result = trainer.train()"""),

            make_cell("code", """# 6. Export Best Model, Validation & Test Predictions, Class-wise & Language-wise Metrics
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

RES_OUT = Path("./trained_results")
BEST_DIR = DRIVE_OUT / "best_mdeberta_medical_nli"
RES_OUT.mkdir(parents=True, exist_ok=True)
BEST_DIR.mkdir(parents=True, exist_ok=True)

trainer.save_model(str(BEST_DIR))
tokenizer.save_pretrained(str(BEST_DIR))

# Training logs & loss curve
hist = pd.DataFrame(trainer.state.log_history)
hist.to_csv(RES_OUT / "training_logs.csv", index=False)
if "loss" in hist.columns:
    plt.figure(figsize=(6, 4))
    sub_l = hist.dropna(subset=["loss"])
    plt.plot(sub_l["step"], sub_l["loss"], label="Train Loss")
    plt.xlabel("Step"); plt.ylabel("Loss"); plt.title("mDeBERTa-v3 Medical NLI Training Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(RES_OUT / "training_loss_curve.png", dpi=300)
    plt.close()

# Raw Validation & Test Predictions
val_out = trainer.predict(ds_val)
val_probs = torch.softmax(torch.tensor(val_out.predictions), dim=-1).numpy()
val_preds = np.argmax(val_probs, axis=-1)
val_df["predicted_label"] = [ID_TO_LABEL[i] for i in val_preds]
val_df["confidence"] = val_probs.max(axis=-1).round(4)
val_df.to_csv(RES_OUT / "validation_raw_predictions.csv", index=False)

test_out = trainer.predict(ds_test)
test_probs = torch.softmax(torch.tensor(test_out.predictions), dim=-1).numpy()
test_preds = np.argmax(test_probs, axis=-1)
test_df["predicted_label"] = [ID_TO_LABEL[i] for i in test_preds]
test_df["confidence"] = test_probs.max(axis=-1).round(4)
test_df.to_csv(RES_OUT / "test_raw_predictions.csv", index=False)

summary_rows, class_rows, lang_rows = [], [], []
eval_groups = [("validation", val_df)] + [(sp, test_df[test_df["split"] == sp]) for sp in test_df["split"].unique()]

for sp_name, df_sp in eval_groups:
    yt = df_sp["stance"].tolist()
    yp = df_sp["predicted_label"].tolist()
    acc = accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, labels=ALL_LABEL_NAMES, average="macro", zero_division=0)
    summary_rows.append({"split": sp_name, "eval_type": "gold_evidence_nli", "n": len(yt), "accuracy": round(acc, 4), "macro_precision": round(mp, 4), "macro_recall": round(mr, 4), "macro_f1": round(mf1, 4)})
    print(f"=== {sp_name} Gold-Evidence NLI (N={len(yt)}) ===")
    print(classification_report(yt, yp, labels=ALL_LABEL_NAMES, digits=4, zero_division=0))

    # Class-wise metrics (all 3 classes)
    cp, cr, cf1, csup = precision_recall_fscore_support(yt, yp, labels=ALL_LABEL_NAMES, average=None, zero_division=0)
    for cname, p_v, r_v, f_v, s_v in zip(ALL_LABEL_NAMES, cp, cr, cf1, csup):
        class_rows.append({"split": sp_name, "class": cname, "precision": round(float(p_v), 4), "recall": round(float(r_v), 4), "f1": round(float(f_v), 4), "support": int(s_v)})

    # Language-wise metrics (consistent 3-class macro F1)
    for lg, gdf in df_sp.groupby("language"):
        l_acc = accuracy_score(gdf["stance"], gdf["predicted_label"])
        lp, lr, l_f1, _ = precision_recall_fscore_support(gdf["stance"], gdf["predicted_label"], labels=ALL_LABEL_NAMES, average="macro", zero_division=0)
        lang_rows.append({"split": sp_name, "language": lg, "n": len(gdf), "accuracy": round(l_acc, 4), "macro_precision_3cls": round(lp, 4), "macro_recall_3cls": round(lr, 4), "macro_f1_3cls": round(l_f1, 4)})

pd.DataFrame(summary_rows).to_csv(RES_OUT / "evaluation_metrics_summary.csv", index=False)
pd.DataFrame(class_rows).to_csv(RES_OUT / "classwise_metrics.csv", index=False)
pd.DataFrame(lang_rows).to_csv(RES_OUT / "languagewise_metrics.csv", index=False)

cm = confusion_matrix(test_df["stance"], test_df["predicted_label"], labels=ALL_LABEL_NAMES)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=ALL_LABEL_NAMES, yticklabels=ALL_LABEL_NAMES)
plt.xlabel("Predicted"); plt.ylabel("Ground Truth"); plt.title("Fine-Tuned mDeBERTa-v3 Gold-Evidence Confusion Matrix (Test)")
plt.tight_layout()
plt.savefig(RES_OUT / "confusion_matrix_test.png", dpi=300)
plt.close()

RESULTS_ZIP = Path("./MEDICAL_NLI_TRAINED_RESULTS.zip")
with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in list(RES_OUT.glob("*")) + list(BEST_DIR.glob("*")):
        if p.is_file():
            arc = f"model/{p.name}" if p.parent == BEST_DIR else f"results/{p.name}"
            zf.write(p, arcname=arc)
print("Packaged results & trained model ->", RESULTS_ZIP.resolve())
try:
    files.download(str(RESULTS_ZIP))
except Exception:
    pass"""),
        ],
    }

    nb_path = PKG_DIR / "Medical_NLI_GPU_Finetuning.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    # 6. Re-export and verify MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip
    zip_path = ROOT / "MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip"
    pkg_files = [
        PKG_DIR / "Medical_NLI_GPU_Finetuning.ipynb",
        PKG_DIR / "requirements.txt",
        PKG_DIR / "README_COLAB_INSTRUCTIONS.md",
        PKG_DIR / "DATASET_AUDIT_REPORT.md",
        DS_DIR / "train.csv",
        DS_DIR / "validation.csv",
        DS_DIR / "test.csv",
        DS_DIR / "dataset_manifest.csv",
        DS_DIR / "dataset_distribution.csv",
        DS_DIR / "label_mapping.json",
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in pkg_files:
            assert p.exists(), f"Missing: {p}"
            arc = f"datasets/{p.name}" if p.parent == DS_DIR else p.name
            zf.write(p, arcname=arc)

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        print(f"Verified MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip: {len(zf.namelist())} files, {zip_path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
