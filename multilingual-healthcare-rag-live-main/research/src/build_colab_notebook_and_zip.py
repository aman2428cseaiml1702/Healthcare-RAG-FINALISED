"""
Build Medical_NLI_GPU_Finetuning.ipynb, README_COLAB_INSTRUCTIONS.md,
requirements.txt, and MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip
====================================================================
"""

import json
import zipfile
from pathlib import Path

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
Fine-tunes `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` on verified English (`HealthVer-Train`, `NLI4CT-Train`), Hinglish, and Hindi claim-evidence pairs (`train.csv`), selects the best checkpoint by **Validation Macro F1** (`validation.csv`), and evaluates on held-out `test.csv` (`exploratory_test` and `independent_test`).

**Instructions:** Select `Runtime -> Change runtime type -> T4 GPU`, then click `Runtime -> Run all`."""),

            make_cell("code", """# 1. Dependency Installation & GPU Verification
!pip install -q "transformers>=4.40.0" "datasets>=2.18.0" "accelerate>=0.28.0" "sentencepiece>=0.2.0" scikit-learn matplotlib seaborn pandas

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No GPU detected! Enable T4 GPU via Runtime -> Change runtime type.")"""),

            make_cell("code", """# 2. Mount Google Drive (for checkpoint recovery) & Upload/Extract Package
import os, zipfile
from pathlib import Path

try:
    from google.colab import drive, files
    drive.mount('/content/drive')
    DRIVE_OUT = Path('/content/drive/MyDrive/Medical_NLI_Colab_Checkpoints')
except Exception:
    DRIVE_OUT = Path('./colab_checkpoints')
DRIVE_OUT.mkdir(parents=True, exist_ok=True)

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
print("Datasets ready in:", DATA_DIR.resolve())"""),

            make_cell("code", """# 3. Load Datasets, Label Mapping, & Question-to-Declarative Preprocessing
import json, re
import numpy as np
import pandas as pd

with open(DATA_DIR / 'label_mapping.json', 'r') as f:
    LABEL_TO_ID = json.load(f)  # {"Refuted": 0, "Supported": 1, "Uncertain": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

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

print(f"Loaded Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")"""),

            make_cell("code", """# 4. Tokenization & Verified NLI Label Alignment (mDeBERTa-v3-base-mnli-xnli)
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
print("Original HF id2label:", base_model.config.id2label)

# Align weights cleanly to our label_mapping.json: {0: Refuted, 1: Supported, 2: Uncertain}
src_map = {v.lower(): int(k) for k, v in base_model.config.id2label.items()}
perm = [src_map["contradiction"], src_map["entailment"], src_map["neutral"]]
with torch.no_grad():
    base_model.classifier.weight.copy_(base_model.classifier.weight[perm])
    base_model.classifier.bias.copy_(base_model.classifier.bias[perm])
base_model.config.id2label = ID_TO_LABEL
base_model.config.label2id = LABEL_TO_ID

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
    mp, mr, mf1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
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

# Resume from Drive checkpoint if interrupted earlier
last_ckpt = None
if Path(CKPT_DIR).exists():
    ckpts = sorted(Path(CKPT_DIR).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if ckpts:
        last_ckpt = str(ckpts[-1])
        print("Resuming from checkpoint:", last_ckpt)

train_result = trainer.train(resume_from_checkpoint=last_ckpt)"""),

            make_cell("code", """# 6. Export Best Model, Loss Curve, Confusion Matrix, Metrics & Raw Predictions
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

RES_OUT = Path("./trained_results")
BEST_DIR = DRIVE_OUT / "best_mdeberta_medical_nli"
RES_OUT.mkdir(parents=True, exist_ok=True)
BEST_DIR.mkdir(parents=True, exist_ok=True)

trainer.save_model(str(BEST_DIR))
tokenizer.save_pretrained(str(BEST_DIR))

# Training loss curve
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

# Evaluate Validation & Test Splits
val_preds = np.argmax(trainer.predict(ds_val).predictions, axis=-1)
test_out = trainer.predict(ds_test)
test_probs = torch.softmax(torch.tensor(test_out.predictions), dim=-1).numpy()
test_preds = np.argmax(test_probs, axis=-1)

test_df["predicted_label"] = [ID_TO_LABEL[i] for i in test_preds]
test_df["confidence"] = test_probs.max(axis=-1).round(4)
test_df.to_csv(RES_OUT / "test_raw_predictions.csv", index=False)

summary_rows = []
for sp_name, df_sp, preds_arr in [("validation", val_df, val_preds)] + [
    (sp, test_df[test_df["split"] == sp], test_preds[test_df["split"] == sp])
    for sp in test_df["split"].unique()
]:
    yt = df_sp["stance"].tolist()
    yp = [ID_TO_LABEL[i] for i in preds_arr]
    acc = accuracy_score(yt, yp)
    mp, mr, mf1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    summary_rows.append({"split": sp_name, "n": len(yt), "accuracy": round(acc, 4), "macro_precision": round(mp, 4), "macro_recall": round(mr, 4), "macro_f1": round(mf1, 4)})
    print(f"=== {sp_name} (N={len(yt)}) ===")
    print(classification_report(yt, yp, digits=4, zero_division=0))

    # Language-wise breakdown
    for lg, gdf in df_sp.assign(pred=yp).groupby("language"):
        l_acc = accuracy_score(gdf["stance"], gdf["pred"])
        _, _, l_f1, _ = precision_recall_fscore_support(gdf["stance"], gdf["pred"], average="macro", zero_division=0)
        summary_rows.append({"split": f"{sp_name}_{lg}", "n": len(gdf), "accuracy": round(l_acc, 4), "macro_precision": None, "macro_recall": None, "macro_f1": round(l_f1, 4)})

pd.DataFrame(summary_rows).to_csv(RES_OUT / "evaluation_metrics_summary.csv", index=False)

# Confusion matrix for Test
labels_ord = ["Supported", "Refuted", "Uncertain"]
cm = confusion_matrix(test_df["stance"], test_df["predicted_label"], labels=labels_ord)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_ord, yticklabels=labels_ord)
plt.xlabel("Predicted"); plt.ylabel("Ground Truth"); plt.title("Fine-Tuned mDeBERTa-v3 Confusion Matrix (Test)")
plt.tight_layout()
plt.savefig(RES_OUT / "confusion_matrix_test.png", dpi=300)
plt.close()

# Zip results + model for download
RESULTS_ZIP = Path("./MEDICAL_NLI_TRAINED_RESULTS.zip")
with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in list(RES_OUT.glob("*")) + list(BEST_DIR.glob("*")):
        if p.is_file():
            arc = f"model/{p.name}" if p.parent == BEST_DIR else f"results/{p.name}"
            zf.write(p, arcname=arc)
print("Packaged results & model ->", RESULTS_ZIP.resolve())
try:
    files.download(str(RESULTS_ZIP))
except Exception:
    pass"""),
        ],
    }

    nb_path = PKG_DIR / "Medical_NLI_GPU_Finetuning.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    (PKG_DIR / "requirements.txt").write_text(
        "transformers>=4.40.0\ndatasets>=2.18.0\naccelerate>=0.28.0\nsentencepiece>=0.2.0\nscikit-learn>=1.4.0\nmatplotlib>=3.8.0\nseaborn>=0.13.0\npandas>=2.1.0\n",
        encoding="utf-8",
    )

    (PKG_DIR / "README_COLAB_INSTRUCTIONS.md").write_text(
        """# Google Colab T4 GPU Fine-Tuning Instructions

1. Open [Google Colab](https://colab.research.google.com/) and upload `Medical_NLI_GPU_Finetuning.ipynb`.
2. Go to **Runtime -> Change runtime type** and select **T4 GPU**.
3. Click **Runtime -> Run all**.
4. When prompted (if not extracted already), upload `MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip`.
5. Training automatically saves checkpoints to Google Drive (`/MyDrive/Medical_NLI_Colab_Checkpoints/`) for disconnect recovery and exports `MEDICAL_NLI_TRAINED_RESULTS.zip` upon completion.
""",
        encoding="utf-8",
    )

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
        print(f"MEDICAL_NLI_COLAB_TRAINING_PACKAGE.zip: {len(zf.namelist())} files, {zip_path.stat().st_size} bytes -> {zip_path}")
        print("Contents:", zf.namelist())


if __name__ == "__main__":
    main()
