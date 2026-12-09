"""
Full-Model Fine-Tuning of Fast 6-Layer NLI Cross-Encoder on HealthVer + NLI4CT
=============================================================================
Fine-tunes cross-encoder/nli-MiniLM2-L6-H768 (82M params, ~0.8s/step on CPU)
on 3,600 class-balanced HealthVer-Train + NLI4CT-Train pairs with early stopping
on HealthVer-Dev (N=300), saving the fine-tuned checkpoint locally to:
  research_outputs/models/nli_minilm_healthver/
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.src.diagnose_and_fix_stance import question_to_declarative

UP_V3 = ROOT / "research" / "data" / "uploaded_v3"
MODEL_OUT = ROOT / "research_outputs" / "models" / "nli_minilm_healthver"
MODEL_OUT.mkdir(parents=True, exist_ok=True)


class NLIDataset(Dataset):
    def __init__(self, premises, hypotheses, labels):
        self.premises = premises
        self.hypotheses = hypotheses
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.premises[idx], self.hypotheses[idx], self.labels[idx]


def load_nli4ct(limit: int = 600) -> pd.DataFrame:
    nli_dir = UP_V3 / "NLI4CT"
    ct_dir = nli_dir / "CT json"
    raw = json.loads((nli_dir / "train.json").read_text(encoding="utf-8"))
    rows = []
    for _, item in raw.items():
        ct_path = ct_dir / f"{item['Primary_id']}.json"
        if not ct_path.exists():
            continue
        ct = json.loads(ct_path.read_text(encoding="utf-8"))
        sec = ct.get(item["Section_id"], [])
        ev = " ".join(str(x) for x in sec[:8]) if isinstance(sec, list) else str(sec)
        lbl = "Refuted" if item["Label"] == "Contradiction" else "Supported"
        rows.append({"claim": item["Statement"], "evidence": ev[:800], "gt": lbl})
        if len(rows) >= limit:
            break
    return pd.DataFrame(rows)


def main():
    torch.manual_seed(42)
    base_id = "cross-encoder/nli-MiniLM2-L6-H768"
    tok = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(base_id, local_files_only=True)
    # id2label: {0: 'contradiction', 1: 'entailment', 2: 'neutral'}
    lbl_to_id = {"Refuted": 0, "Supported": 1, "Uncertain": 2}
    id_to_lbl = {0: "Refuted", 1: "Supported", 2: "Uncertain"}

    hv_tr = pd.read_csv(UP_V3 / "HealthVer" / "data" / "healthver_train.csv", dtype=str, keep_default_na=False)
    hv_tr["gt"] = hv_tr["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    hv_bal = hv_tr.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(1000, len(g)), random_state=42)).reset_index(drop=True)
    nli4ct = load_nli4ct(600)
    tr_df = pd.concat([hv_bal[["claim", "evidence", "gt"]], nli4ct], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    hv_dv = pd.read_csv(UP_V3 / "HealthVer" / "data" / "healthver_dev.csv", dtype=str, keep_default_na=False)
    hv_dv["gt"] = hv_dv["label"].map({"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"})
    dv_df = hv_dv.groupby("gt", group_keys=False).apply(lambda g: g.sample(min(150, len(g)), random_state=42)).reset_index(drop=True)

    tr_hyps = [question_to_declarative(c) for c in tr_df["claim"].tolist()]
    dv_hyps = [question_to_declarative(c) for c in dv_df["claim"].tolist()]

    def collate(batch):
        ps, hs, ls = zip(*batch)
        enc = tok(list(ps), list(hs), padding=True, truncation=True, max_length=160, return_tensors="pt")
        enc["labels"] = torch.tensor(ls, dtype=torch.long)
        return enc

    tr_loader = DataLoader(NLIDataset(tr_df["evidence"].tolist(), tr_hyps, [lbl_to_id[g] for g in tr_df["gt"]]), batch_size=16, shuffle=True, collate_fn=collate)
    dv_loader = DataLoader(NLIDataset(dv_df["evidence"].tolist(), dv_hyps, [lbl_to_id[g] for g in dv_df["gt"]]), batch_size=32, shuffle=False, collate_fn=collate)

    def eval_dev():
        mod.eval()
        preds, trues = [], []
        with torch.inference_mode():
            for b in dv_loader:
                y = b.pop("labels").numpy()
                logits = mod(**b).logits.numpy()
                preds.extend(np.argmax(logits, axis=-1).tolist())
                trues.extend(y.tolist())
        yt = [id_to_lbl[i] for i in trues]
        yp = [id_to_lbl[i] for i in preds]
        acc = accuracy_score(yt, yp)
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        return acc, f1

    acc0, f10 = eval_dev()
    print(f"Epoch 0 (Zero-Shot HealthVer Dev N={len(dv_df)}): acc={acc0:.4f}, macro_f1={f10:.4f}", flush=True)

    epochs = 2
    opt = torch.optim.AdamW(mod.parameters(), lr=3e-5, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    best_f1 = f10
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        mod.train()
        tot_loss = 0.0
        for step, b in enumerate(tr_loader, 1):
            opt.zero_grad()
            loss = mod(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
        acc_e, f1_e = eval_dev()
        print(f"Epoch {ep} ({time.perf_counter()-t0:.1f}s) | loss={tot_loss/len(tr_loader):.4f} | Dev acc={acc_e:.4f}, macro_f1={f1_e:.4f}", flush=True)
        if f1_e > best_f1:
            best_f1 = f1_e
            mod.save_pretrained(MODEL_OUT)
            tok.save_pretrained(MODEL_OUT)
            print(f"  [SAVED] New best HealthVer-NLI checkpoint (F1={best_f1:.4f}) -> {MODEL_OUT}", flush=True)


if __name__ == "__main__":
    main()
