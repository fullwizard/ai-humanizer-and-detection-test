#!/usr/bin/env python
"""Fine-tune DistilBERT on the Phase-1 combined training set (CPU).

Train set = Combined_Dataset 50% train half (random_state=0, the baseline's
own split) + the full phase-1 mirror dataset (human pool + AI mirrors),
matching the phase1-combined TF-IDF variant.

Saved as a full transformer directory (models/phase1_distilbert/) loadable
with AutoTokenizer/AutoModelForSequenceClassification.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "models" / "phase1_distilbert"
BASE = "distilbert-base-uncased"
MAX_LEN = 320


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN,
                             padding="max_length", return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "labels": self.labels[i]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    comb = pd.read_csv(REPO / "Combined_Dataset.csv")
    p1 = pd.read_csv(REPO / "data" / "phase1" / "dataset.csv")
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        comb["text"], comb["type"], test_size=0.5, random_state=0,
        stratify=comb["type"])
    texts = list(Xc_tr) + list(p1["text"])
    labels = list(yc_tr) + list(p1["type"])
    # small stratified validation slice from the phase-1 pool itself
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(texts))
    n_val = 400
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    tr_texts = [texts[i] for i in tr_idx]
    tr_labels = [labels[i] for i in tr_idx]
    print(f"train={len(tr_texts)} (AI={sum(np.asarray(tr_labels)==1)}), "
          f"val={len(val_texts)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=2)
    device = "cpu"
    model.to(device)

    tr_ds = TextDataset(tr_texts, tr_labels, tok)
    va_ds = TextDataset(val_texts, val_labels, tok)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=0)
    va_dl = DataLoader(va_ds, batch_size=32, num_workers=0)

    steps = len(tr_dl) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    def evaluate(loader):
        model.eval()
        probs, ys = [], []
        with torch.no_grad():
            for batch in loader:
                out = model(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"])
                probs.extend(torch.softmax(out.logits, -1)[:, 1].tolist())
                ys.extend(batch["labels"].tolist())
        probs = np.array(probs)
        ys = np.array(ys)
        from sklearn.metrics import roc_auc_score
        return {"val_roc_auc": float(roc_auc_score(ys, probs)),
                "val_acc_0.5": float(((probs >= .5) == (ys == 1)).mean())}

    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for batch in tr_dl:
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += float(out.loss)
            step += 1
            if step % 50 == 0:
                print(f"  epoch {epoch+1} step {step}/{steps} "
                      f"loss={running/50:.4f} "
                      f"({(time.time()-t0)/step:.1f}s/step)", flush=True)
                running = 0.0
        print(f"epoch {epoch+1} done: {evaluate(va_dl)}", flush=True)

    model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    final = evaluate(va_dl)
    meta = {
        "base": BASE, "max_len": MAX_LEN, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr,
        "train_rows": len(tr_texts), "train_ai": int(sum(np.asarray(tr_labels) == 1)),
        "val_rows": len(val_texts),
        "train_composition": "Combined_Dataset 50% train half (random_state=0) "
                             "+ full data/phase1/dataset.csv",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "wall_minutes": round((time.time() - t0) / 60, 1),
        "final": final,
        "artifact": str(MODEL_DIR.relative_to(REPO)),
    }
    (MODEL_DIR / "training_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
