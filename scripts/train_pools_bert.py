#!/usr/bin/env python
"""Fine-tune DistilBERT on a pools-integration training set (CPU).

IDENTICAL architecture/recipe to scripts/train_register_bert.py /
scripts/train_phase1_bert.py (distilbert-base-uncased, max_len 320, 2 epochs,
batch 16, lr 2e-5, AdamW wd 0.01, linear warmup 10%): the only thing that
varies is the training CSV (one of data/pools_train/train_*.csv).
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
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

REPO = Path(__file__).resolve().parents[1]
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
    ap.add_argument("--train-csv", required=True,
                    help="CSV with text,type columns (e.g. data/pools_train/train_b.csv)")
    ap.add_argument("--model-dir", required=True,
                    help="output dir under models/")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--resume", action="store_true",
                    help="continue from checkpoint_epoch*.pt in --model-dir if present")
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model_dir = REPO / args.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(REPO / args.train_csv)
    texts = list(df["text"].astype(str))
    labels = list(df["type"])
    # small stratified-by-shuffle validation slice from the training pool itself
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(texts))
    n_val = 400
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    tr_texts = [texts[i] for i in tr_idx]
    tr_labels = [labels[i] for i in tr_idx]
    print(f"train={len(tr_texts)} (AI={sum(np.asarray(tr_labels) == 1)}), "
          f"val={len(val_texts)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=2)
    model.to("cpu")

    tr_ds = TextDataset(tr_texts, tr_labels, tok)
    va_ds = TextDataset(val_texts, val_labels, tok)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=0)
    va_dl = DataLoader(va_ds, batch_size=32, num_workers=0)

    steps = len(tr_dl) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    # epoch-level checkpointing: survives session restarts
    start_epoch = 0
    if args.resume:
        cps = sorted(model_dir.glob("checkpoint_epoch*.pt"))
        if cps:
            ck = torch.load(cps[-1], map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start_epoch = ck["epoch"]  # number of completed epochs
            print(f"resumed from {cps[-1].name} (epochs done: {start_epoch})",
                  flush=True)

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
    for epoch in range(start_epoch, args.epochs):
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
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch + 1},
                   model_dir / f"checkpoint_epoch{epoch + 1}.pt")

    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    final = evaluate(va_dl)
    wall = (time.time() - t0) / 60
    meta = {
        "base": BASE, "max_len": MAX_LEN, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr,
        "train_csv": args.train_csv, "run_name": args.run_name or model_dir.name,
        "train_rows": len(tr_texts), "train_ai": int(sum(np.asarray(tr_labels) == 1)),
        "val_rows": len(val_texts),
        "val_metrics": final,
        "recipe": "identical to train_register_bert.py / train_phase1_bert.py",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "wall_minutes": round(wall, 1),
        "resumed_from_epoch": start_epoch if args.resume else None,
        "artifact": str(model_dir),
    }
    with open(model_dir / "training_metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
