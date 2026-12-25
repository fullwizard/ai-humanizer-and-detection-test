#!/usr/bin/env python
"""Score a detector on every held-out family/pipeline OOD eval set.

For each data/ood/<family>/<pipeline>.csv (family AI texts + the shared
2,000-row human negative set) reports AUC, recall and precision at 1%/5% FPR
(thresholds derived from that set's own human scores — identical protocol for
every model, so champion-vs-holdout gaps are apples-to-apples) and the
mean AI probability.

Writes JSON to evaluation/results/ood/<slug>_ood.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]


def load_detector(model_dir: Path):
    import os
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "16")))
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    def score(texts):
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = tok(list(texts[i:i + 32]), truncation=True,
                          max_length=320, padding=True, return_tensors="pt")
                logits = model(**enc).logits
                probs.extend(torch.softmax(logits, -1)[:, 1].tolist())
        return np.array(probs)
    return score


def fixed_fpr(human_scores, thr_pct):
    return float(np.percentile(human_scores, 100 - thr_pct))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, help="path to model dir")
    ap.add_argument("--slug", required=True, help="output slug, e.g. pools_b or holdout_glm")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scorer = load_detector(Path(args.detector))
    results = {"detector": args.detector, "eval_sets": {}}
    for fam_dir in sorted((REPO / "data" / "ood").iterdir()):
        if not fam_dir.is_dir():
            continue
        for csv in sorted(fam_dir.glob("*.csv")):
            df = pd.read_csv(csv)
            probs = scorer(list(df["text"].astype(str)))
            ys = df["type"].values
            ai, hum = probs[ys == 1], probs[ys == 0]
            t1, t5 = fixed_fpr(hum, 1), fixed_fpr(hum, 5)
            r = {
                "n_ai": int(len(ai)), "n_human": int(len(hum)),
                "auc": float(roc_auc_score(ys, probs)),
                "recall_at_1pct_fpr": float((ai >= t1).mean()),
                "recall_at_5pct_fpr": float((ai >= t5).mean()),
                "precision_at_1pct_fpr": float((ai >= t1).sum() / max(1, (probs >= t1).sum())),
                "mean_p_ai": float(ai.mean()),
            }
            key = f"{fam_dir.name}/{csv.stem}"
            results["eval_sets"][key] = r
            print(f"{args.slug} {key}: AUC={r['auc']:.3f} "
                  f"rec@1%={r['recall_at_1pct_fpr']:.3f} rec@5%={r['recall_at_5pct_fpr']:.3f}",
                  flush=True)

    out = Path(args.out) if args.out else REPO / "evaluation" / "results" / "ood" / f"{args.slug}_ood.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
