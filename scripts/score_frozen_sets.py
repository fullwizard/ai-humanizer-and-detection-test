#!/usr/bin/env python
"""Score every frozen Phase-0 eval set with a saved Phase-1 detector.

Writes data/phase1/scores/<slug>.jsonl with {"id", "score"} per text, aligned
by the eval sets' own ids, ready for evaluation/harness.py --scores.

Detectors:
    tfidf_phase1_combined | tfidf_phase1_only | tfidf_baseline_replica
        joblib pipelines from scripts/train_phase1_tfidf.py
    distilbert_phase1
        fine-tuned transformer dir models/phase1_distilbert/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "phase0" / "eval_sets"
SCORES = REPO / "data" / "phase1" / "scores"

JOBLIB = {
    "tfidf_baseline_replica": "models/phase1_tfidf_baseline_replica.joblib",
    "tfidf_phase1_only": "models/phase1_tfidf_phase1_only.joblib",
    "tfidf_phase1_combined": "models/phase1_tfidf_phase1_combined.joblib",
}


def get_scorer(slug: str):
    if slug in JOBLIB:
        import joblib
        model = joblib.load(REPO / JOBLIB[slug])

        def score(texts, _m=model):
            return _m.predict_proba(texts)[:, 1]
        return score
    if slug == "distilbert_phase1":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        d = REPO / "models" / "phase1_distilbert"
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d)
        model.eval()
        torch.set_num_threads(max(4, torch.get_num_threads()))

        def score(texts, _m=model, _t=tok):
            out = []
            for i in range(0, len(texts), 32):
                batch = texts[i:i + 32]
                enc = _t(batch, truncation=True, max_length=320,
                         padding=True, return_tensors="pt")
                with torch.no_grad():
                    logits = _m(**enc).logits
                out.extend(torch.softmax(logits, -1)[:, 1].tolist())
            return np.array(out)
        return score
    raise ValueError(f"unknown detector slug {slug}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True,
                    help="tfidf_baseline_replica | tfidf_phase1_only | "
                         "tfidf_phase1_combined | distilbert_phase1")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    scorer = get_scorer(args.detector)
    SCORES.mkdir(parents=True, exist_ok=True)
    out_path = SCORES / f"{args.detector}.jsonl"
    n = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for path in sorted(EVAL.glob("*.jsonl")):
            texts, ids = [], []
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    ids.append(rec["id"])
                    texts.append(rec["text"])
            scores = scorer(texts)
            for i, s in zip(ids, scores):
                out.write(json.dumps({"id": i, "score": float(s)}) + "\n")
            print(f"{path.name}: {len(ids)} scored", flush=True)
            n += len(ids)
    print(f"wrote {n} scores to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
