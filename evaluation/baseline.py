#!/usr/bin/env python
"""Baseline detector for phase 0: word+char TF-IDF -> LogisticRegression.

Replicates the `word_char_model` cell of detectorv2.ipynb exactly:

    make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
    ) + LogisticRegression(max_iter=1000)

Trained on the 50% stratified train half of Combined_Dataset.csv (random_state=0,
the notebook's own split); the other half is held out. The FROZEN eval sets in
data/phase0/eval_sets/ were deduped against the ENTIRE Combined_Dataset.csv
(human and AI halves) by the builder, so no frozen document appears in training.

Usage (from the repo root):
    .venv/bin/python evaluation/baseline.py \
        --eval-set data/phase0/eval_sets/<genre>.jsonl [repeatable] \
        --output evaluation/results/baseline_wordchar_lr.json \
        --freeze evaluation/results/baseline_wordchar_lr_thresholds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union

REPO = Path(__file__).resolve().parents[1]

MODEL_NAME = "baseline-wordchar-tfidf-lr"


def build_pipeline() -> make_pipeline:
    """The notebook's word+char TF-IDF logistic regression, verbatim."""
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
            TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3,
                            sublinear_tf=True),
        ),
        LogisticRegression(max_iter=1000),
    )


def train_baseline(csv_path: Path | None = None, verbose: bool = True) -> dict:
    """Train on the stratified 50% train half of Combined_Dataset.csv.

    Returns {"pipeline", "train_rows", "heldout_rows", "heldout_report"}.
    The held-out half is reported for continuity with the notebook but is NOT
    the frozen evaluation: that happens through the calibration harness.
    """
    csv_path = csv_path or REPO / "Combined_Dataset.csv"
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"training corpus: {csv_path.name} ({len(df)} rows)", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["type"], test_size=0.5, random_state=0, stratify=df["type"])

    model = build_pipeline()
    model.fit(X_train, y_train)
    heldout_probs = model.predict_proba(X_test)[:, 1]
    heldout_pred = heldout_probs >= 0.5
    y_arr = np.asarray(y_test)
    heldout = {
        "accuracy_at_0_5": float((heldout_pred == (y_arr == 1)).mean()),
        "ai_f1_at_0_5": _f1(y_arr, heldout_pred),
        "roc_auc": float(_auc(y_arr, heldout_probs)),
    }
    if verbose:
        print(f"held-out half (notebook split): {heldout}", flush=True)
    return {
        "pipeline": model,
        "train_rows": int(len(X_train)),
        "heldout_rows": int(len(X_test)),
        "heldout_report": heldout,
        "training_csv": str(csv_path),
        "split": "train_test_split(test_size=0.5, random_state=0, stratify=type)",
    }


def _f1(labels: np.ndarray, pred_pos: np.ndarray) -> float:
    labels = labels == 1
    tp = int(np.sum(pred_pos & labels))
    fp = int(np.sum(pred_pos & ~labels))
    fn = int(np.sum(~pred_pos & labels))
    return 0.0 if tp == 0 else float(2 * tp / (2 * tp + fp + fn))


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(labels, scores)


def score_texts(texts: list[str]) -> np.ndarray:
    """AI probability per text (re-trains the baseline; kept for parity with
    detectors that expose a callable). Prefer calling train_baseline() once
    and using pipeline.predict_proba yourself."""
    trained = train_baseline(verbose=False)
    return trained["pipeline"].predict_proba(texts)[:, 1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python evaluation/baseline.py",
        description="Train and honestly evaluate the word+char TF-IDF LR "
                    "baseline through the phase-0 calibration harness.")
    parser.add_argument("--eval-set", action="append", required=True)
    parser.add_argument("--output", default="evaluation/results/baseline_wordchar_lr.json")
    parser.add_argument("--freeze", default=None,
                        help="persist fixed-FPR thresholds to this JSON file")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(REPO))
    from evaluation import harness

    trained = train_baseline(verbose=True)
    pipeline = trained["pipeline"]

    def score(batch: list[str]) -> np.ndarray:
        return pipeline.predict_proba(batch)[:, 1]

    reports = []
    pooled_scores, pooled_labels, pooled_genres, pooled_lengths = [], [], [], []
    for set_path in args.eval_set:
        data = harness.load_eval_set(set_path)
        scores = np.asarray(score(data["texts"]), dtype=float)
        report = harness.evaluate_scores(
            MODEL_NAME, scores, data["labels"], data["genres"],
            data["lengths_words"], eval_set_name=str(set_path))
        reports.append(report)
        pooled_scores.extend(scores.tolist())
        pooled_labels.extend(data["labels"])
        pooled_genres.extend(data["genres"])
        pooled_lengths.extend(data["lengths_words"])
        fpr01 = report.fixed_fpr["0.01"]["global"]
        fpr05 = report.fixed_fpr["0.05"]["global"]
        auc = "-" if report.roc_auc is None else f"{report.roc_auc:.4f}"
        rec1 = "-" if fpr01["recall"] is None else f"{fpr01['recall']:.4f}"
        rec5 = "-" if fpr05["recall"] is None else f"{fpr05['recall']:.4f}"
        print(f"{set_path}: n={report.n} auc={auc} "
              f"fpr@1%={fpr01['fpr']:.4f} rec@1%={rec1} "
              f"rec@5%={rec5}", flush=True)

    pooled = harness.evaluate_scores(
        MODEL_NAME, pooled_scores, pooled_labels, pooled_genres,
        pooled_lengths,
        eval_set_name="pooled(" + ", ".join(Path(p).name for p in args.eval_set) + ")")
    reports.append(pooled)
    fpr01 = pooled.fixed_fpr["0.01"]["global"]
    fpr05 = pooled.fixed_fpr["0.05"]["global"]
    print(f"POOLED ({len(reports) - 1} sets): n={pooled.n} "
          f"auc={pooled.roc_auc:.4f} fpr@1%={fpr01['fpr']:.4f} "
          f"rec@1%={fpr01['recall']:.4f} rec@5%={fpr05['recall']:.4f}",
          flush=True)

    if args.freeze:
        harness.store_thresholds(
            pooled, args.freeze,
            extra={"eval_sets": [str(p) for p in args.eval_set],
                   "training": {k: trained[k] for k in
                                ("train_rows", "heldout_rows", "heldout_report",
                                 "training_csv", "split")}})

    payload = {
        "detector": MODEL_NAME,
        "training": {k: trained[k] for k in ("train_rows", "heldout_rows",
                                             "heldout_report", "training_csv",
                                             "split")},
        "reports": [r.to_dict() for r in reports],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"report written to {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
