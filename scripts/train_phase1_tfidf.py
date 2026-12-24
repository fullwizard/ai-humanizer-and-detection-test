#!/usr/bin/env python
"""Train the Phase-1 TF-IDF detector variants.

All three use the notebook's word_char_model recipe verbatim (word 1-2gram +
char 3-5gram TF-IDF, min_df=3, sublinear_tf, union -> LogisticRegression,
max_iter=1000):

  baseline-replica  Combined_Dataset.csv 50% train half (random_state=0) only
                    — sanity check against the recorded 0.551 AUC.
  phase1-only       data/phase1/dataset.csv only (mirror pairs).
  phase1-combined   Combined train half + the full phase-1 mirror dataset
                    — the headline Phase-1 model.

Saved artifacts (joblib) go to models/ with a JSON metadata sidecar.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "models"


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


def heldout_metrics(model, X, y) -> dict:
    probs = model.predict_proba(X)[:, 1]
    pred = probs >= 0.5
    y = np.asarray(y)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    return {
        "accuracy_at_0_5": float((pred == (y == 1)).mean()),
        "ai_f1_at_0_5": float(f1),
        "roc_auc": float(np.nan) if len(np.unique(y)) < 2 else float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"])
            .roc_auc_score(y, probs)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    comb = pd.read_csv(REPO / "Combined_Dataset.csv")
    p1 = pd.read_csv(REPO / "data" / "phase1" / "dataset.csv")
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        comb["text"], comb["type"], test_size=0.5, random_state=0,
        stratify=comb["type"])

    variants = {}
    if not args.skip_baseline:
        variants["baseline-replica"] = (Xc_tr, yc_tr, Xc_te, yc_te)
    variants["phase1-only"] = (
        p1["text"], p1["type"], Xc_te, yc_te)
    variants["phase1-combined"] = (
        pd.concat([Xc_tr, p1["text"]], ignore_index=True),
        pd.concat([pd.Series(yc_tr), p1["type"]], ignore_index=True),
        Xc_te, yc_te)

    summary = {}
    for name, (X_tr, y_tr, X_te, y_te) in variants.items():
        print(f"=== {name}: {len(X_tr)} train rows "
              f"(AI={int(np.sum(np.asarray(y_tr) == 1))}) ===", flush=True)
        model = build_pipeline()
        model.fit(list(X_tr), list(y_tr))
        held = heldout_metrics(model, list(X_te), list(y_te))
        print(f"  held-out Combined half: {held}", flush=True)
        slug = name.replace("-", "_")
        path = MODEL_DIR / f"phase1_tfidf_{slug}.joblib"
        joblib.dump(model, path, compress=3)
        size_mb = path.stat().st_size / 1e6
        summary[name] = {"train_rows": int(len(X_tr)),
                         "train_ai_rows": int(np.sum(np.asarray(y_tr) == 1)),
                         "heldout_combined_half": held,
                         "artifact": str(path.relative_to(REPO)),
                         "size_mb": round(size_mb, 1)}
        print(f"  saved {path} ({size_mb:.1f} MB)", flush=True)

    meta = {
        "recipe": "word TF-IDF (1,2) + char TF-IDF (3,5), min_df=3, "
                  "sublinear_tf, union -> LogisticRegression(max_iter=1000)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "variants": summary,
    }
    (MODEL_DIR / "phase1_tfidf_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
