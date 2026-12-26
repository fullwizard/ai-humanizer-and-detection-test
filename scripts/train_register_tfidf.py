#!/usr/bin/env python
"""Train the register-robustness TF-IDF detector: identical recipe to
scripts/train_phase1_tfidf.py, with the register-diverse data added.

Variants:
  register-combined  Combined train half + phase-1 mirrors + register dataset
  register-only      register dataset alone (diagnostic)

Artifact: models/register_tfidf.joblib + metadata sidecar.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_phase1_tfidf import build_pipeline, heldout_metrics  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "models"


def main() -> int:
    comb = pd.read_csv(REPO / "Combined_Dataset.csv")
    p1 = pd.read_csv(REPO / "data" / "phase1" / "dataset.csv")
    reg = pd.read_csv(REPO / "data" / "register" / "dataset.csv")
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        comb["text"], comb["type"], test_size=0.5, random_state=0,
        stratify=comb["type"])

    variants = {
        "register-combined": (
            pd.concat([Xc_tr, p1["text"], reg["text"]], ignore_index=True),
            pd.concat([pd.Series(yc_tr), p1["type"], reg["type"]],
                      ignore_index=True),
        ),
        "register-only": (reg["text"], reg["type"]),
    }

    summary = {}
    for name, (X_tr, y_tr) in variants.items():
        print(f"=== {name}: {len(X_tr)} train rows "
              f"(AI={int(np.sum(np.asarray(y_tr) == 1))}) ===", flush=True)
        model = build_pipeline()
        model.fit(list(X_tr), list(y_tr))
        held = heldout_metrics(model, list(Xc_te), list(yc_te))
        print(f"  held-out Combined half: {held}", flush=True)
        if name == "register-combined":
            path = MODEL_DIR / "register_tfidf.joblib"
            joblib.dump(model, path, compress=3)
            summary[name] = {"train_rows": int(len(X_tr)),
                             "train_ai_rows": int(np.sum(np.asarray(y_tr) == 1)),
                             "heldout_combined_half": held,
                             "artifact": str(path.relative_to(REPO)),
                             "size_mb": round(path.stat().st_size / 1e6, 1)}
    meta = {
        "recipe": "identical to train_phase1_tfidf.py (word 1-2 + char 3-5 "
                  "TF-IDF, min_df=3, sublinear_tf, union -> LR)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "variants": summary,
    }
    (MODEL_DIR / "register_tfidf_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
