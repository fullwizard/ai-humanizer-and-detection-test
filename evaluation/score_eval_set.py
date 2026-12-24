#!/usr/bin/env python
"""Score one or more eval sets with the trained baseline and dump the scores.

Writes JSONL {"id", "score"} next to the report so the scores can be replayed
through the calibration harness (e.g. with --thresholds from another run)
without re-training.

Usage:
    .venv/bin/python evaluation/score_eval_set.py \
        --eval-set data/phase0/eval_sets/esl_human.jsonl \
        --output evaluation/results/baseline_scores_esl_human.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    sys_path_hack()
    from evaluation.baseline import train_baseline
    from evaluation.harness import load_eval_set

    trained = train_baseline(verbose=True)
    pipeline = trained["pipeline"]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for set_path in args.eval_set:
            data = load_eval_set(set_path)
            scores = pipeline.predict_proba(data["texts"])[:, 1]
            for i, s in zip(data["ids"], scores):
                fh.write(json.dumps({"id": i, "score": float(s),
                                     "eval_set": set_path}) + "\n")
            print(f"{set_path}: scored {len(scores)} docs "
                  f"(mean AI prob {float(np.mean(scores)):.4f})")
    print(f"scores written to {out}")
    return 0


def sys_path_hack() -> None:
    import sys
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


if __name__ == "__main__":
    raise SystemExit(main())
