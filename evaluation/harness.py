"""Fixed-FPR calibration harness for AI-text detectors.

Every detector in this project is judged through this module, never through
held-out accuracy alone. A detector is either

- a callable ``score_fn(list[str]) -> array`` returning AI probabilities
  in [0, 1] for a batch of texts, or
- precomputed per-text scores (e.g. exported by another environment).

The headline numbers are measured at FIXED false-positive rates of 1% and 5%:
the threshold is picked on the negative (human) score distribution so the
realized FPR stays <= target, and recall/precision on the AI class are then
measured at that threshold. This is reported globally, per-genre, and per
length bin (<200 / 200-400 / >400 words).

Thresholds can be persisted with :func:`store_thresholds` (CLI ``--freeze``)
and reloaded with :func:`load_thresholds` (CLI ``--thresholds``) so that a
detector evaluated once can be replayed at the exact same operating points.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

FIXED_FPRS = (0.01, 0.05)
DEFAULT_POSITIVE_LABEL = 1  # 1 = AI-generated, 0 = human


# ---------------------------------------------------------------------------
# Length handling
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    """Number of whitespace-delimited tokens with at least one alphanumeric char."""
    return sum(1 for tok in text.split() if any(c.isalnum() for c in tok))


def length_bin(n_words: int) -> str:
    """Bin a word count into one of the three reporting bins."""
    if n_words < 200:
        return "<200"
    if n_words <= 400:
        return "200-400"
    return ">400"


LENGTH_BINS = ("<200", "200-400", ">400")


# ---------------------------------------------------------------------------
# Threshold selection at fixed FPR
# ---------------------------------------------------------------------------

def threshold_for_fpr(negative_scores: Sequence[float], target_fpr: float) -> float:
    """Smallest score threshold t such that mean(negative_scores >= t) <= target_fpr.

    Scores are compared with ``>=``, so ties matter: a plain quantile can sit
    exactly on a mass of equal negative scores and blow past the target FPR.
    This walks the distinct negative values and returns the smallest one whose
    realized FPR respects the cap; if even the maximum negative value exceeds
    the cap, the threshold is placed one float step above it (FPR = 0).
    Deterministic.
    """
    neg = np.asarray(negative_scores, dtype=float)
    neg = neg[~np.isnan(neg)]
    if neg.size == 0:
        raise ValueError("no negative scores available to pick a threshold")
    if not 0.0 < target_fpr < 1.0:
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    n = neg.size
    neg_sorted = np.sort(neg)  # searchsorted requires ascending order
    uniq = np.unique(neg)  # ascending
    n_below = np.searchsorted(neg_sorted, uniq, side="left")  # count strictly < v
    fprs = (n - n_below) / n  # mean(neg >= v), non-increasing in v
    hits = np.nonzero(fprs <= target_fpr)[0]
    if hits.size:
        return float(uniq[hits[0]])
    return float(np.nextafter(uniq[-1], np.inf))


def _rate(pred_pos: np.ndarray, truth_pos: np.ndarray, neg_pool: np.ndarray | None = None) -> dict:
    """Recall / precision / realized-FPR for boolean prediction masks.

    ``neg_pool`` is the set over which FPR is measured; defaults to the
    human-labeled items in ``truth_pos`` (all-negatives subset).
    """
    truth_pos = np.asarray(truth_pos, dtype=bool)
    pred_pos = np.asarray(pred_pos, dtype=bool)
    tp = int(np.sum(pred_pos & truth_pos))
    fp = int(np.sum(pred_pos & ~truth_pos))
    fn = int(np.sum(~pred_pos & truth_pos))
    tn = int(np.sum(~pred_pos & ~truth_pos))
    pool = ~truth_pos if neg_pool is None else np.asarray(neg_pool, dtype=bool)
    pool_fp = int(np.sum(pred_pos & pool))
    pool_tn = int(np.sum(~pred_pos & pool))
    return {
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "fpr": pool_fp / (pool_fp + pool_tn) if (pool_fp + pool_tn) else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": int(pred_pos.size),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass
class EvalReport:
    detector: str
    eval_set: str
    n: int
    n_human: int
    n_ai: int
    accuracy_at_0_5: float | None
    ai_f1_at_0_5: float | None
    roc_auc: float | None
    confusion_matrix_at_0_5: dict
    fixed_fpr: dict = field(default_factory=dict)
    thresholds_source: str = "derived-on-eval-set"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def evaluate_scores(
    detector_name: str,
    scores: Sequence[float],
    labels: Sequence[int],
    genres: Sequence[str] | None = None,
    lengths_words: Sequence[int] | None = None,
    eval_set_name: str = "-",
    frozen_thresholds: dict[float, float] | None = None,
) -> EvalReport:
    """Full report for one detector given per-text scores.

    ``frozen_thresholds`` maps target FPR -> threshold; when omitted the
    thresholds are derived on this very set's negative scores.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.shape != labels.shape:
        raise ValueError(f"scores {scores.shape} != labels {labels.shape}")
    if genres is None:
        genres = np.array(["all"] * len(labels))
    genres = np.asarray(genres)
    if lengths_words is None:
        bins = np.array(["n/a"] * len(labels))
    else:
        bins = np.asarray([length_bin(int(n)) for n in lengths_words])

    pos = labels == DEFAULT_POSITIVE_LABEL
    neg = ~pos

    finite = scores[~np.isnan(scores)]
    pred_at_half = scores >= 0.5
    cm = confusion_matrix(labels, pred_at_half.astype(int), labels=[0, 1])
    report = EvalReport(
        detector=detector_name,
        eval_set=eval_set_name,
        n=int(len(labels)),
        n_human=int(neg.sum()),
        n_ai=int(pos.sum()),
        accuracy_at_0_5=float((pred_at_half == pos).mean()) if len(labels) else None,
        ai_f1_at_0_5=_ai_f1(labels, pred_at_half),
        roc_auc=float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 and len(finite) else None,
        confusion_matrix_at_0_5={"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                 "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    )

    def breakdown(mask_by: np.ndarray | None, groups: Sequence[str] | None):
        """Fixed-FPR recall/precision overall and per group."""
        out: dict = {}
        if mask_by is None:
            return out
        for g in sorted(set(groups)):
            sub = mask_by == g
            if not sub.any():
                continue
            out[str(g)] = {}
            for target, thr in frozen.items():
                out[str(g)][f"{target:.2f}"] = _rate(scores[sub] >= thr, pos[sub])
        return out

    frozen: dict[float, float] = {}
    if frozen_thresholds:
        frozen = {float(k): float(v) for k, v in frozen_thresholds.items()}
        report.thresholds_source = "frozen"
    else:
        for target in FIXED_FPRS:
            frozen[target] = threshold_for_fpr(scores[neg], target)

    for target, thr in frozen.items():
        entry = {
            "threshold": thr,
            "global": _rate(scores >= thr, pos),
        }
        genre_bd = breakdown(genres, genres)
        bin_bd = breakdown(bins, bins)
        entry["per_genre"] = {g: v[f"{target:.2f}"] for g, v in genre_bd.items()}
        entry["per_length_bin"] = {g: v[f"{target:.2f}"] for g, v in bin_bd.items()}
        report.fixed_fpr[f"{target:.2f}"] = entry

    return report


def _ai_f1(labels: np.ndarray, pred_pos: np.ndarray) -> float | None:
    pos = labels == DEFAULT_POSITIVE_LABEL
    tp = int(np.sum(pred_pos & pos))
    fp = int(np.sum(pred_pos & ~pos))
    fn = int(np.sum(~pred_pos & pos))
    if tp == 0:
        return 0.0 if (fp or fn) else None
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec))


def evaluate_detector(
    detector_name: str,
    score_fn: Callable[[list[str]], Sequence[float]],
    texts: Sequence[str],
    labels: Sequence[int],
    genres: Sequence[str] | None = None,
    lengths_words: Sequence[int] | None = None,
    eval_set_name: str = "-",
    batch_size: int = 64,
    frozen_thresholds: dict[float, float] | None = None,
    score_fn_returns_per_text: bool = False,
) -> EvalReport:
    """Score ``texts`` with ``score_fn`` in batches, then evaluate.

    ``score_fn`` receives a list of texts and returns one AI probability per
    text (array-like). The ``evaluate_scores`` path is used for the metrics.
    """
    texts = list(texts)
    all_scores: list[float] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        out = score_fn(batch)
        vals = np.asarray(out, dtype=float).reshape(-1)
        if len(vals) != len(batch):
            raise ValueError(
                f"score_fn returned {len(vals)} scores for {len(batch)} texts"
            )
        all_scores.extend(float(v) for v in vals)
    return evaluate_scores(
        detector_name, all_scores, labels, genres, lengths_words,
        eval_set_name=eval_set_name, frozen_thresholds=frozen_thresholds,
    )


# ---------------------------------------------------------------------------
# Eval-set IO
# ---------------------------------------------------------------------------

def load_eval_set(path: str | Path) -> dict:
    """Load one frozen eval set (JSONL with text/label/genre/length_words)."""
    texts, labels, genres, lengths, ids = [], [], [], [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            texts.append(rec["text"])
            labels.append(int(rec["label"]))
            genres.append(rec.get("genre", "unknown"))
            lengths.append(rec.get("length_words", word_count(rec["text"])))
            ids.append(rec.get("id", len(ids)))
    return {"texts": texts, "labels": labels, "genres": genres,
            "lengths_words": lengths, "ids": ids}


def merge_eval_sets(datasets: Sequence[dict]) -> dict:
    """Concatenate several loaded eval sets into one pooled dataset."""
    merged = {"texts": [], "labels": [], "genres": [], "lengths_words": [],
              "ids": []}
    for data in datasets:
        for key in merged:
            merged[key].extend(data[key])
    return merged


def load_scores(path: str | Path, ids: Sequence | None = None) -> np.ndarray:
    """Load precomputed scores (JSONL lines with "score", optionally "id").

    If the file carries ids they are aligned against ``ids``; otherwise scores
    must be in eval-set order.
    """
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if records and "id" in records[0]:
        if ids is None:
            raise ValueError("scores file has ids but eval set ids were not given")
        by_id = {r["id"]: float(r["score"]) for r in records}
        return np.array([by_id[i] for i in ids], dtype=float)
    scores = np.array([float(r["score"]) for r in records], dtype=float)
    if ids is not None and len(scores) != len(ids):
        raise ValueError(
            f"{len(scores)} scores vs {len(ids)} eval items; "
            "add 'id' fields to the scores file to align explicitly"
        )
    return scores


# ---------------------------------------------------------------------------
# Threshold persistence
# ---------------------------------------------------------------------------

def store_thresholds(
    report: EvalReport,
    path: str | Path,
    extra: dict | None = None,
) -> dict:
    """Persist the fixed-FPR thresholds from a report for later reuse."""
    payload = {
        "detector": report.detector,
        "eval_set": report.eval_set,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "thresholds_source": report.thresholds_source,
        "thresholds": {k: v["threshold"] for k, v in report.fixed_fpr.items()},
        "measured": {k: {"fpr": v["global"]["fpr"], "recall": v["global"]["recall"],
                         "precision": v["global"]["precision"]}
                     for k, v in report.fixed_fpr.items()},
    }
    if extra:
        payload["extra"] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_thresholds(path: str | Path) -> dict:
    """Load thresholds previously written by :func:`store_thresholds`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "thresholds" not in payload:
        raise ValueError(f"{path} is not a stored-thresholds file")
    return payload


def _resolve_detector(spec: str) -> Callable[[list[str]], Sequence[float]]:
    """Import ``package.module:function`` and return the scoring callable."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise argparse.ArgumentTypeError(
            f"--detector expects 'package.module:function', got {spec!r}"
        )
    module = importlib.import_module(module_name)
    fn = getattr(module, attr)
    if not callable(fn):
        raise argparse.ArgumentTypeError(f"{spec!r} is not callable")
    return fn


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python evaluation/harness.py",
        description="Evaluate a detector on frozen eval sets at fixed FPR.",
    )
    parser.add_argument("--eval-set", action="append", default=[],
                        help="frozen eval set JSONL; repeat for several sets")
    parser.add_argument("--detector-name", required=True)
    parser.add_argument("--detector", default=None,
                        help="scoring callable as 'package.module:function' "
                             "(text list in, probabilities out)")
    parser.add_argument("--scores", default=None,
                        help="JSONL of precomputed scores ({'id','score'} or "
                             "aligned order)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pooled", action="store_true",
                        help="pool all --eval-set files into one evaluation: "
                             "a single threshold is chosen on all human docs "
                             "and per-genre / per-length-bin breakdowns are "
                             "measured at that one operating point")
    parser.add_argument("--freeze", default=None,
                        help="write chosen fixed-FPR thresholds to this JSON file")
    parser.add_argument("--thresholds", default=None,
                        help="reuse thresholds from a previously --freeze'd file")
    parser.add_argument("--output", default=None,
                        help="write the full report JSON here (default: stdout)")
    args = parser.parse_args(argv)

    if bool(args.detector) == bool(args.scores):
        parser.error("give exactly one of --detector or --scores")

    frozen_thresholds = None
    if args.thresholds:
        frozen_thresholds = {
            float(k): float(v)
            for k, v in load_thresholds(args.thresholds)["thresholds"].items()
        }

    reports = []
    if args.pooled:
        loaded = [load_eval_set(p) for p in args.eval_set]
        data = merge_eval_sets(loaded)
        set_name = "pooled(" + ", ".join(args.eval_set) + ")"
        if args.scores:
            scores = load_scores(args.scores, ids=data["ids"])
            report = evaluate_scores(
                args.detector_name, scores, data["labels"], data["genres"],
                data["lengths_words"], eval_set_name=set_name,
                frozen_thresholds=frozen_thresholds,
            )
        else:
            score_fn = _resolve_detector(args.detector)
            report = evaluate_detector(
                args.detector_name, score_fn, data["texts"], data["labels"],
                data["genres"], data["lengths_words"], eval_set_name=set_name,
                batch_size=args.batch_size,
                frozen_thresholds=frozen_thresholds,
            )
        reports.append(report)
    else:
        for set_path in args.eval_set:
            data = load_eval_set(set_path)
            if args.scores:
                scores = load_scores(args.scores, ids=data["ids"])
                report = evaluate_scores(
                    args.detector_name, scores, data["labels"], data["genres"],
                    data["lengths_words"], eval_set_name=str(set_path),
                    frozen_thresholds=frozen_thresholds,
                )
            else:
                score_fn = _resolve_detector(args.detector)
                report = evaluate_detector(
                    args.detector_name, score_fn, data["texts"], data["labels"],
                    data["genres"], data["lengths_words"],
                    eval_set_name=str(set_path), batch_size=args.batch_size,
                    frozen_thresholds=frozen_thresholds,
                )
            reports.append(report)

    if args.freeze:
        combined = reports[0]
        for r in reports[1:]:
            for target, entry in r.fixed_fpr.items():
                combined.fixed_fpr.setdefault(target, entry)
        store_thresholds(
            combined, args.freeze,
            extra={"eval_sets": args.eval_set,
                   "n_sets": len(reports)},
        )
        print(f"thresholds frozen to {args.freeze}", file=sys.stderr)

    payload = [r.to_dict() for r in reports]
    text = json.dumps(payload if len(payload) > 1 else payload[0], indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"report written to {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
