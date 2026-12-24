"""Cross-pipeline detection experiment on the MULTI-PIPELINE dataset.

Detector: TF-IDF (word 1-2 grams) + logistic regression, CPU only, fixed seed.

1. Baseline  - train on ONE pipeline + 150 humans, test on a DIFFERENT
               pipeline + 150 disjoint humans. Reported over all ordered
               pipeline pairs (train != test).
2. LOPO      - leave-one-pipeline-out: train on the other 9 pipelines +
               humans (balanced 1350 vs 1350), test on the held-out pipeline
               + 150 humans. Per-pipeline accuracy + mean.
3. In-dist   - diagnostic: train/test on disjoint halves of the SAME pipeline
               (the ceiling that single-pipeline training reaches in-domain).

Class sizes are balanced in every fold, train and test never share a text
(asserted), and every draw is seeded (seed 42).

    python scripts/experiment_multipipeline.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp_genlib as M  # noqa: E402

DATASET_CSV = "data/multipipeline/dataset.csv"
OUT_JSON = "data/multipipeline/results.json"
SEED = 42
BASELINE_TEST_N = 150          # 75 abstracts + 75 stories per side
LOPO_TEST_N = 150


def make_detector(seed: int = SEED):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        lowercase=True),
        LogisticRegression(max_iter=2000, alpha=0.1, random_state=seed))


def check_disjoint(train_texts: list, test_texts: list, label: str) -> None:
    tr = {M.norm(t) for t in train_texts}
    te = {M.norm(t) for t in test_texts}
    overlap = tr & te
    if overlap:
        raise AssertionError(f"{label}: {len(overlap)} train/test text overlaps, "
                             f"e.g. {sorted(overlap)[0][:80]}")


def run_fold(train_texts: list, train_y: list, test_texts: list, test_y: list,
             seed: int = SEED, label: str = "fold") -> float:
    assert len(train_texts) == len(train_y) and len(test_texts) == len(test_y)
    n_pos_tr = sum(train_y) / max(len(train_y), 1)
    n_pos_te = sum(test_y) / max(len(test_y), 1)
    assert 0.45 < n_pos_tr < 0.55 and 0.45 < n_pos_te < 0.55, \
        f"{label}: classes not balanced (train {n_pos_tr:.2f}, test {n_pos_te:.2f})"
    check_disjoint(train_texts, test_texts, label)
    clf = make_detector(seed)
    clf.fit(train_texts, train_y)
    return float(clf.score(test_texts, test_y))


def draw_humans(pool_abs: list, pool_story: list, n_test: int, n_train: int,
                seed: int) -> tuple:
    """Sample n_test then n_train humans, half per source, disjoint.

    Returns (train_texts, test_texts). Deterministic in seed; pools are shared
    across folds so the draw excludes nothing globally - only within the fold.
    """
    rng = np.random.default_rng(seed)

    def draw(pool: list, k: int, used: set) -> list:
        idx = rng.permutation(len(pool))
        out = []
        for i in idx:
            t = pool[int(i)]
            if M.norm(t) in used:
                continue
            used.add(M.norm(t))
            out.append(t)
            if len(out) == k:
                break
        if len(out) < k:
            raise RuntimeError(f"human pool exhausted: wanted {k}, got {len(out)}")
        return out

    used = set()
    test = draw(pool_abs, n_test // 2, used) + draw(pool_story, n_test // 2, used)
    train = (draw(pool_abs, n_train // 2, used)
             + draw(pool_story, n_train // 2, used))
    return train, test


def load_data(dataset_csv: str) -> tuple:
    df = pd.read_csv(dataset_csv)
    ai = df[df["type"] == 1]
    hum = df[df["type"] == 0]
    by_pipeline = {slug: g["text"].astype(str).tolist()
                   for slug, g in ai.groupby("pipeline")}
    pool_abs = [t for t, s in zip(hum["text"].astype(str), hum["source"])
                if "abstract" in str(s)]
    pool_story = [t for t, s in zip(hum["text"].astype(str), hum["source"])
                  if "abstract" not in str(s)]
    return by_pipeline, pool_abs, pool_story


def baseline(by_pipeline: dict, pool_abs: list, pool_story: list,
             test_n: int, seed: int = SEED) -> dict:
    """All ordered (train pipeline, test pipeline) pairs."""
    slugs = sorted(by_pipeline)
    rows = []
    for a in slugs:
        for b in slugs:
            if a == b:
                continue
            i, j = slugs.index(a), slugs.index(b)
            hum_train, hum_test = draw_humans(pool_abs, pool_story,
                                              test_n, test_n,
                                              seed + 100 * i + j)
            acc = run_fold(by_pipeline[a] + hum_train, [1] * len(by_pipeline[a]) + [0] * len(hum_train),
                           by_pipeline[b] + hum_test, [1] * len(by_pipeline[b]) + [0] * len(hum_test),
                           label=f"baseline {a}->{b}")
            rows.append({"train": a, "test": b, "accuracy": acc})
    accs = np.array([r["accuracy"] for r in rows])
    return {"pairs": rows, "mean": float(accs.mean()),
            "std": float(accs.std()), "n_pairs": len(rows)}


def lopo(by_pipeline: dict, pool_abs: list, pool_story: list,
         test_n: int, seed: int = SEED) -> dict:
    """Leave-one-pipeline-out: train on the other 9 + balanced humans."""
    slugs = sorted(by_pipeline)
    rows = []
    for i, held in enumerate(slugs):
        train_slugs = [s for s in slugs if s != held]
        train_ai = [t for s in train_slugs for t in by_pipeline[s]]
        hum_train, hum_test = draw_humans(pool_abs, pool_story,
                                          test_n, len(train_ai),
                                          seed + 1000 + i)
        acc = run_fold(train_ai + hum_train, [1] * len(train_ai) + [0] * len(hum_train),
                       by_pipeline[held] + hum_test,
                       [1] * len(by_pipeline[held]) + [0] * len(hum_test),
                       label=f"lopo held={held}")
        rows.append({"held_out": held, "n_train_ai": len(train_ai),
                     "accuracy": acc})
        print(f"  LOPO held_out={held:24s} acc={acc:.3f}", flush=True)
    accs = np.array([r["accuracy"] for r in rows])
    return {"per_pipeline": rows, "mean": float(accs.mean()),
            "std": float(accs.std()), "n_folds": len(rows)}


def in_distribution(by_pipeline: dict, pool_abs: list, pool_story: list,
                    seed: int = SEED) -> dict:
    """Diagnostic ceiling: split each pipeline in halves, train+test on it."""
    rng = np.random.default_rng(seed)
    rows = []
    for slug, texts in sorted(by_pipeline.items()):
        texts = sorted(texts)                 # stable order before split
        idx = rng.permutation(len(texts))
        half = len(texts) // 2
        tr = [texts[int(i)] for i in idx[:half]]
        te = [texts[int(i)] for i in idx[half:]]
        hum_train, hum_test = draw_humans(pool_abs, pool_story, len(te),
                                          len(tr), seed + 77 + len(rows))
        acc = run_fold(tr + hum_train, [1] * len(tr) + [0] * len(hum_train),
                       te + hum_test, [1] * len(te) + [0] * len(hum_test),
                       label=f"in-dist {slug}")
        rows.append({"pipeline": slug, "accuracy": acc})
    return {"per_pipeline": rows,
            "mean": float(np.mean([r["accuracy"] for r in rows]))}


def mixed_size_matched(by_pipeline: dict, pool_abs: list, pool_story: list,
                       test_n: int, n_train_ai: int, n_seeds: int = 5,
                       seed: int = SEED) -> dict:
    """Diversity control for the LOPO-vs-baseline comparison.

    Same held-out test as LOPO, but training uses only n_train_ai AI texts,
    drawn evenly across the OTHER 9 pipelines (so train-set size matches the
    single-pipeline baseline when n_train_ai = 150, while the text sources are
    pipeline-diverse). Isolates 'many pipelines' from 'more data'.
    """
    slugs = sorted(by_pipeline)
    rng = np.random.default_rng(seed)
    rows = []
    for i, held in enumerate(slugs):
        train_slugs = [s for s in slugs if s != held]
        per = n_train_ai // len(train_slugs)
        accs = []
        for k in range(n_seeds):
            train_ai = []
            for s in train_slugs:
                pool = sorted(by_pipeline[s])
                pick = rng.choice(len(pool), size=per, replace=False)
                train_ai.extend(pool[int(j)] for j in pick)
            hum_train, hum_test = draw_humans(pool_abs, pool_story, test_n,
                                              len(train_ai),
                                              seed + 3000 + 50 * i + k)
            acc = run_fold(train_ai + hum_train,
                           [1] * len(train_ai) + [0] * len(hum_train),
                           by_pipeline[held] + hum_test,
                           [1] * len(by_pipeline[held]) + [0] * len(hum_test),
                           label=f"mixed-n{n_train_ai} held={held} seed={k}")
            accs.append(acc)
        rows.append({"held_out": held, "n_train_ai": len(train_ai),
                     "n_seeds": n_seeds, "mean": float(np.mean(accs)),
                     "std": float(np.std(accs))})
        print(f"  mixed-n{n_train_ai} held_out={held:24s} "
              f"acc={rows[-1]['mean']:.3f} (std {rows[-1]['std']:.3f})",
              flush=True)
    all_accs = np.array([r["mean"] for r in rows])
    return {"per_pipeline": rows, "n_train_ai": n_train_ai,
            "mean": float(all_accs.mean()), "std": float(all_accs.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET_CSV)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--test-n", type=int, default=BASELINE_TEST_N)
    args = ap.parse_args()

    by_pipeline, pool_abs, pool_story = load_data(args.dataset)
    sizes = {s: len(v) for s, v in by_pipeline.items()}
    print(f"pipelines: {sizes}")
    print(f"human pool: {len(pool_abs)} abstracts, {len(pool_story)} stories")
    small = {s: n for s, n in sizes.items() if n < args.test_n}
    if small:
        print(f"WARNING pipelines with < {args.test_n} texts: {small}")

    print("Baseline (train 1 pipeline -> test other pipeline), all ordered pairs...",
          flush=True)
    base = baseline(by_pipeline, pool_abs, pool_story, args.test_n)
    print(f"  baseline mean={base['mean']:.3f} std={base['std']:.3f} "
          f"over {base['n_pairs']} pairs", flush=True)

    print("LOPO (train other 9 -> test held-out)...", flush=True)
    lo = lopo(by_pipeline, pool_abs, pool_story, args.test_n)
    print(f"  LOPO mean={lo['mean']:.3f} std={lo['std']:.3f}", flush=True)

    print("Size-matched diversity control (train 150 AI mixed over 9 pipelines "
          "-> test held-out)...", flush=True)
    mx = mixed_size_matched(by_pipeline, pool_abs, pool_story, args.test_n,
                            n_train_ai=args.test_n)
    print(f"  mixed-n{args.test_n} mean={mx['mean']:.3f} std={mx['std']:.3f}",
          flush=True)

    print("In-distribution diagnostic...", flush=True)
    ind = in_distribution(by_pipeline, pool_abs, pool_story)
    print(f"  in-dist mean={ind['mean']:.3f}", flush=True)

    results = {
        "detector": "TfidfVectorizer(word 1-2, min_df=2, sublinear_tf) + "
                    "LogisticRegression(alpha=0.1, max_iter=2000), seed 42",
        "test_n_per_side": args.test_n,
        "pipeline_sizes": sizes,
        "baseline": base,
        "lopo": lo,
        "mixed_size_matched": mx,
        "in_distribution": ind,
        "lopo_minus_baseline": lo["mean"] - base["mean"],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")
    print(f"\nANSWER: baseline(single-pipeline) mean={base['mean']:.3f} | "
          f"mixed-150(diverse, size-matched) mean={mx['mean']:.3f} | "
          f"LOPO(multi-pipeline, full data) mean={lo['mean']:.3f} | "
          f"delta(LOPO-baseline)={lo['mean'] - base['mean']:+.3f} | "
          f"delta(mixed-baseline)={mx['mean'] - base['mean']:+.3f}")


if __name__ == "__main__":
    main()
