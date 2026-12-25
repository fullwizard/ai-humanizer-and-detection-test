#!/usr/bin/env python
"""Build the pools-integration training sets (human register diversity round).

Four CSVs under data/pools_train/:

  train_a.csv          replication control: EXACTLY the PR #10 training set
                       (Combined_Dataset 50% train half, random_state=0,
                       stratified + full data/phase1/dataset.csv + full
                       data/register/dataset.csv) = 19,599 rows.
  train_b.csv          the test: train_a + 8,000 pools-human passages,
                       stratified equally across all 6 registers.
  train_c.csv          train_b + 1,479 humanized-AI hard negatives drawn from
                       data/multifamily-humanized/dataset.csv ONLY (never from
                       data/humanized/dataset.csv, which is the frozen
                       humanized robustness probe — training on it would
                       contaminate the eval).
  train_b_matched.csv  size-matched attribution arm: same total rows and class
                       counts as train_a (AI side identical); the human side
                       keeps half of train_a's register-round human rows and
                       fills the other half with pools-human, so the ONLY
                       difference vs (a) is where the human text comes from.

Dedup: normalized 8-word shingles (code identical to
scripts/build_register_dataset.py) against the FROZEN phase-0 eval sets,
Combined_Dataset.csv, the phase-1 dataset, the register dataset and the
multifamily-humanized rows — plus cross-source within this build. The pools
were already deduped the same way at ingestion; this re-verifies.

Outputs data/pools_train/manifest.json with exact composition.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "phase0" / "eval_sets"
POOLS = REPO / "data" / "pools"
OUT = REPO / "data" / "pools_train"
SEED = 20221231
SHINGLE_N = 8
POOLS_HUMAN_N = 8000
REGISTERS = ["literary", "encyclopedic", "academic", "qa_technical",
             "casual_messy", "web_misc"]

# normalized-8-word-shingle dedup, verbatim from scripts/build_register_dataset.py


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def shingles(text: str, n: int = SHINGLE_N) -> set[bytes]:
    words = norm(text).split()
    if len(words) < n:
        return set()
    return {hashlib.md5(" ".join(words[i:i + n]).encode("utf-8")).digest()[:8]
            for i in range(len(words) - n + 1)}


class Dedup:
    def __init__(self):
        self.seen: set[bytes] = set()
        self.dropped = Counter()

    def add_corpus(self, texts, name: str) -> None:
        for t in texts:
            self.seen |= shingles(t)

    def fresh(self, text: str, name: str) -> bool:
        sh = shingles(text)
        if sh and (sh & self.seen):
            self.dropped[name] += 1
            return False
        self.seen |= sh
        return True


def pr10_base() -> pd.DataFrame:
    """The exact PR #10 training pool (see scripts/train_register_bert.py)."""
    comb = pd.read_csv(REPO / "Combined_Dataset.csv")
    p1 = pd.read_csv(REPO / "data" / "phase1" / "dataset.csv")
    reg = pd.read_csv(REPO / "data" / "register" / "dataset.csv")
    Xc_tr, _Xc_te, yc_tr, _yc_te = train_test_split(
        comb["text"], comb["type"], test_size=0.5, random_state=0,
        stratify=comb["type"])
    a = pd.DataFrame({"text": list(Xc_tr) + list(p1["text"]) + list(reg["text"]),
                      "type": list(yc_tr) + list(p1["type"]) + list(reg["type"])})
    a["source"] = ["combined"] * len(Xc_tr) + list(p1["source"]) + list(reg["source"])
    a["model"] = ["combined"] * len(Xc_tr) + list(p1["model"]) + list(reg["model"])
    a["register"] = (["combined"] * len(Xc_tr) + ["phase1"] * len(p1)
                     + list(reg["register"]))
    return a


def load_pools() -> pd.DataFrame:
    rows = []
    for rname in REGISTERS:
        path = POOLS / rname / "passages.jsonl"
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    df = pd.DataFrame(rows)[["text", "register"]]
    return df


def stratified_pools_sample(fresh: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    per = n // len(REGISTERS)
    parts = []
    for rname in REGISTERS:
        sub = fresh[fresh.register == rname]
        take = min(per, len(sub))
        parts.append(sub.sample(n=take, random_state=rng))
    out = pd.concat(parts, ignore_index=True)
    out["type"] = 0
    out["source"] = "pools"
    out["model"] = "human"
    return out[["text", "type", "source", "model", "register"]]


def main() -> int:
    rng = np.random.RandomState(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    a = pr10_base()
    print(f"PR#10 base: {len(a)} rows (AI={int((a['type'] == 1).sum())})", flush=True)

    # ---- dedup reference: frozen eval sets + full training corpora ----
    dedup = Dedup()
    eval_texts = []
    for p in sorted(EVAL.glob("*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    eval_texts.append(json.loads(line)["text"])
    dedup.add_corpus(eval_texts, "eval")
    dedup.add_corpus(pd.read_csv(REPO / "Combined_Dataset.csv")["text"], "combined")
    dedup.add_corpus(pd.read_csv(REPO / "data" / "phase1" / "dataset.csv")["text"], "phase1")
    dedup.add_corpus(pd.read_csv(REPO / "data" / "register" / "dataset.csv")["text"], "register")
    print(f"dedup refs loaded: {len(dedup.seen)} shingles", flush=True)

    # ---- pools human passages (single clean pass; survivors join dedup refs) ----
    pools = load_pools()
    print(f"pools loaded: {len(pools)}", flush=True)
    fresh_rows: dict[str, list[str]] = {r: [] for r in REGISTERS}
    for rname in REGISTERS:
        sub = pools[pools.register == rname]
        n_drop = 0
        for t in sub["text"].tolist():
            if dedup.fresh(t, f"pools:{rname}"):
                fresh_rows[rname].append(t)
            else:
                n_drop += 1
        print(f"pools {rname}: {len(fresh_rows[rname])} fresh, {n_drop} dropped",
              flush=True)
    pools_fresh = pd.DataFrame(
        [(t, r) for r in REGISTERS for t in fresh_rows[r]],
        columns=["text", "register"])
    print(f"pools fresh total: {len(pools_fresh)}", flush=True)

    # ---- humanized hard negatives (multifamily only — humanized probe stays frozen) ----
    mf = pd.read_csv(REPO / "data" / "multifamily-humanized" / "dataset.csv")
    hum_neg_all = mf[(mf["type"] == 1) & (mf["source"].str.startswith("humanized-"))].copy()
    hum_neg = hum_neg_all[[dedup.fresh(t, "multifamily_humanized")
                           for t in hum_neg_all["text"]]].copy()
    hum_neg["register"] = "humanized_ai"
    hum_neg = hum_neg[["text", "type", "source", "model", "register"]]
    print(f"humanized hard negatives: {len(hum_neg)}", flush=True)

    # ---- build the four training sets ----
    sets: dict[str, pd.DataFrame] = {}

    sets["train_a"] = a.copy()

    b = a.copy()
    pools_b = stratified_pools_sample(pools_fresh, POOLS_HUMAN_N, SEED)
    b = pd.concat([b, pools_b], ignore_index=True)
    sets["train_b"] = b

    c = b.copy()
    c = pd.concat([c, hum_neg], ignore_index=True)
    sets["train_c"] = c

    # size-matched: same total rows / class counts as (a); human side half-swapped
    a_human = a[a["type"] == 0]
    n_keep = len(a_human) // 2
    kept_human = a_human.sample(n=n_keep, random_state=SEED)
    need = len(a_human) - n_keep
    pools_m = stratified_pools_sample(pools_fresh, need, SEED + 1)
    bm = pd.concat([a[a["type"] == 1], kept_human, pools_m], ignore_index=True)
    sets["train_b_matched"] = bm

    for name, df in sets.items():
        df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # shuffle
        df.to_csv(OUT / f"{name}.csv", index=False)
        comp = {
            "rows": int(len(df)),
            "ai": int((df["type"] == 1).sum()),
            "human": int((df["type"] == 0).sum()),
            "by_register": df["register"].value_counts().to_dict(),
            "by_source": df["source"].value_counts().to_dict(),
        }
        print(name, json.dumps(comp), flush=True)

    manifest = {
        "seed": SEED,
        "shingle_n": SHINGLE_N,
        "dedup_refs": ["phase0 eval sets (frozen)", "Combined_Dataset.csv",
                       "data/phase1/dataset.csv", "data/register/dataset.csv",
                       "data/multifamily-humanized/dataset.csv"],
        "dedup_dropped": {"multifamily_humanized": int(len(hum_neg_all) - len(hum_neg))},
        "pools_fresh_total": int(len(pools_fresh)),
        "sets": {n: {"rows": int(len(d)), "ai": int((d['type'] == 1).sum()),
                     "human": int((d['type'] == 0).sum()),
                     "by_register": d['register'].value_counts().to_dict()}
                 for n, d in sets.items()},
        "notes": [
            "(b) uses the naturally skewed mix (56% human) — no class balancing,",
            "so the AI side is byte-identical to (a) and the delta is pure human-side.",
            "(c) humanized hard negatives come ONLY from multifamily-humanized;",
            "data/humanized/dataset.csv (the frozen humanized probe) is never trained on.",
        ],
    }
    with open(OUT / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
