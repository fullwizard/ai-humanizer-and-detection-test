#!/usr/bin/env python
"""Build the Phase-1 human pool for mirror-pair generation.

Two domains:
  essay  - ELLIPSE student essays (argumentative/explanatory school writing)
  casual - RAID human docs from the reddit + reviews domains (blog/chat style)

Every candidate is deduped against ALL frozen Phase-0 eval sets (the 14 genre
sets + esl_human) with the same normalized 8-word shingle method the Phase-0
builder used, so nothing in this pool overlaps the frozen benchmark or the
training sources it was deduped against.

The pool is one human text per mirror job; the same fixed job set is given to
every router model (matched design), so the pool only needs
n_per_domain * n_models distinct human texts at most, but we keep more so
generation can drop invalid outputs without reusing a source.

Output: data/phase1/human_pool.csv (columns: text, domain, source, prompt,
source_words)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "phase0" / "eval_sets"
OUT = REPO / "data" / "phase1"
# Raw downloads live in the phase0 worktree (gitignored there).
PHASE0_DATA = Path("/home/rewis/projects/ai-humanizer-and-detection-test/"
                   ".claude/worktrees/agent-a89cef5033ade91e4/data/phase0")

SHINGLE_N = 8
WS_RE = re.compile(r"\s+")
SEED = 20221231

N_ESSAY = 260      # essay sources (each mirrored by all 6 models)
N_CASUAL = 260     # casual sources
ESSAY_WC = (150, 700)    # ELLIPSE word-count window
CASUAL_WC = (60, 500)    # RAID reddit/reviews word-count window

CASUAL_DOMAINS = ("reddit", "reviews")


def norm(text: str) -> str:
    return WS_RE.sub(" ", str(text).lower()).strip()


def shingles(text: str, n: int = SHINGLE_N) -> set[bytes]:
    words = norm(text).split()
    if len(words) < n:
        return set()
    return {
        hashlib.md5(" ".join(words[i:i + n]).encode("utf-8")).digest()[:8]
        for i in range(len(words) - n + 1)
    }


def wc(text: str) -> int:
    return sum(1 for tok in str(text).split() if any(c.isalnum() for c in tok))


def build_frozen_index() -> set[bytes]:
    """Shingles of every text in every frozen eval set (eval-only, never trained)."""
    seen: set[bytes] = set()
    n_docs = 0
    for path in sorted(EVAL.glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                seen |= shingles(rec["text"])
                n_docs += 1
    print(f"frozen index: {n_docs} docs, {len(seen)} shingles", flush=True)
    return seen


def is_fresh(text: str, seen: set[bytes]) -> bool:
    sh = shingles(text)
    if not sh:
        return True
    return not (sh & seen)


def essay_sources(seen: set[bytes], n: int) -> pd.DataFrame:
    """ELLIPSE essays, deduped against the frozen sets."""
    path = PHASE0_DATA / "esl" / "ELLIPSE_Final_github_train.csv"
    df = pd.read_csv(path)
    df["words"] = df["full_text"].map(wc)
    df = df[(df["words"] >= ESSAY_WC[0]) & (df["words"] <= ESSAY_WC[1])]
    rng = np.random.RandomState(SEED)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    keep = []
    for row in df.itertuples(index=False):
        if not is_fresh(row.full_text, seen):
            continue
        keep.append({
            "text": " ".join(str(row.full_text).split()),
            "domain": "essay",
            "source": "ellipse",
            "prompt": str(row.prompt) if pd.notna(row.prompt) else "",
            "source_words": row.words,
        })
        if len(keep) >= n:
            break
    print(f"essay sources kept: {len(keep)} (from {len(df)} in-window candidates)",
          flush=True)
    return pd.DataFrame(keep)


def casual_sources(seen: set[bytes], n: int) -> pd.DataFrame:
    """RAID human docs from reddit + reviews domains, deduped against the frozen sets.

    Chunked scan of the 11.8 GB train.csv, keeping only attack == none and
    model == human rows in the two casual domains.
    """
    path = PHASE0_DATA / "raid" / "raw" / "train.csv"
    cands: list[dict] = []
    scanned = 0
    usecols = ["model", "domain", "attack", "generation"]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=300_000):
        scanned += len(chunk)
        chunk = chunk[(chunk["attack"] == "none")
                      & (chunk["model"] == "human")
                      & (chunk["domain"].isin(CASUAL_DOMAINS))]
        for text in chunk["generation"]:
            if not isinstance(text, str) or not text.strip():
                continue
            words = wc(text)
            if not (CASUAL_WC[0] <= words <= CASUAL_WC[1]):
                continue
            cands.append({"text": " ".join(text.split()), "words": words})
        if len(cands) >= 4000 and scanned > 2_000_000:
            break
    print(f"raid scan: {scanned} rows, {len(cands)} casual human candidates",
          flush=True)
    rng = np.random.RandomState(SEED + 1)
    order = rng.permutation(len(cands))
    keep = []
    for i in order:
        c = cands[i]
        if not is_fresh(c["text"], seen):
            continue
        keep.append({
            "text": c["text"], "domain": "casual", "source": "raid",
            "prompt": "", "source_words": c["words"],
        })
        if len(keep) >= n:
            break
    print(f"casual sources kept: {len(keep)}", flush=True)
    return pd.DataFrame(keep)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    seen = build_frozen_index()
    essays = essay_sources(seen, N_ESSAY)
    casual = casual_sources(seen, N_CASUAL)
    pool = pd.concat([essays, casual], ignore_index=True)
    pool.to_csv(OUT / "human_pool.csv", index=False)
    print(pool.groupby("domain").agg(n=("text", "size"),
                                     words=("source_words", "mean")))
    print(f"wrote {OUT / 'human_pool.csv'} ({len(pool)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
