#!/usr/bin/env python
"""Build leave-one-FAMILY-out training sets + held-out eval sets (OOD round).

Champion = pools_b (train_b.csv, 27,597 rows). Its AI side includes ~330 rows
per modern family via the phase1 router-mirror slice. This script:

1. builds data/pools_train/train_b_minus_<family>.csv for each held-out
   family: EVERY AI row of that family removed from train_b (the phase1
   router-mirror slice is the only training source containing these
   families), human side untouched;
2. builds data/ood/<family>/<pipeline>.csv held-out eval sets: the family's
   AI texts from each NON-training pipeline (multifamily, multipipeline,
   deepseek-branch) paired with the shared 2,000-row human negative set
   (1,000 AIGTxt-abstract + 1,000 reddit-writingprompts, identical across the
   multifamily/multipipeline/deepseek datasets);
3. runs an 8-word-shingle contamination check of every held-out AI eval text
   against ALL of train_b (AI and human) and writes data/ood/manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))
from family_map import family, FAMILY_MAP  # noqa: E402

OUT = REPO / "data" / "ood"
SHINGLE_N = 8
HOLDOUT_FAMILIES = ["glm", "moonshot", "deepseek"]

# held-out eval pipelines per family: (name, csv, model-filter, source-tag)
PIPELINES = {
    "glm": [
        ("multifamily", "data/multifamily/dataset.csv", {"glm-4.6"}),
        ("multipipeline", "data/multipipeline/dataset.csv",
         {"glm-4.6", "[ZAI] GLM 4.6 - Z.AI", "[FW] GLM 5.3 Flash - Fireworks"}),
    ],
    "moonshot": [
        ("multifamily", "data/multifamily/dataset.csv", {"kimi-k3"}),
        ("multipipeline", "data/multipipeline/dataset.csv",
         {"kimi-k3", "[FW] Kimi K3 - Fireworks"}),
    ],
    "deepseek": [
        ("multifamily", "data/multifamily/dataset.csv", {"deepseek-4.1-flash"}),
        ("multipipeline", "data/multipipeline/dataset.csv",
         {"deepseek-4.1-flash", "[FW] DeepSeek 4.1 Flash - Fireworks"}),
        ("deepseek-branch", "data/deepseek/dataset.csv", None),  # model-less csv; AI half is all deepseek-4.1-flash
    ],
}

# shared human negatives (identical 2,000 rows in multifamily + multipipeline)
HUMAN_CSV = "data/multifamily/dataset.csv"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def shingles(text: str, n: int = SHINGLE_N) -> set:
    words = norm(text).split()
    if len(words) < n:
        return set()
    return {hashlib.md5(" ".join(words[i:i + n]).encode("utf-8")).digest()[:8]
            for i in range(len(words) - n + 1)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tb = pd.read_csv(REPO / "data" / "pools_train" / "train_b.csv")
    tb["family"] = tb["model"].map(family)
    ai_fams = Counter(tb.loc[tb["type"] == 1, "family"])
    print("train_b AI rows by family:", dict(ai_fams), flush=True)

    manifest = {
        "train_b_rows": len(tb),
        "train_b_ai_by_family": dict(ai_fams),
        "holdouts": {},
        "contamination": {},
    }

    # training sets: drop family AI rows, keep everything else
    for fam in HOLDOUT_FAMILIES:
        drop = (tb["type"] == 1) & (tb["family"] == fam)
        kept = tb[~drop].drop(columns=["family"])
        out_csv = REPO / "data" / "pools_train" / f"train_b_minus_{fam}.csv"
        kept.to_csv(out_csv, index=False)
        manifest["holdouts"][fam] = {
            "dropped_ai_rows": int(drop.sum()),
            "train_rows": len(kept),
            "ai": int((kept["type"] == 1).sum()),
            "human": int((kept["type"] == 0).sum()),
        }
        print(f"{fam}: dropped {drop.sum()} AI rows -> {len(kept)} rows "
              f"(AI={int((kept['type'] == 1).sum())}, human={int((kept['type'] == 0).sum())})",
              flush=True)

    # held-out eval sets
    human = pd.read_csv(REPO / HUMAN_CSV)
    human = human[human["type"] == 0][["text", "type"]]
    train_shingles = set()
    for t in tb["text"]:
        train_shingles |= shingles(str(t))
    print(f"train_b shingle index: {len(train_shingles)} hashes", flush=True)

    for fam, pipes in PIPELINES.items():
        famdir = OUT / fam
        famdir.mkdir(parents=True, exist_ok=True)
        manifest["holdouts"][fam]["eval_sets"] = {}
        for name, csv, models in pipes:
            df = pd.read_csv(REPO / csv)
            ai = df[df["type"] == 1]
            if models is not None:
                ai = ai[ai["model"].isin(models)]
            ev = pd.concat([ai[["text", "type"]], human], ignore_index=True)
            ev = ev.sample(frac=1.0, random_state=20221231).reset_index(drop=True)
            path = famdir / f"{name}.csv"
            ev.to_csv(path, index=False)
            # contamination: fraction of held-out AI texts sharing >=1 8-word shingle with train_b
            hits = sum(1 for t in ai["text"] if shingles(str(t)) & train_shingles)
            manifest["holdouts"][fam]["eval_sets"][name] = {
                "csv": str(path.relative_to(REPO)),
                "ai_rows": int(len(ai)),
                "human_rows": int(len(human)),
                "ai_sources": sorted(ai["source"].unique().tolist()),
                "ai_rows_overlapping_train_b": int(hits),
            }
            print(f"{fam}/{name}: {len(ai)} AI + {len(human)} human -> {path.name} "
                  f"({hits} AI rows overlap train_b)", flush=True)

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote data/ood/manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
