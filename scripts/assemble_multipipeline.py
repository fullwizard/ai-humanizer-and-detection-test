"""Assemble the MULTI-PIPELINE dataset from per-pipeline raw JSONL.

Inputs:
    data/multipipeline/raw/<slug>.jsonl   (one file per pipeline)
    data/deepseek/human_5000.csv          (human texts)

Outputs:
    data/multipipeline/dataset.csv   columns:
        text,type,source,model,temperature,template,pipeline
        (type 1 = AI, one row per kept generation; type 0 = human rows with
         pipeline="human")
    data/multipipeline/metadata.json  counts, tokens, cost estimate

Inclusion rule (mp_genlib.keep_for_dataset): non-empty, not a refusal, ends
with sentence punctuation, at least the template's calibrated minimum, at most
700 words. The upper bound is deliberately lenient so a family that overshoots
its template's calibrated length is not dropped wholesale. Within each
pipeline the first KEEP_PER_PIPELINE valid, globally-unique generations (job
id order) are kept; exact duplicates (case/whitespace-normalised) across all
AI rows AND against the human pool are dropped.
"""
import argparse
import glob
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp_genlib as M  # noqa: E402

HUMAN_CSV = "data/deepseek/human_5000.csv"
RAW_DIR = "data/multipipeline/raw"
OUT_CSV = "data/multipipeline/dataset.csv"
OUT_META = "data/multipipeline/metadata.json"
KEEP_PER_PIPELINE = 150
HUMAN_PER_SOURCE = 1000      # abstracts + stories sampled for the dataset
HUMAN_SEED = 42
COST_PER_MTOK = 0.60         # rough blended USD / 1M tokens


def load_raw(path: str) -> list:
    """Latest record per id, in first-seen id order."""
    latest, order = {}, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("id") is None:
                continue
            if rec["id"] not in latest:
                order.append(rec["id"])
            latest[rec["id"]] = rec
    return [latest[i] for i in order]


def select_valid(recs: list, template: str, n_keep: int) -> tuple:
    """First n_keep valid, unique generations. Returns (kept, stats dict)."""
    stats = {"attempts": len(recs), "ok": 0, "invalid": {},
             "dup": 0, "kept": 0}
    kept = []
    seen = set()
    for rec in recs:
        ok, why = M.keep_for_dataset(rec.get("text", ""), template)
        if not ok:
            stats["invalid"][why] = stats["invalid"].get(why, 0) + 1
            continue
        stats["ok"] += 1
        key = M.norm(rec["text"])
        if key in seen:
            stats["dup"] += 1
            continue
        seen.add(key)
        if len(kept) < n_keep:
            kept.append(rec)
            stats["kept"] += 1
    return kept, stats


def human_rows(human_csv: str, exclude_norms: set, n_per_source: int) -> tuple:
    """Sample n_per_source humans per source; drop any colliding with AI."""
    df = pd.read_csv(human_csv)
    rng = np.random.default_rng(HUMAN_SEED)
    frames, dropped = [], 0
    for source_tag in ("abstract", "story"):
        if source_tag == "abstract":
            sub = df[[("abstract" in str(s)) for s in df["source"]]]
        else:
            sub = df[[("abstract" not in str(s)) for s in df["source"]]]
        idx = rng.permutation(len(sub))[:n_per_source + len(exclude_norms)]
        picked, n = 0, 0
        while picked < n_per_source and n < len(idx):
            row = sub.iloc[idx[n]]
            n += 1
            if M.norm(row["text"]) in exclude_norms:
                dropped += 1
                continue
            picked += 1
            frames.append({"text": row["text"], "type": 0,
                           "source": row["source"], "model": "",
                           "temperature": "", "template": "",
                           "pipeline": "human"})
        if picked < n_per_source:
            raise RuntimeError(f"human pool exhausted for {source_tag}")
    return pd.DataFrame(frames), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=RAW_DIR)
    ap.add_argument("--pair", default=HUMAN_CSV)
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--meta", default=OUT_META)
    ap.add_argument("--keep", type=int, default=KEEP_PER_PIPELINE)
    ap.add_argument("--human-per-source", type=int, default=HUMAN_PER_SOURCE)
    args = ap.parse_args()

    ai_rows, meta = [], {"pipelines": {}}
    seen = set()
    total_tokens = 0
    total_attempts = 0
    for slug, (model, temp, template) in M.PIPELINES.items():
        path = os.path.join(args.raw_dir, f"{slug}.jsonl")
        if not os.path.exists(path):
            print(f"MISSING raw file for {slug}: {path}")
            continue
        recs = load_raw(path)
        kept, stats = select_valid(recs, template, args.keep)
        total_tokens += sum(r.get("usage", {}).get("total", 0) for r in recs)
        total_attempts += len(recs)
        for rec in kept:
            key = M.norm(rec["text"])
            if key in seen:            # cross-pipeline duplicate: drop
                stats["dup"] += 1
                stats["kept"] -= 1
                continue
            seen.add(key)
            ai_rows.append({
                "text": rec["text"], "type": 1, "source": slug,
                "model": model, "temperature": temp, "template": template,
                "pipeline": slug,
            })
        meta["pipelines"][slug] = {"model": model, "temperature": temp,
                                   "template": template, **stats}
        if stats["kept"] < args.keep:
            print(f"SHORT {slug}: kept {stats['kept']}/{args.keep} "
                  f"(invalid={stats['invalid']}, dup={stats['dup']})")

    humans, human_dropped = human_rows(args.pair, seen, args.human_per_source)
    seen.update(M.norm(t) for t in humans["text"])

    df = pd.concat([pd.DataFrame(ai_rows), humans], ignore_index=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    meta.update({
        "date": str(date.today()),
        "n_ai_rows": int((df["type"] == 1).sum()),
        "n_human_rows": int((df["type"] == 0).sum()),
        "n_pipelines": len(meta["pipelines"]),
        "keep_per_pipeline": args.keep,
        "human_per_source": HUMAN_PER_SOURCE,
        "human_seed": HUMAN_SEED,
        "total_generation_tokens": total_tokens,
        "total_generation_attempts": total_attempts,
        "cost_estimate_usd": round(total_tokens / 1e6 * COST_PER_MTOK, 2),
        "cost_per_mtok_usd": COST_PER_MTOK,
        "human_dropped_as_ai_collision": int(human_dropped),
        "human_source": args.pair,
        "templates": M.SPEC,
    })
    with open(args.meta, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"wrote {args.out}: {len(df)} rows "
          f"({int((df['type'] == 1).sum())} AI, "
          f"{int((df['type'] == 0).sum())} human); "
          f"tokens={total_tokens/1e6:.2f}M, "
          f"cost≈${meta['cost_estimate_usd']:.2f}")
    for slug, m in meta["pipelines"].items():
        print(f"  {slug:24s} kept={m['kept']:3d} ok={m['ok']:3d} "
              f"attempts={m['attempts']:3d} dup={m['dup']:2d}")


if __name__ == "__main__":
    main()
