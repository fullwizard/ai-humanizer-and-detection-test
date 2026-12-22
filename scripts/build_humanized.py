"""Assemble data/humanized/dataset.csv from the human pool + humanized rewrites.

The 5,000 human rows (type 0) are kept exactly as they are in
``data/deepseek/dataset.csv``; the 5,000 AI rows (type 1) are replaced by their
humanized rewrites from ``data/humanized/raw_humanized.jsonl``. Humanized rows
keep the original row's ``source`` with a ``humanized-`` prefix.

Dedupe (normalised) is global: a humanized text must not repeat another or
collide with a human text. The result is trimmed to an equal human / humanized
count. Run after ``scripts/humanize.py``.

    python scripts/build_humanized.py
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genlib  # noqa: E402


def load_valid(path: str) -> dict:
    """Last valid (ok) record per id, in first-seen id order."""
    order, best = [], {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not rec.get("ok"):
                continue
            rid = rec["id"]
            if rid not in best:
                order.append(rid)
            best[rid] = rec  # last valid wins
    return {rid: best[rid] for rid in order}


def build(dataset_csv: str, raw_jsonl: str, out_csv: str) -> pd.DataFrame:
    df = pd.read_csv(dataset_csv)
    human = df[df["type"] == 0].reset_index(drop=True)

    valid = load_valid(raw_jsonl)
    seen = set(human["text"].map(genlib.norm))
    ai_rows, dropped_dupe = [], 0
    for rid, rec in valid.items():
        text = str(rec["humanized"]).strip()
        key = genlib.norm(text)
        if key in seen:
            dropped_dupe += 1
            continue
        seen.add(key)
        ai_rows.append({
            "text": text, "type": 1,
            "source": "humanized-" + str(rec["source"]),
        })
    ai = pd.DataFrame(ai_rows)

    # Trim to an equal split (human rows are otherwise untouched).
    n = min(len(human), len(ai))
    if n == 0:
        raise SystemExit("no valid humanized rows to assemble")
    human = human.iloc[:n].reset_index(drop=True)
    ai = ai.iloc[:n].reset_index(drop=True)

    out = pd.concat([human, ai], ignore_index=True)
    assert out["text"].map(genlib.norm).is_unique, "output not unique"
    out.to_csv(out_csv, index=False)
    print(f"human rows: {len(human)}  humanized rows: {len(ai)}  "
          f"(dropped duplicate humanized: {dropped_dupe})")
    print(f"wrote {out_csv}: {len(out)} rows")
    return out


def report(df: pd.DataFrame) -> None:
    print("by (type, source):")
    for (t, s), n in df.groupby(["type", "source"]).size().items():
        w = df[(df["type"] == t) & (df["source"] == s)]["text"].map(
            lambda x: len(str(x).split()))
        print(f"  {t}:{s:38s} n={n:5d} mean_wc={w.mean():6.1f} "
              f"min={w.min():4d} max={w.max():4d}")
    counts = df["type"].value_counts().to_dict()
    print(f"balance: human={counts.get(0,0)} humanized={counts.get(1,0)} "
          f"balanced={counts.get(0,0) == counts.get(1,0)}")


def write_metadata(raw_jsonl: str, out_path: str, df: pd.DataFrame,
                   skill_url: str, skill_path: str) -> dict:
    raw = [json.loads(l) for l in open(raw_jsonl) if l.strip()]
    tok = {"prompt": 0, "completion": 0, "total": 0}
    for r in raw:
        u = r.get("usage") or {}
        for k in tok:
            tok[k] += int(u.get(k, 0) or 0)
    cost = tok["prompt"] / 1e6 * 0.30 + tok["completion"] / 1e6 * 1.20
    counts = df.groupby(["type", "source"]).size().to_dict()
    # Rows whose final rewrite is byte-for-byte the original (the skill leaves
    # already-good prose alone; the generation loop re-rolls these).
    latest = {}
    for r in raw:
        if r.get("ok"):
            latest[r["id"]] = r
    unchanged = sum(1 for r in latest.values()
                    if genlib.norm(r["humanized"]) == genlib.norm(r["original"]))
    meta = {
        "dataset": "ai-text-detection humanized half",
        "date": "2026-12-22",
        "model": "[FW] DeepSeek 4.1 Flash - Fireworks",
        "router": "https://router.rewis/v1",
        "humanizer_skill": skill_url,
        "humanizer_skill_local": skill_path,
        "generation": {"reasoning_effort": "none", "temperature": 1.0,
                       "max_tokens": 4000, "concurrency": 16},
        "attempts": len(raw),
        "valid_attempts": sum(1 for r in raw if r.get("ok")),
        "rows_returned_unchanged": unchanged,
        "tokens": tok,
        "cost_usd_estimate": round(cost, 3),
        "counts": {"total": int(len(df)),
                   "human": int((df["type"] == 0).sum()),
                   "humanized": int((df["type"] == 1).sum())},
        "by_source": {f"{k[0]}:{k[1]}": int(v) for k, v in counts.items()},
        "method": "human rows kept unchanged from data/deepseek/dataset.csv; "
                  "each AI row rewritten by the blader/humanizer skill "
                  "(SKILL.md as the instruction prompt, the AI text as input)",
    }
    with open(out_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/deepseek/dataset.csv")
    ap.add_argument("--raw", default="data/humanized/raw_humanized.jsonl")
    ap.add_argument("--out", default="data/humanized/dataset.csv")
    ap.add_argument("--metadata", default="data/humanized/metadata.json")
    ap.add_argument("--skill-url",
                    default="https://github.com/blader/humanizer")
    ap.add_argument("--skill-path",
                    default="data/humanized/humanizer_SKILL.md")
    args = ap.parse_args()
    df = build(args.dataset, args.raw, args.out)
    report(df)
    meta = write_metadata(args.raw, args.metadata, df, args.skill_url,
                          args.skill_path)
    print(f"wrote {args.metadata}: attempts={meta['attempts']} "
          f"tokens={meta['tokens']['total']/1e6:.2f}M "
          f"cost≈${meta['cost_usd_estimate']}")


if __name__ == "__main__":
    main()
