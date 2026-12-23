"""Assemble data/multifamily-humanized/dataset.csv from the human pool + rewrites.

The human rows (``type`` 0) of ``data/multifamily/dataset.csv`` are kept exactly
as they are; each AI row (``type`` 1) is replaced by its humanized rewrite from
``data/multifamily-humanized/raw_humanized.jsonl``. A humanized row keeps the
original row's ``model`` and ``domain`` and gets ``source`` = ``humanized-<model>``.

Dedupe (normalised) is global: a humanized text must not repeat another or
collide with a human text. The result is trimmed to a balanced human /
humanized split, preserving the sci/story domain balance of the human pool.
Run after ``scripts/humanize.py``.

    python scripts/build_humanized.py
"""
import argparse
import json
import os
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genlib  # noqa: E402

COLS = ["text", "type", "source", "model", "domain"]
COST_PER_MTOK = 0.60  # rough blended estimate (USD / 1M tokens)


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
            "source": "humanized-" + str(rec["model"]),
            "model": str(rec["model"]), "domain": str(rec["domain"]),
        })
    ai = pd.DataFrame(ai_rows, columns=COLS)

    if len(ai) == 0:
        raise SystemExit("no valid humanized rows to assemble")

    # Balance human / humanized, per domain, so both classes match on sci/story.
    ai_dom = ai["domain"].value_counts().to_dict()
    sel = []
    for dom in ["sci", "story"]:
        need = int(ai_dom.get(dom, 0))
        h = human[human["domain"] == dom].reset_index(drop=True)
        sel.append(h.iloc[:min(need, len(h))])
    human_bal = pd.concat(sel, ignore_index=True)
    # overall trim to equal counts (domains already aligned; guards leftovers)
    n = min(len(human_bal), len(ai))
    human_bal = human_bal.iloc[:n].reset_index(drop=True)
    ai = ai.iloc[:n].reset_index(drop=True)

    out = pd.concat([human_bal, ai], ignore_index=True)[COLS]
    assert out["text"].map(genlib.norm).is_unique, "output not unique"
    out.to_csv(out_csv, index=False)
    print(f"human rows: {len(human_bal)}  humanized rows: {len(ai)}  "
          f"(dropped duplicate humanized: {dropped_dupe})")
    print(f"wrote {out_csv}: {len(out)} rows")
    return out


def report(df: pd.DataFrame) -> None:
    print("by (type, model, source, domain):")
    g = df.groupby(["type", "model", "source", "domain"]).size()
    for (t, m, s, d), n in g.items():
        w = df[(df["type"] == t) & (df["source"] == s) & (df["domain"] == d)][
            "text"].map(lambda x: len(str(x).split()))
        print(f"  {t}:{m:20s} {s:28s} {d:5s} n={n:4d} mean_wc={w.mean():6.1f} "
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
    counts = df.groupby(["type", "model", "source"]).size().to_dict()
    # Rows whose final rewrite is byte-for-byte the original.
    latest = {}
    for r in raw:
        if r.get("ok"):
            latest[r["id"]] = r
    unchanged = sum(1 for r in latest.values()
                    if genlib.norm(r["humanized"]) == genlib.norm(r["original"]))
    by_model = {m: int((df["model"] == m).sum())
                for m in sorted(df[df["type"] == 1]["model"].unique())}
    meta = {
        "dataset": "ai-text-detection multi-family humanized half",
        "date": str(date.today()),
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
        "by_source": {f"{k[0]}:{k[1]}:{k[2]}": int(v) for k, v in counts.items()},
        "humanized_by_model": by_model,
        "method": "human rows kept unchanged from data/multifamily/dataset.csv; "
                  "each AI row rewritten by the blader/humanizer skill "
                  "(SKILL.md as the instruction prompt, the AI text as input); "
                  "humanized rows keep the original model/domain and get "
                  "source='humanized-<model>'",
    }
    with open(out_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/multifamily/dataset.csv")
    ap.add_argument("--raw",
                    default="data/multifamily-humanized/raw_humanized.jsonl")
    ap.add_argument("--out", default="data/multifamily-humanized/dataset.csv")
    ap.add_argument("--metadata",
                    default="data/multifamily-humanized/metadata.json")
    ap.add_argument("--skill-url",
                    default="https://github.com/blader/humanizer")
    ap.add_argument("--skill-path",
                    default="data/multifamily-humanized/humanizer_SKILL.md")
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
