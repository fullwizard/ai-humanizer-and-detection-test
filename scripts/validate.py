"""Validate and assemble the final DeepSeek dataset.

Pure helpers (dedupe, balance, length) are importable and unit-tested.
`main()` builds data/deepseek/dataset.csv from the human pool and the raw
generated JSONL, then prints a short report.
"""
import argparse
import json
import re

import pandas as pd

REFUSAL_RE = re.compile(
    r"^\s*(i'?m sorry|i apologi|i can'?t|i cannot|as an ai|i'?m unable|"
    r"sure[,!]|certainly[,!]|here('?s| is)|of course[,!])",
    re.I,
)


def norm(text: str) -> str:
    """Case/whitespace-normalised key used for all dedupe."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def is_bad(text: str, min_words: int = 20, max_words: int = 600) -> str | None:
    """Return a reason string if the text must be dropped, else None."""
    if text is None or not str(text).strip():
        return "empty"
    t = str(text).strip()
    if REFUSAL_RE.match(t):
        return "refusal"
    wc = len(t.split())
    if wc < min_words:
        return "too_short"
    if wc > max_words:
        return "too_long"
    if not re.search(r"[.!?\"'”’]\s*$", t):
        return "truncated"
    return None


def drop_invalid(df: pd.DataFrame, text_col: str = "text") -> tuple[pd.DataFrame, dict]:
    """Drop empty / refusal / truncated / out-of-range rows. Returns (df, reasons)."""
    reasons: dict[str, int] = {}
    keep = []
    for _, row in df.iterrows():
        why = is_bad(row[text_col])
        if why is None:
            keep.append(row)
        else:
            reasons[why] = reasons.get(why, 0) + 1
    return pd.DataFrame(keep).reset_index(drop=True), reasons


def dedupe(df: pd.DataFrame, text_col: str = "text") -> tuple[pd.DataFrame, int]:
    """Drop duplicate texts (case/whitespace-normalised), keeping first."""
    keys = df[text_col].map(norm)
    keep = ~keys.duplicated(keep="first")
    return df[keep].reset_index(drop=True), int((~keep).sum())


def balance(df: pd.DataFrame, type_col: str = "type") -> dict:
    """Counts per type and the difference from a 50/50 split."""
    counts = df[type_col].value_counts().to_dict()
    n0, n1 = int(counts.get(0, 0)), int(counts.get(1, 0))
    return {"human": n0, "ai": n1, "balanced": n0 == n1, "delta": n0 - n1}


def length_report(df: pd.DataFrame, text_col: str = "text") -> dict:
    """Per-group word-count stats."""
    out = {}
    for grp, g in df.groupby(["type", "source"]):
        w = g[text_col].map(lambda x: len(str(x).split()))
        out[f"{grp[0]}:{grp[1]}"] = {
            "n": len(w), "mean": round(float(w.mean()), 1),
            "median": int(w.median()), "min": int(w.min()), "max": int(w.max()),
        }
    return out


def load_ai_raw(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def build(human_csv: str, raw_jsonl: str, out_csv: str, per_domain: int) -> pd.DataFrame:
    human = pd.read_csv(human_csv)

    raw = load_ai_raw(raw_jsonl)
    raw = raw[raw["ok"]].copy() if "ok" in raw else raw
    raw["text"] = raw["text"].astype(str).str.strip()
    raw = raw[raw["text"].str.len() > 0]

    # global dedupe: AI must not repeat within itself or collide with human
    seen = set(human["text"].map(norm))
    ai_rows = []
    picked = {"sci": 0, "story": 0}
    for _, r in raw.iterrows():
        dom = r["domain"]
        if picked.get(dom, 0) >= per_domain:
            continue
        k = norm(r["text"])
        if k in seen:
            continue
        seen.add(k)
        ai_rows.append({"text": r["text"], "type": 1,
                        "source": f"deepseek-4.1-flash-{'abstract' if dom == 'sci' else 'story'}"})
        picked[dom] = picked.get(dom, 0) + 1
        if picked["sci"] >= per_domain and picked["story"] >= per_domain:
            break

    ai = pd.DataFrame(ai_rows)
    df = pd.concat([human, ai], ignore_index=True)
    df.to_csv(out_csv, index=False)
    return df


def report(df: pd.DataFrame) -> None:
    print(f"rows: {len(df)}")
    print("balance:", balance(df))
    print("unique normalized texts:", df["text"].map(norm).nunique())
    for k, v in sorted(length_report(df).items()):
        print(f"  {k:34s} {v}")


def write_metadata(raw_jsonl: str, out_path: str, df: pd.DataFrame) -> dict:
    """Small metadata file: model, date, counts, prompt pools, token totals."""
    raw = load_ai_raw(raw_jsonl)
    tok = {"prompt": 0, "completion": 0, "total": 0}
    for u in raw.get("usage", []):
        for k in tok:
            tok[k] += int(u.get(k, 0) or 0)
    # Fireworks DeepSeek V4.1 Flash Standard: $0.30/M in, $1.20/M out.
    cost = tok["prompt"] / 1e6 * 0.30 + tok["completion"] / 1e6 * 1.20
    counts = df.groupby(["type", "source"]).size().to_dict()
    meta = {
        "dataset": "ai-text-detection deepseek half",
        "date": "2026-12-22",
        "ai_model": "[FW] DeepSeek 4.1 Flash - Fireworks",
        "ai_router": "https://router.rewis/v1",
        "ai_generation": {"reasoning_effort": "none", "temperature": 1.0,
                          "max_tokens": 8000, "concurrency": 16},
        "attempts": int(len(raw)),
        "valid_attempts": int(raw["ok"].sum()) if "ok" in raw else int(len(raw)),
        "tokens": tok,
        "cost_usd_estimate": round(cost, 3),
        "counts": {"total": int(len(df)),
                   "human": int((df["type"] == 0).sum()),
                   "ai": int((df["type"] == 1).sum())},
        "by_source": {f"{k[0]}:{k[1]}": int(v) for k, v in counts.items()},
        "generation_method": "content-paired: each AI text generated from a "
                             "paired human text (same research / same premise)",
    }
    with open(out_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="data/deepseek/human_5000.csv")
    ap.add_argument("--raw", default="data/deepseek/raw_ai.jsonl")
    ap.add_argument("--out", default="data/deepseek/dataset.csv")
    ap.add_argument("--metadata", default="data/deepseek/metadata.json")
    ap.add_argument("--per-domain", type=int, default=2500)
    args = ap.parse_args()
    df = build(args.human, args.raw, args.out, args.per_domain)
    print(f"wrote {args.out}")
    report(df)
    meta = write_metadata(args.raw, args.metadata, df)
    print(f"wrote {args.metadata}: attempts={meta['attempts']} "
          f"tokens={meta['tokens']['total']/1e6:.2f}M "
          f"cost≈${meta['cost_usd_estimate']}")


if __name__ == "__main__":
    main()
