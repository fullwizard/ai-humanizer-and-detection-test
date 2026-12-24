#!/usr/bin/env python
"""Assemble the Phase-1 mirror-pair dataset from raw generations.

Inputs:
    data/phase1/human_pool.csv          human sources (essay + casual)
    data/phase1/raw/<slug>.jsonl        raw AI mirror generations, one file/model

Output:
    data/phase1/dataset.csv             text,type,source,model,domain
    data/phase1/manifest.json           provenance + token/cost accounting

Every AI row is content-paired with the human row built from the same pool
entry (job id <domain>-NNNNN), so the classes share topics within a domain.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "phase1" / "raw"
OUT = REPO / "data" / "phase1"

# rough public list prices per 1M tokens (input, output), USD — used only for
# a cost ESTIMATE; the router's own billing may differ.
PRICE_EST = {
    "claude-sonnet-5":    (3.0, 15.0),
    "gpt-4o":             (2.5, 10.0),
    "glm-4.6":            (0.6, 2.2),
    "qwen-3.8-max":       (0.9, 0.9),
    "kimi-k3":            (0.6, 2.5),
    "deepseek-4.1-flash": (0.55, 1.68),
}


def main() -> int:
    pool = pd.read_csv(OUT / "human_pool.csv")
    rows = []
    for t in pool.itertuples(index=False):
        rows.append({"text": t.text, "type": 0, "source": t.source,
                     "model": "human", "domain": t.domain})

    per_model = {}
    for path in sorted(RAW.glob("*.jsonl")):
        agg = defaultdict(int)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                agg["attempts"] += 1
                agg["tok"] += rec["usage"]["total"]
                agg["ptok"] += rec["usage"]["prompt"]
                agg["ctok"] += rec["usage"]["completion"]
                if not rec.get("ok"):
                    agg["dropped"] += 1
                    continue
                agg["kept"] += 1
                rows.append({"text": rec["text"], "type": 1,
                             "source": "router-mirror", "model": rec["slug"],
                             "domain": rec["domain"]})
        price = PRICE_EST.get(path.stem, (1.0, 1.0))
        cost = agg["ptok"] / 1e6 * price[0] + agg["ctok"] / 1e6 * price[1]
        per_model[path.stem] = {"attempts": agg["attempts"], "kept": agg["kept"],
                                "dropped": agg["dropped"],
                                "tokens": agg["tok"], "prompt_tokens": agg["ptok"],
                                "completion_tokens": agg["ctok"],
                                "cost_estimate_usd": round(cost, 4)}

    df = pd.DataFrame(rows)
    # final hygiene: drop exact duplicates and empties
    before = len(df)
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    dropped_dupe = before - len(df)
    df.to_csv(OUT / "dataset.csv", index=False)

    total_cost = sum(m["cost_estimate_usd"] for m in per_model.values())
    manifest = {
        "dataset": "phase1 mirror-pair pilot",
        "date": "2026-12-24",
        "description": "Content-paired mirror pairs: every AI text is generated "
                       "on the topic/prompt of one human source text (ELLIPSE "
                       "student essays for domain=essay; RAID human docs, "
                       "reddit+reviews domains, for domain=casual). The same "
                       "fixed job set went to all six router models.",
        "dedupe": "human sources deduped against ALL frozen phase-0 eval sets "
                  "(14 genre sets + esl_human) with normalized 8-word shingles",
        "domains": {"essay": "school essays (ELLIPSE-sourced)",
                    "casual": "casual blog/chat posts (RAID reddit+reviews)"},
        "human_pool": {"n": len(pool),
                       "by_domain": pool.groupby("domain").size().to_dict(),
                       "file": "data/phase1/human_pool.csv"},
        "generation": {"temperature": 1.0, "max_tokens": 4000,
                       "reasoning_effort": "none", "concurrency": 16,
                       "raw_dir": "data/phase1/raw/ (not committed)"},
        "models": per_model,
        "cost": {"estimate_usd_total": round(total_cost, 2),
                 "note": "estimated from public list prices per 1M tokens; "
                         "router billing may differ"},
        "dataset_rows": len(df),
        "rows_by": {
            "type_model": {f"type={k[0]}/model={k[1]}": int(v)
                           for k, v in df.groupby(["type", "model"]).size().items()},
            "type_domain": {f"type={k[0]}/domain={k[1]}": int(v)
                            for k, v in df.groupby(["type", "domain"]).size().items()},
        },
        "duplicates_dropped": int(dropped_dupe),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": len(df), "dupes_dropped": dropped_dupe,
                      "cost_est_usd": round(total_cost, 2)}, indent=2))
    print(df.groupby(["type", "model"]).size())
    return 0


if __name__ == "__main__":
    sys.exit(main())
