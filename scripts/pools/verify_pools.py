#!/usr/bin/env python
"""Sanity-verify all pool passage files: schema, word bounds, date cutoffs."""
import glob
import json
import sys

sys.path.insert(0, "scripts/pools")

for path in sorted(glob.glob("data/pools/*/passages.jsonl")):
    n = 0
    wcmin, wcmax = 10**9, 0
    bad_schema = late = 0
    keys = {"text", "pool", "register", "source", "date", "n_words"}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            n += 1
            if set(r.keys()) != keys:
                bad_schema += 1
            wcmin = min(wcmin, r["n_words"])
            wcmax = max(wcmax, r["n_words"])
            if r["pool"] == "qa_technical" and r["date"][:10] > "2021-12-31":
                late += 1
    print(f"{path}: {n} rows, words {wcmin}-{wcmax}, "
          f"schema_bad {bad_schema}, post-2021 {late}")
