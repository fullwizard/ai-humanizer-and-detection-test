#!/usr/bin/env python
"""Build the `web_misc` pool: C4 (Colossal Clean Crawled Corpus), `en` config.

Source: HF dataset `allenai/c4`, config `en` — plain C4. We ingest the first
two c4-train shards (json.gz) rather than streaming hundreds of them; the
target is breadth, not the full crawl.

Date-proof: C4 was built from Common Crawl snapshots April 2019 - May 2020.
Each C4 record carries its own `timestamp` field (the crawl date), which is
kept per passage — every one is from 2019/2020, years before ChatGPT.

Usage (repo root): .venv/bin/python scripts/pools/build_web_misc.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO, DedupIndex, clean_text, load_refs, looks_english,
                    split_passages, wc, write_passages)

POOL = "web_misc"
REGISTER = "web_misc"
RAW = REPO / "data" / "pools" / POOL / "raw"
TARGET = 25_000
SOURCE_NAME = "C4 en (Common Crawl 2019-04..2020-05)"
DATE_FALLBACK = "2019-04..2020-05 (Common Crawl crawl)"


def main() -> None:
    idx = load_refs()
    print(f"dedup index loaded: {len(idx.seen):,} reference shingles",
          flush=True)

    shards = sorted(RAW.glob("c4-train.*.json.gz"))
    if not shards:
        sys.exit(f"no c4 shards in {RAW}; run scripts/pools/download_all.sh")
    records: list[dict] = []
    n_docs = 0
    for shard in shards:
        if len(records) >= TARGET:
            break
        with gzip.open(shard, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if len(records) >= TARGET:
                    break
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n_docs += 1
                text = rec.get("text") or ""
                if wc(text) < 400:
                    continue
                text = clean_text(text)
                if not looks_english(text):
                    continue
                ts = rec.get("timestamp") or DATE_FALLBACK
                for p in split_passages(text):
                    n = wc(p)
                    if n < 300:
                        continue
                    if not idx.is_fresh(p):
                        continue
                    idx.add(p)
                    records.append({
                        "text": p,
                        "pool": POOL,
                        "register": REGISTER,
                        "source": f"{SOURCE_NAME} | url={rec.get('url', '?')}",
                        "date": f"{ts} (C4 record timestamp / Common Crawl)",
                        "n_words": n,
                    })
                    if len(records) >= TARGET:
                        break
        print(f"{shard.name}: {len(records)} passages ({n_docs} docs)",
              flush=True)

    stats = write_passages(POOL, REGISTER, records)
    manifest = {
        "pool": POOL,
        "register": REGISTER,
        "source": SOURCE_NAME,
        "source_url": "https://huggingface.co/datasets/allenai/c4 (config `en`)",
        "snapshot_date": "Common Crawl snapshots 2019-04 through 2020-05",
        "license": "ODC-BY 1.0 (C4 terms)",
        "download_date": "2026-12-24",
        "date_proof": ("C4 en is built exclusively from Common Crawl "
                       "snapshots between April 2019 and May 2020, and each "
                       "record's `timestamp` field (kept on every passage) "
                       "is a crawl date in that window — two years before "
                       "ChatGPT."),
        "pre_llm": True,
        "n_docs": n_docs,
        "passage_target_words": "300-600 (drop tails < 300)",
        "stats": stats,
        "dedup": {
            "policy": "normalized 8-word shingles (Phase-0 approach)",
            "reference_corpora": ["Combined_Dataset.csv (training corpus)",
                                  "phase0-eval-frozen eval sets x15",
                                  "within-pool accepted passages"],
            "dropped_duplicate_passages": idx.dropped_dup,
        },
        "builder": "scripts/pools/build_web_misc.py",
    }
    with open(REPO / "data" / "pools" / POOL / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("web_misc:", stats, flush=True)


if __name__ == "__main__":
    main()
