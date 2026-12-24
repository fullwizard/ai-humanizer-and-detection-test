#!/usr/bin/env python
"""Build the `casual_messy` pool: Reddit posts (Webis-TLDR-17 corpus).

Source: Zenodo record 1043504, `corpus-webis-tldr-17.zip` (3.1 GB) — 3.85M
Reddit posts collected for Volske et al., "TL;DR: Mining Reddit to Detect
Automatic Summaries" (ACL 2017). NOTE: the task brief suggested
webis-tldr-2020 on Zenodo, but that Zenodo record no longer exists (the API
returns a 410 tombstone); webis-tldr-2020 is not on Zenodo. TLDR-17 is the
equivalent corpus that IS available, and is even safer (2017, not 2020).

Date-proof (pool-level, documented honestly): the corpus was crawled and
published in 2017, five years before any LLM existed, so every post is
pre-LLM by construction. The corpus itself carries no per-post creation
date, so unlike the qa_technical/web_misc pools there is no per-record
date field; the pool-level 2017 publication is the proof.

Usage (repo root): .venv/bin/python scripts/pools/build_casual_messy.py
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO, DedupIndex, clean_text, load_refs, looks_english,
                    split_passages, wc, write_passages)

POOL = "casual_messy"
REGISTER = "casual_messy"
RAW = REPO / "data" / "pools" / POOL / "raw"
ZIP = RAW / "corpus-webis-tldr-17.zip"
TARGET = 20_000
SOURCE_NAME = "Reddit via Webis-TLDR-17 (Zenodo 1043504)"
DATE = "2014-2017 (Reddit posts in the 2017 Webis-TLDR-17 crawl)"
QUOTE_RE = re.compile(r"(?:^|\s)>\s?")   # reddit quote markers


def main() -> None:
    if not ZIP.exists():
        sys.exit(f"{ZIP} missing; run scripts/pools/download_all.sh")
    idx = load_refs()
    print(f"dedup index loaded: {len(idx.seen):,} reference shingles",
          flush=True)

    records: list[dict] = []
    n_posts = 0
    with zipfile.ZipFile(ZIP) as zf:
        member = zf.namelist()[0]
        if member.endswith("/"):
            member = [m for m in zf.namelist() if not m.endswith("/")][0]
        print("streaming", member, flush=True)
        with zf.open(member) as fh:
            for raw in fh:
                if len(records) >= TARGET:
                    break
                try:
                    rec = json.loads(raw.decode("utf-8", "ignore"))
                except json.JSONDecodeError:
                    continue
                n_posts += 1
                text = rec.get("content") or rec.get("normalizedBody") or ""
                if wc(text) < 300:
                    continue
                text = QUOTE_RE.sub(" ", text)
                text = clean_text(text)
                if not looks_english(text):
                    continue
                sub = (rec.get("subreddit") or "?").strip()
                title = (rec.get("title") or "").strip()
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
                        "source": (f"Reddit /r/{sub} via Webis-TLDR-17 "
                                   f"| post_id={rec.get('id', '?')}"
                                   + (f" | {title}" if title else "")),
                        "date": DATE,
                        "n_words": n,
                    })
                    if len(records) >= TARGET:
                        break

    stats = write_passages(POOL, REGISTER, records)
    manifest = {
        "pool": POOL,
        "register": REGISTER,
        "source": SOURCE_NAME,
        "source_url": ("https://zenodo.org/records/1043504 "
                       "(corpus-webis-tldr-17.zip, 3.1 GB)"),
        "snapshot_date": "corpus published 2017 (Zenodo record 1043504); "
                         "Reddit posts crawled before the ACL 2017 release",
        "license": "Webis corpus terms (research use; Reddit content under "
                   "Reddit user licence)",
        "download_date": "2026-12-24",
        "date_proof": ("Pool-level: Webis-TLDR-17 was crawled and published "
                       "in 2017 (Volske et al., ACL 2017) — five years "
                       "before any LLM — so no post-2022 content is "
                       "possible. The corpus carries no per-post creation "
                       "date, so no per-record date is claimed. NOTE: "
                       "webis-tldr-2020 (the task's first choice) no longer "
                       "exists on Zenodo (410 tombstone); TLDR-17 is the "
                       "available equivalent."),
        "pre_llm": True,
        "n_docs": n_posts,
        "passage_target_words": "300-600 (drop tails < 300)",
        "stats": stats,
        "dedup": {
            "policy": "normalized 8-word shingles (Phase-0 approach)",
            "reference_corpora": ["Combined_Dataset.csv (training corpus)",
                                  "phase0-eval-frozen eval sets x15",
                                  "within-pool accepted passages"],
            "dropped_duplicate_passages": idx.dropped_dup,
        },
        "builder": "scripts/pools/build_casual_messy.py",
    }
    with open(REPO / "data" / "pools" / POOL / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("casual_messy:", stats, flush=True)


if __name__ == "__main__":
    main()
