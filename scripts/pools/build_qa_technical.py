#!/usr/bin/env python
"""Build the `qa_technical` pool: Stack Exchange Q&A posts.

Source: Internet Archive `stackexchange` item (archive.org/details/
stackexchange), the official CC-BY-SA SE data dumps. Sites ingested:
english, history, philosophy, physics, literature, skeptics.

Date-proof: SE dumps are refreshed monthly, so the raw files DO contain
post-LLM posts; the builder hard-filters every post on its `CreationDate`
attribute, keeping only posts created on or before 2021-12-31. The kept
`date` field records the actual per-post creation date, so every passage
carries its own pre-LLM proof.

Usage (repo root): .venv/bin/python scripts/pools/build_qa_technical.py
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO, DedupIndex, load_refs, looks_english, split_passages,
                    strip_html, wc, write_passages)

import py7zr

POOL = "qa_technical"
REGISTER = "qa_technical"
RAW = REPO / "data" / "pools" / POOL / "raw"
EXTRACTED = REPO / "data" / "pools" / POOL / "extracted"
TARGET = 30_000
MAX_PER_SITE = 8_000     # spread passages across sites, not one big site
CUTOFF = "2021-12-31"          # inclusive: last pre-ChatGPT full year
SITES = ["english", "history", "philosophy", "physics", "literature",
         "skeptics"]


def main() -> None:
    idx = load_refs()
    print(f"dedup index loaded: {len(idx.seen):,} reference shingles",
          flush=True)

    records: list[dict] = []
    n_posts = n_kept = 0
    per_site: dict[str, int] = {}
    for site in SITES:
        if len(records) >= TARGET:
            break
        arc = RAW / f"{site}.stackexchange.com.7z"
        if not arc.exists():
            print(f"[skip] {arc.name} not downloaded")
            continue
        out_dir = EXTRACTED / site
        out_dir.mkdir(parents=True, exist_ok=True)
        posts = out_dir / "Posts.xml"
        if not posts.exists():
            with py7zr.SevenZipFile(arc, "r") as z:
                z.extract(out_dir, targets=["Posts.xml"])
        n_site = 0
        # posts inside one site are not deduped against each other via
        # shingles alone; the shared index handles cross-post duplication
        for event, elem in ET.iterparse(posts, events=("end",)):
            if elem.tag != "row":
                continue
            n_posts += 1
            created = elem.get("CreationDate", "")
            body_html = elem.get("Body", "") or ""
            ptype = elem.get("PostTypeId")
            title = (elem.get("Title") or "").strip()
            elem.clear()
            if created > CUTOFF:                     # post-LLM post: drop
                continue
            text = strip_html(body_html)
            if wc(text) < 300:                       # need full passages
                continue
            if not looks_english(text):
                continue
            kind = "question" if ptype == "1" else "answer"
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
                    "source": (f"Stack Exchange /{site} | {kind}"
                               + (f" | {title}" if title else "")),
                    "date": f"{created} (post CreationDate, <= {CUTOFF})",
                    "n_words": n,
                })
                n_site += 1
                if len(records) >= TARGET:
                    break
            if n_site >= MAX_PER_SITE:   # site cap: stop parsing this site
                break
        per_site[site] = n_site
        print(f"{site}: +{n_site} passages (total {len(records)})", flush=True)

    stats = write_passages(POOL, REGISTER, records)
    manifest = {
        "pool": POOL,
        "register": REGISTER,
        "source": "Stack Exchange official data dumps (Internet Archive item "
                  "`stackexchange`)",
        "source_url": "https://archive.org/details/stackexchange",
        "snapshot_date": "dump downloaded 2026-12-24 (dumps refresh monthly; "
                         "post-2021 posts filtered out)",
        "license": "CC BY-SA 4.0 (Stack Exchange posts)",
        "download_date": "2026-12-24",
        "date_proof": ("Per-post: each kept record carries the post's own "
                       "CreationDate, and the builder hard-drops anything "
                       "created after 2021-12-31, so no post-ChatGPT text "
                       "can enter the pool. Raw dumps do contain recent "
                       "posts; the date filter is the whole point here."),
        "pre_llm": True,
        "n_docs": sum(per_site.values()),
        "per_site_passages": per_site,
        "passage_target_words": "300-600 (drop tails < 300)",
        "stats": stats,
        "dedup": {
            "policy": "normalized 8-word shingles (Phase-0 approach)",
            "reference_corpora": ["Combined_Dataset.csv (training corpus)",
                                  "phase0-eval-frozen eval sets x15",
                                  "within-pool accepted passages"],
            "dropped_duplicate_passages": idx.dropped_dup,
        },
        "builder": "scripts/pools/build_qa_technical.py",
    }
    with open(REPO / "data" / "pools" / POOL / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("qa_technical:", stats, flush=True)


if __name__ == "__main__":
    main()
