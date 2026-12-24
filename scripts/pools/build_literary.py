#!/usr/bin/env python
"""Build the `literary` pool: Project Gutenberg public-domain literature.

Source: HF dataset `sedthh/gutenberg_english` (48,284 English public-domain
books scraped from gutenberg.org in March 2023). We ingest 9 parquet shards
(~9k books) and split every book into 300-600 word passages.

Date-proof: Project Gutenberg's US catalogue only contains works first
published before 1 January 1929 (public domain), so no passage can post-date
ChatGPT (Nov 2022) in origin. Passage text is verbatim book prose.

Usage (repo root): .venv/bin/python scripts/pools/build_literary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO, DedupIndex, clean_text, load_refs, looks_english,
                    split_passages, wc, write_passages)

import pyarrow.parquet as pq

POOL = "literary"
REGISTER = "literary"
RAW = REPO / "data" / "pools" / POOL / "raw"
TARGET = 45_000          # stop once this many passages accepted
MAX_PER_BOOK = 12        # spread passages across many books, not few long ones
SOURCE_NAME = ("Project Gutenberg via HF sedthh/gutenberg_english "
               "(scraped from gutenberg.org 2023-03)")
DATE = "pre-1929 (publication)"


def pg_footer_re():
    import re
    return re.compile(r"\*\*\*\s*(START|END) OF (THE )?PROJECT GUTENBERG.*",
                      re.IGNORECASE)


def clip_book(text: str) -> str:
    """Remove the Project Gutenberg boilerplate header/footer."""
    lines = text.split("\n")
    start, end = 0, len(lines)
    in_body = False
    for i, ln in enumerate(lines):
        if not in_body and "*** START OF" in ln.upper():
            in_body = True
            start = i + 1
        elif "*** END OF" in ln.upper():
            end = i
            break
    return "\n".join(lines[start:end])


def main() -> None:
    idx = load_refs()
    print(f"dedup index loaded: {len(idx.seen):,} reference shingles",
          flush=True)

    shards = sorted(RAW.glob("train-*.parquet"))
    if not shards:
        sys.exit(f"no parquet shards in {RAW}; run scripts/pools/download_all.sh")
    footer = pg_footer_re()
    records: list[dict] = []
    n_books = 0
    n_books_used = 0
    for shard in shards:
        if len(records) >= TARGET:
            break
        table = pq.read_table(shard, columns=["TEXT", "METADATA"])
        for text, meta in zip(table.column("TEXT").to_pylist(),
                              table.column("METADATA").to_pylist()):
            if len(records) >= TARGET:
                break
            n_books += 1
            if not isinstance(text, str) or wc(text) < 500:
                continue
            md = {}
            try:
                md = json.loads(meta or "{}")
            except json.JSONDecodeError:
                pass
            book_id = md.get("text_id", "?")
            title = (md.get("title") or "").strip()
            body = clip_book(text)
            # long raw prose: clean once per passage after splitting? No —
            # split on the raw text with newlines collapsed first.
            flat = clean_text(" ".join(body.split()))
            if not looks_english(flat):
                continue
            passages = split_passages(flat)
            kept_here = 0
            for p in passages:
                if kept_here >= MAX_PER_BOOK:
                    break
                if wc(p) < 300:      # full passages only; tails (<300) dropped
                    continue
                if not idx.is_fresh(p):
                    continue
                idx.add(p)
                records.append({
                    "text": p,
                    "pool": POOL,
                    "register": REGISTER,
                    "source": f"{SOURCE_NAME} | gutenberg_id={book_id} "
                              f"| title={title}",
                    "date": DATE,
                    "n_words": wc(p),
                })
                kept_here += 1
            if kept_here:
                n_books_used += 1
        print(f"{shard.name}: {len(records)} passages "
              f"({n_books} books seen)", flush=True)

    stats = write_passages(POOL, REGISTER, records)
    manifest = {
        "pool": POOL,
        "register": REGISTER,
        "source": SOURCE_NAME,
        "source_url": ("https://huggingface.co/datasets/sedthh/gutenberg_english "
                       "(mirror of gutenberg.org plain-text editions)"),
        "snapshot_date": "2023-03-17 (mirror); texts are public-domain works "
                         "first published before 1929-01-01",
        "license": "Project Gutenberg License (public domain texts)",
        "download_date": "2026-12-24",
        "date_proof": ("Project Gutenberg (US) only distributes works in the "
                       "US public domain, i.e. first published before "
                       "1929-01-01, so every passage predates ChatGPT "
                       "(Nov 2022) by decades. Passage text is verbatim book "
                       "prose; only PG boilerplate was removed."),
        "pre_llm": True,
        "n_docs": n_books_used,
        "n_docs_seen": n_books,
        "passage_target_words": "300-600 (drop tails < 300)",
        "stats": stats,
        "dedup": {
            "policy": "normalized 8-word shingles (Phase-0 approach)",
            "reference_corpora": ["Combined_Dataset.csv (training corpus)",
                                  "phase0-eval-frozen eval sets x15",
                                  "within-pool accepted passages"],
            "dropped_duplicate_passages": idx.dropped_dup,
        },
        "builder": "scripts/pools/build_literary.py",
    }
    with open(REPO / "data" / "pools" / POOL / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("literary:", stats, flush=True)


if __name__ == "__main__":
    main()
