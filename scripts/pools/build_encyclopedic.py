#!/usr/bin/env python
"""Build the `encyclopedic` pool: English Wikipedia, snapshot 2022-03-01.

Source: Internet Archive item `enwiki-20220301` (full pages-articles-
multistream XML dump of the 2022-03-01 Wikipedia snapshot, downloaded from
archive.org). We ingest 14 multistream .bz2 files (~1 GB) and split article
bodies into 300-600 word passages.

WARNING honored: `wikimedia/wikipedia` on HF is a 2023-11 snapshot — post-LLM,
contamination risk, NOT used.

Date-proof: the dump is the official 2022-03-01 snapshot; every article
revision in it was last edited on or before 2022-03-01, i.e. before ChatGPT.

Usage (repo root): .venv/bin/python scripts/pools/build_encyclopedic.py
"""

from __future__ import annotations

import bz2
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REPO, clean_text, load_refs, looks_english, split_passages,
                    wc, write_passages)

POOL = "encyclopedic"
REGISTER = "encyclopedic"
RAW = REPO / "data" / "pools" / POOL / "raw"
TARGET = 40_000
SOURCE_NAME = "English Wikipedia, snapshot 2022-03-01"
DATE = "2022-03-01 (dump snapshot)"
MIN_ARTICLE_WORDS = 400     # only articles long enough for >=1 full passage

try:
    import mwparserfromhell
except ImportError:
    mwparserfromhell = None


def wikitext_to_plain(text: str) -> str:
    """Wikitext -> plain prose (templates, links, tables, refs removed)."""
    if mwparserfromhell is not None:
        try:
            return mwparserfromhell.parse(text).strip_code().strip()
        except Exception:
            pass
    # regex fallback (lossy but acceptable)
    import re
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", text)
    return text


def local(el, name):
    """First child whose tag's local name matches (the dump XML carries a
    MediaWiki default namespace, so './ns' style lookups return None)."""
    for child in el:
        if child.tag.rsplit("}", 1)[-1] == name:
            return child
    return None


def main() -> None:
    idx = load_refs()
    print(f"dedup index loaded: {len(idx.seen):,} reference shingles",
          flush=True)

    dumps = sorted(RAW.glob("enwiki-20220301-pages-articles-multistream*.bz2"))
    if not dumps:
        sys.exit(f"no wikipedia dumps in {RAW}; run scripts/pools/download_all.sh")
    records: list[dict] = []
    n_pages = n_articles = 0
    for dump in dumps:
        if len(records) >= TARGET:
            break
        with bz2.open(dump, "rt", encoding="utf-8", errors="ignore") as fh:
            for event, elem in ET.iterparse(fh, events=("end",)):
                tag = elem.tag.rsplit("}", 1)[-1]
                if tag != "page":
                    continue
                n_pages += 1
                if len(records) >= TARGET:
                    break
                ns_el = local(elem, "ns")
                ns = ns_el.text if ns_el is not None else "0"
                is_redirect = local(elem, "redirect") is not None
                title_el = local(elem, "title")
                title = title_el.text if title_el is not None else ""
                rev = local(elem, "revision")
                raw = (local(rev, "text").text or "") if rev is not None else ""
                elem.clear()
                if is_redirect or ns != "0":
                    continue
                if wc(raw) < MIN_ARTICLE_WORDS:
                    continue
                n_articles += 1
                plain = clean_text(wikitext_to_plain(raw))
                # drop boilerplate-heavy leads ("may refer to", lists)
                if not looks_english(plain):
                    continue
                for p in split_passages(plain):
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
                        "source": f"{SOURCE_NAME} | article={title}",
                        "date": DATE,
                        "n_words": n,
                    })
                    if len(records) >= TARGET:
                        break
        print(f"{dump.name}: {len(records)} passages "
              f"({n_pages} pages, {n_articles} articles kept)", flush=True)

    stats = write_passages(POOL, REGISTER, records)
    manifest = {
        "pool": POOL,
        "register": REGISTER,
        "source": SOURCE_NAME,
        "source_url": ("https://archive.org/details/enwiki-20220301 "
                       "(official dumps.wikimedia.org snapshot re-hosted by "
                       "the Internet Archive)"),
        "snapshot_date": "2022-03-01",
        "license": "CC BY-SA 3.0 / GFDL (Wikipedia)",
        "download_date": "2026-12-24",
        "date_proof": ("Official 2022-03-01 enwiki dump: every article "
                       "revision in it was last edited on or before "
                       "2022-03-01, eight months before ChatGPT. "
                       "wikimedia/wikipedia (2023-11) was deliberately NOT "
                       "used because it is post-LLM."),
        "pre_llm": True,
        "n_docs": n_articles,
        "n_pages_seen": n_pages,
        "passage_target_words": "300-600 (drop tails < 300)",
        "stats": stats,
        "dedup": {
            "policy": "normalized 8-word shingles (Phase-0 approach)",
            "reference_corpora": ["Combined_Dataset.csv (training corpus)",
                                  "phase0-eval-frozen eval sets x15",
                                  "within-pool accepted passages"],
            "dropped_duplicate_passages": idx.dropped_dup,
        },
        "builder": "scripts/pools/build_encyclopedic.py",
    }
    with open(REPO / "data" / "pools" / POOL / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("encyclopedic:", stats, flush=True)


if __name__ == "__main__":
    main()
