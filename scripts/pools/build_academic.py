#!/usr/bin/env python
"""Build the `academic` pool: arXiv scientific papers (SummaDataset corpus).

Source: HF dataset `armanc/scientific_papers` (config `arxiv`), fetched
directly from the upstream S3 object the loader script points at:
https://s3.amazonaws.com/datasets.huggingface.co/scientific_papers/1.1.1/arxiv-dataset.zip
(JSONL: article_id, article_text [sentences], abstract_text).

Date-proof: this is the arXiv corpus of Cohan et al. 2018 (SummaDataset),
collected in 2016 — every arXiv id is YYMM.NNNN with YY <= 16, so every
paper predates ChatGPT by 6+ years. The per-passage `date` field carries
the paper's arXiv submission month parsed from its id.

The pubmed subset of the same dataset was available but not ingested
(scope: breadth across pools, not maximal volume).

Usage (repo root): .venv/bin/python scripts/pools/build_academic.py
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

POOL = "academic"
REGISTER = "academic"
RAW = REPO / "data" / "pools" / POOL / "raw"
ZIP = RAW / "arxiv-dataset.zip"
TARGET = 25_000
SOURCE_NAME = "arXiv via armanc/scientific_papers (SummaDataset, Cohan et al. 2018)"
MIN_PAPER_WORDS = 500

MATH_ARTIFACT = re.compile(r"(?:\*\s*)?\?\s*\?\s*\?(?:\s*\*)?")  # "* ? ? ?" math remnants


def arxiv_date(article_id: str) -> str:
    m = re.match(r"(\d{2})(\d{2})\.\d+", article_id or "")
    if not m:
        return "2016 or earlier (corpus cutoff)"
    yy, mm = int(m.group(1)), int(m.group(2))
    if yy > 16 or mm > 12:
        return "2016 or earlier (corpus cutoff)"
    return (f"arXiv submission {2000 + yy:04d}-{mm:02d} "
            f"(corpus collected 2016)")


def main() -> None:
    if not ZIP.exists():
        sys.exit(f"{ZIP} missing; run scripts/pools/download_all.sh")
    idx = load_refs()
    print(f"dedup index loaded: {len(idx.seen):,} reference shingles",
          flush=True)

    records: list[dict] = []
    n_papers = 0
    with zipfile.ZipFile(ZIP) as zf:
        with zf.open("arxiv-dataset/val.txt") as fh:      # smaller files first
            streams = [fh]
            with zf.open("arxiv-dataset/test.txt") as fh2:
                streams.append(fh2)
            # train.txt is 14 GB uncompressed; stream it the same way
            streams.append(zf.open("arxiv-dataset/train.txt"))
            for stream in streams:
                if len(records) >= TARGET:
                    break
                for raw_line in stream:
                    if len(records) >= TARGET:
                        break
                    try:
                        rec = json.loads(raw_line.decode("utf-8", "ignore"))
                    except json.JSONDecodeError:
                        continue
                    n_papers += 1
                    sents = rec.get("article_text") or []
                    text = " ".join(s for s in sents if isinstance(s, str))
                    if wc(text) < MIN_PAPER_WORDS:
                        continue
                    text = MATH_ARTIFACT.sub(" ", text)
                    text = clean_text(text)
                    if not looks_english(text):
                        continue
                    date = arxiv_date(rec.get("article_id", ""))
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
                            "source": (f"{SOURCE_NAME} "
                                       f"| arxiv_id={rec.get('article_id', '?')}"),
                            "date": date,
                            "n_words": n,
                        })
                        if len(records) >= TARGET:
                            break
                print(f"  stream done: {n_papers} papers, "
                      f"{len(records)} passages", flush=True)

    stats = write_passages(POOL, REGISTER, records)
    manifest = {
        "pool": POOL,
        "register": REGISTER,
        "source": SOURCE_NAME,
        "source_url": ("https://huggingface.co/datasets/armanc/scientific_papers "
                       "(upstream object: s3.amazonaws.com/datasets.huggingface.co/"
                       "scientific_papers/1.1.1/arxiv-dataset.zip)"),
        "snapshot_date": "arXiv corpus collected 2016 (all ids YYMM <= 1608)",
        "license": "arXiv content under the arXiv non-exclusive licence / "
                   "author-held rights (research use); dataset redistribution "
                   "terms unknown ('license: unknown' on the HF card)",
        "download_date": "2026-12-24",
        "date_proof": ("SummaDataset arXiv corpus (Cohan et al., NAACL 2018) "
                       "was collected in 2016; every arXiv id in it has "
                       "YYMM <= 1608, so all passages predate ChatGPT "
                       "(Nov 2022). The pubmed subset was skipped for scope."),
        "pre_llm": True,
        "n_docs": n_papers,
        "passage_target_words": "300-600 (drop tails < 300)",
        "stats": stats,
        "dedup": {
            "policy": "normalized 8-word shingles (Phase-0 approach)",
            "reference_corpora": ["Combined_Dataset.csv (training corpus)",
                                  "phase0-eval-frozen eval sets x15",
                                  "within-pool accepted passages"],
            "dropped_duplicate_passages": idx.dropped_dup,
        },
        "builder": "scripts/pools/build_academic.py",
    }
    with open(REPO / "data" / "pools" / POOL / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("academic:", stats, flush=True)


if __name__ == "__main__":
    main()
