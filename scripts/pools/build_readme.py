#!/usr/bin/env python
"""Generate data/pools/README.md from the per-pool manifests.

Usage (repo root): .venv/bin/python scripts/pools/build_readme.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import POOLS, REPO


def fmt_size(n_bytes: int) -> str:
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.2f} GB"
    if n_bytes >= 1e6:
        return f"{n_bytes / 1e6:.1f} MB"
    return f"{n_bytes / 1e3:.0f} kB"


def main() -> None:
    rows = []
    total_p = 0
    total_b = 0
    for pool_dir in sorted(POOLS.iterdir()):
        mf = pool_dir / "manifest.json"
        if not mf.exists():
            continue
        m = json.load(open(mf))
        p = m["stats"]["passages"]
        b = m["stats"]["bytes"]
        total_p += p
        total_b += b
        rows.append(
            f"| `{pool_dir.name}` | {m['register']} | {p:,} | {fmt_size(b)} "
            f"| {m['snapshot_date']} | {m['license']} |")
    table = "\n".join(rows)

    body = f"""# Pre-LLM human text pools

Human-only text pools for detector training, every passage **provably
pre-ChatGPT (before 2022-11-30)**. Each pool lives in
`data/pools/<pool>/`:

- `passages.jsonl` — one JSON object per line:
  `{{"text", "pool", "register", "source", "date", "n_words"}}`,
  passages 300-600 words (dropped below 200), cleaned (HTML/markdown/URL
  artifacts stripped, cheap non-English filter applied), and **deduped**
  within-pool and against the project training corpus (`Combined_Dataset.csv`)
  and all 15 frozen phase-0 eval sets via normalized 8-word shingles — the
  same policy as `phase0-eval-foundation:scripts/build_phase0_eval_sets.py`.
- `manifest.json` — source URL, snapshot date, license, download date,
  doc/passages counts, and the pool's **date-proof**.
- `passages.sample.jsonl` — a <=5 MB committed sample of the pool.
- `raw/` — downloads, **not committed** (git-ignored).

Big files are not in git by design (100 MB/file GitHub limit); the download
and build scripts under `scripts/pools/` reproduce everything.

## Pools

| pool | register | passages | passages.jsonl | snapshot date | license |
|---|---|---|---|---|---|
{table}

**Total: {total_p:,} passages, {fmt_size(total_b)} of passage text.**

## Date-proofs, one line each

- **literary** — Project Gutenberg distributes only works first published
  before 1929-01-01 (US public domain); verbatim book prose.
- **encyclopedic** — official 2022-03-01 enwiki dump (archive.org
  `enwiki-20220301`); every revision predates the snapshot. The post-LLM
  HF mirror `wikimedia/wikipedia` (2023-11) was deliberately NOT used.
- **academic** — SummaDataset arXiv corpus (Cohan et al. 2018), collected
  2016; every arXiv id has YYMM <= 1608 (kept per passage).
- **qa_technical** — Stack Exchange dumps refresh monthly, so per-post
  `CreationDate` is hard-filtered to <= 2021-12-31 and kept per passage.
- **casual_messy** — Webis-TLDR-17, crawled and published in 2017
  (pool-level proof; the corpus has no per-post dates).
- **web_misc** — C4 `en` is built from Common Crawl 2019-04..2020-05 only;
  each record's crawl `timestamp` is kept per passage.

## Verification

```bash
# rebuild any pool (after running download_all.sh)
.venv/bin/python scripts/pools/build_literary.py   # ... etc.
```
"""
    out = POOLS / "README.md"
    out.write_text(body, encoding="utf-8")
    print(f"wrote {out} ({total_p:,} passages total)")


if __name__ == "__main__":
    main()
