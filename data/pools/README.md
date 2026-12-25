# Pre-LLM human text pools

Human-only text pools for detector training, every passage **provably
pre-ChatGPT (before 2022-11-30)**. Each pool lives in
`data/pools/<pool>/`:

- `passages.jsonl` — one JSON object per line:
  `{"text", "pool", "register", "source", "date", "n_words"}`,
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
| `academic` | academic | 25,000 | 58.0 MB | arXiv corpus collected 2016 (all ids YYMM <= 1608) | arXiv content under the arXiv non-exclusive licence / author-held rights (research use); dataset redistribution terms unknown ('license: unknown' on the HF card) |
| `casual_messy` | casual_messy | 20,000 | 38.7 MB | corpus published 2017 (Zenodo record 1043504); Reddit posts crawled before the ACL 2017 release | Webis corpus terms (research use; Reddit content under Reddit user licence) |
| `encyclopedic` | encyclopedic | 40,000 | 89.7 MB | 2022-03-01 | CC BY-SA 3.0 / GFDL (Wikipedia) |
| `literary` | literary | 45,008 | 93.2 MB | 2023-03-17 (mirror); texts are public-domain works first published before 1929-01-01 | Project Gutenberg License (public domain texts) |
| `qa_technical` | qa_technical | 32,000 | 67.7 MB | dump downloaded 2026-12-24 (dumps refresh monthly; post-2021 posts filtered out) | CC BY-SA 4.0 (Stack Exchange posts) |
| `web_misc` | web_misc | 25,000 | 53.0 MB | Common Crawl snapshots 2019-04 through 2020-05 | ODC-BY 1.0 (C4 terms) |

**Total: 187,008 passages, 400.3 MB of passage text.**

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
