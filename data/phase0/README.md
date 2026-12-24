# Phase 0 data layout

Everything under `data/phase0/` serves the frozen evaluation foundation.
**The sets in `eval_sets/` are evaluation-only — no training code may read or
sample from them.** `eval_sets/README.md` is the freeze statement.

```
data/phase0/
├── raid/            raw RAID train split (raid/raw/train.csv, 11.8 GB, NOT committed) + manifest.json
├── m4/              raw M4 English-domain jsonl files (227 MB, NOT committed) + manifest.json
├── hc3/             raw HC3 jsonl files (141 MB, NOT committed) + manifest.json
├── human_pre2022/   raw Gutenberg classics (7.2 MB, NOT committed) + manifest.json
├── turingbench/     raw TuringBench V1 zip (239 MB, NOT committed) + manifest.json
├── esl/             raw ELLIPSE corpus csv (9.5 MB, NOT committed) + manifest.json (incl. gated-dataset notes)
└── eval_sets/       THE FROZEN SETS (committed): jsonl + checksums + manifest + README
```

Each raw directory carries a `manifest.json` with source URL, size, download
date, license and caveats. Raw files are local-only; rebuild them with the
URLs in the manifests if needed.

Gated / not fetched (documented, not fought):

| dataset | status |
|---|---|
| TOEFL11 (ETS) | gated — ETS license required |
| PERSUADE 2.0 | Kaggle competition terms required |
| ICNALE | application/registration required |
| PELIC | public repo but Git LFS objects did not resolve here |
| RAID-test | skipped deliberately: labels are leaderboard-held-out |

Rebuild the frozen sets from raw with:

```
.venv/bin/python scripts/build_phase0_eval_sets.py
```

The builder dedupes every candidate against the project's training corpus
(`Combined_Dataset.csv`) using normalized 8-word shingles before anything is
written, and the sampling seed (20221231) is fixed, so a rebuild reproduces
the same sets.
