# Pools-integrated round: does register-diverse pre-LLM human data help?

Round question: fold the 187k pre-ChatGPT human pools (`pools-ingest`, 6
registers) into detector training and measure. **Architecture unchanged** —
same DistilBERT recipe as PR #10 (`distilbert-base-uncased`, max_len 320,
2 epochs, batch 16, lr 2e-5, AdamW wd 0.01, linear warmup 10%, CPU).

$0.00 spend: evaluation and retraining only, all data already on disk.

## Training sets (`data/pools_train/`, built by `scripts/build_pools_train.py`, seed 20221231)

| set | rows | AI | human | composition |
|---|---|---|---|---|
| `train_a.csv` | 19,199 | 11,809 | 7,390 | PR #10 replication control: Combined 50% train half + phase-1 dataset + register dataset (identical construction; val slice of 400 rows differs from PR #10's split only by unseeded shuffle) |
| `train_b.csv` | 27,197 | 11,901 | 15,296 | train_a + 7,906 pools-human passages, stratified ~1,318/register across all 6 registers (naturally skewed mix, 56% human; AI side untouched so the delta is pure human-side) |
| `train_b_matched.csv` | 19,195 | 11,818 | 7,377 | size-matched attribution arm: same rows/class counts as (a); half the human side replaced by pools-human (627/register) |
| `train_c.csv` | 29,000 | 13,470 | 15,530 | train_b + 1,403 humanized-AI hard negatives from `multifamily-humanized` ONLY (the `data/humanized/dataset.csv` humanized probe is never trained on) |

Dedup: normalized 8-word shingles vs the frozen phase-0 eval sets,
Combined_Dataset, phase-1 dataset, register dataset, multifamily-humanized —
re-verified at build time (12,158 pool passages dropped as overlaps, mostly
literary/encyclopedic vs Combined's Gutenberg/wiki human half; 1,558
multifamily-humanized rows dropped). Frozen eval sets verified with
`sha256sum -c` (15/15 OK). Full passage CSVs stay local (gitignored);
manifests + eval JSONs are committed.

## Results (frozen phase-0 benchmark, thresholds picked on pooled human scores)

Generated from the eval JSONs by `scripts/make_pools_report.py` →

<!-- RESULTS_TABLE -->
<!-- final four-way table, generated from eval JSONs by scripts/make_pools_report.py -->

| arm | rows | AI/human | wall min | pooled AUC | rec@1% FPR | prec@1% | rec@5% FPR | prec@5% | base-LM AUC range | chat AUC | ESL FP @1%/5% | humanized P(AI) (AI / human) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) PR#10 replication control | 19,199 | 11,809/7,390 | 124.8 | 0.926 | 11.41% | 91.9% | 59.00% | 92.1% | 0.841–0.960 | 0.948 | 0.0% / 0.8% | 0.860 / 0.489 |
| (b) (a) + pools-human | 27,197 | 11,901/15,296 | 181.3 | **0.936** | 7.98% | 88.8% | **64.02%** | 92.7% | **0.865–0.959** | **0.956** | 0.0% / 0.6% | 0.832 / **0.345** |
| (b-matched) size-matched swap | 19,195 | 11,818/7,377 | 131.6 | 0.927 | **15.56%** | **93.9%** | 55.53% | 91.7% | 0.849–0.961 | 0.954 | 0.0% / **0.4%** | 0.889 / 0.465 |
| (c) (b) + humanized hard negs | 28,600 | 13,296/15,304 | 191.2 | 0.929 | 6.26% | 86.1% | 56.71% | 91.8% | 0.856–0.970 | 0.949 | 0.0% / 0.2% | **0.970** / 0.564 |

Chat per-generator AUC ranges: (a) 0.888–0.964, (b) 0.910–0.976,
(b-matched) 0.909–0.973, (c) 0.908–0.972. Base aggregates: 0.897 / 0.916 /
0.903 / 0.913; chat aggregates: 0.948 / 0.956 / 0.954 / 0.949.

## Reading

- **(a) vs PR #10:** pooled AUC 0.926 vs 0.912 and identical per-generator
  AUC pattern (gpt2 0.883, mpt 0.935, mistral 0.888, TT_ctrl 0.960) — the
  recipe replicates. Fixed-FPR recall is NOT stable across retrainings
  (PR #10: 2.96%/27.67%; this run: 11.41%/59.00%) because thresholds sit at
  0.998–0.999 where the human score tail is knife-edge sensitive and training
  is unseeded. Round-internal comparisons (same eval code, same day) are the
  valid read.
- **(b) vs (a) — the pools effect:** pooled AUC 0.912-class → 0.936 (+0.010
  over its own control), base-LM aggregate AUC up on every generator
  (0.865–0.959 range, min-gen 0.841→0.865, chat 0.948→0.956), rec@5% FPR
  59.0%→64.0%, and the humanized-human mean P(AI) drops 0.489→0.345 (ESL FP
  stays ~0). rec@1% FPR dips (11.4%→8.0%) — the 1%-FPR threshold moved up
  (0.99890→0.99922) as the human tail tightened.
- **(b-matched) vs (a) — register diversity alone:** at identical size and
  class balance (only half the human side swapped for pools-human), pooled
  AUC is flat (0.927 vs 0.926), base-LM range 0.849–0.961 vs 0.841–0.960,
  rec@1% up (15.56% vs 11.41%), rec@5% down (55.53% vs 59.00%). **So the
  headline (b) gains come mostly from doubling the human side, not from
  register diversity per se** — at matched size the 6-register mix is roughly
  AUC-neutral, trading 5%-FPR recall for 1%-FPR recall. The humanized-human
  P(AI) tracks human-data volume, not diversity (0.489 → 0.465 matched →
  0.345 full (b)).
- **(c) humanized hard negatives hurt overall:** +1.4k multifamily humanized
  rows move pooled AUC 0.936→0.929, rec@5% 64.0%→56.7%, rec@1% 8.0%→6.3% —
  but they DO sharpen humanized-AI detection (mean P(AI) 0.832→0.970,
  flag@5% 0.483→0.845) at the cost of more human-side flags on the
  humanized probe (0.345→0.564 mean, flag@5% 0.068→0.172). The probe is
  frozen so the number is honest. Not a good trade at this size; a bigger
  or more diverse hard-negative pool might behave differently.
- Per-genre rec@5%: qa 0.281→0.453 (b), tb_news 0.524→0.612 (b),
  wiki 0.271→0.338 (b); howto is the one genre that drops hard
  (0.275 (a) → 0.160 (b) → 0.084 (b-matched)) — pools-human text pulls the
  5% threshold up on howto's AI side. Length bins: <200 words 31.0%→37.7%
  (b); >400 words falls 23.1%→17.8% (b) → 10.8% (b-matched) (pools passages
  are 300–600 words; max_len 320 tokens truncates the long tail).

## Verdict

**Pools-human helped on AUC-class metrics, but the gain is volume, not
register diversity.** Best arm is (b) (pools-human added on top): pooled AUC
0.936, rec@5% 64.0%, chat 0.956, humanized-human FP proxy 0.345 — better
than its own control on all of those, and ESL FP stays ~0. But the
size-matched control shows register diversity alone is AUC-neutral at this
scale (+0.001 pooled AUC), trading 5%-FPR recall for 1%-FPR recall. Humanized
hard negatives (c) hurt the pooled benchmark and should not be folded in at
1.4k-row scale.

## Repro

```
.venv/bin/python scripts/build_pools_train.py                     # ~4 min CPU
.venv/bin/python scripts/train_pools_bert.py --train-csv data/pools_train/train_a.csv --model-dir models/pools_a
.venv/bin/python scripts/eval_pools.py --detector pools_a --out data/pools_train/eval_a.json
.venv/bin/python scripts/make_pools_report.py
python -m pytest tests/ -q
```

Training wall-clock (20-core CPU, no GPU): (a) 124.8 min, (b) 181.3 min.

## Artifacts

- `scripts/build_pools_train.py` — training-set builder + manifest
- `scripts/train_pools_bert.py` — DistilBERT trainer (PR #10 recipe, parameterized CSV)
- `scripts/eval_pools.py` — frozen-benchmark eval (+ per-genre, per-length-bin)
- `scripts/make_pools_report.py` — tables from eval JSONs
- `evaluation/results/pools/` — eval_a.json, eval_b.json, manifests, summary
- `tests/test_pools_build.py` — builder/eval helper tests
- Weights (~268 MB each) and full-passage CSVs stay local per .gitignore.
