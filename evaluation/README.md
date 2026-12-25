# Phase-0 evaluation foundation

Everything a detector is judged with lives here. Tests: `python -m pytest tests/ -q`.

## The calibration harness (`harness.py`)

A detector is either a callable `module:function` mapping a list of texts to AI
probabilities in [0, 1], or a JSONL of precomputed scores (`{"id", "score"}`,
aligned by id, or in eval-set order without ids).

```bash
# any future detector, evaluated on the frozen sets at fixed FPR:
.venv/bin/python evaluation/harness.py \
    --eval-set data/phase0/eval_sets/wiki.jsonl ... \
    --detector-name my-detector --detector my_package.my_module:score_fn

# precomputed scores, replayed with previously frozen thresholds:
.venv/bin/python evaluation/harness.py \
    --eval-set data/phase0/eval_sets/esl_human.jsonl \
    --detector-name my-detector --scores my_scores.jsonl \
    --thresholds my_thresholds.json --output my_esl_report.json
```

Reported per set: accuracy and AI F1 at the 0.5 threshold, ROC-AUC, the 0.5
confusion matrix, and the headline fixed-FPR block — for 1% and 5% FPR the
threshold chosen on the human scores (guaranteed realized FPR <= target, ties
handled), then recall / precision / realized FPR globally, per-genre, and per
length bin (<200 / 200-400 / >400 words). Human-only sets (the ESL probe)
report FPR only. `--freeze FILE` persists the thresholds; `--thresholds FILE`
replays them; `--pooled` evaluates several sets under ONE threshold.

Library use:

```python
from evaluation import harness
report = harness.evaluate_detector("my-detector", score_fn, texts, labels,
                                   genres, lengths_words)
harness.store_thresholds(report, "my_thresholds.json")
```

## Baseline (the honest starting number)

`baseline.py` replicates detectorv2.ipynb's `word_char_model` verbatim
(word TF-IDF 1-2 grams + char TF-IDF 3-5 grams, both `min_df=3,
sublinear_tf`, union -> LogisticRegression(max_iter=1000)), trained on the
50% stratified train half of `Combined_Dataset.csv` (random_state=0). The
frozen sets were deduped against the WHOLE training csv, so none of this is
on-distribution test data.

| view | accuracy@0.5 | AI F1@0.5 | ROC-AUC | recall @1% FPR | recall @5% FPR |
|---|---|---|---|---|---|
| notebook held-out half (on-distribution) | 0.9904 | 0.9904 | 0.9995 | — | — |
| **frozen genre sets, pooled (13,348 docs)** | 0.521 | 0.116 | **0.551** | **0.78%** (thr 0.697, precision 0.437) | **4.46%** (thr 0.544) |

Per-genre ROC-AUC / recall@1%FPR (threshold calibrated per genre):
reviews 0.78 / 16.4%, howto 0.71 / 3.0%, books 0.67 / 1.6%, finance 0.65 /
1.4%, reddit 0.59 / 2.4%, poetry 0.56 / 1.4%, news 0.53 / 1.4%, wiki 0.51 /
1.0%, academic 0.46 / 1.0%, tb_news 0.48 / 0.4%, eli5 0.41 / 1.6%, medicine
0.41 / 0.0%, qa 0.37 / 0.2%, recipes 0.37 / 1.2%.

Pooled recall@1%FPR by length bin: <200 words 0.12%, 200-400 1.29%, >400
2.46% — short texts are detected essentially never.

ESL human set (500 ELLIPSE student essays) at the pooled genre thresholds:
**0/500 flagged** at both the 1% (0.697) and 5% (0.544) thresholds; median AI
probability 0.080, p99 0.335, max 0.520. The current model does not
false-positive on student writing — it just detects almost nothing once it
leaves its training distribution (and on `recipes`/`qa` the signal inverts,
AUC < 0.5).

Raw artifacts: `results/baseline_wordchar_lr.json` (full reports incl.
per-genre and per-bin fixed-FPR tables), `results/baseline_wordchar_lr_
thresholds.json` (frozen pooled thresholds), `results/baseline_scores_esl_
human.jsonl` (ESL scores), `results/baseline_esl_at_pooled_thresholds.json`
(ESL report at the frozen thresholds).

## Reproduce

```bash
.venv/bin/python evaluation/baseline.py \
    --eval-set data/phase0/eval_sets/<each genre>.jsonl \
    --output evaluation/results/baseline_wordchar_lr.json \
    --freeze evaluation/results/baseline_wordchar_lr_thresholds.json
.venv/bin/python evaluation/score_eval_set.py \
    --eval-set data/phase0/eval_sets/esl_human.jsonl \
    --output evaluation/results/baseline_scores_esl_human.jsonl
.venv/bin/python evaluation/harness.py \
    --eval-set data/phase0/eval_sets/esl_human.jsonl \
    --detector-name baseline-wordchar-tfidf-lr \
    --scores evaluation/results/baseline_scores_esl_human.jsonl \
    --thresholds evaluation/results/baseline_wordchar_lr_thresholds.json
```
