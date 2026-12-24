# Audit: `data/deepseek/` 10k AI-vs-human dataset

Audited at commit `619d90e` (branch `origin/main`), dataset added in `6b59647`
("Add DeepSeek 10k AI-vs-human dataset (content-paired)"). All files read via
`git show origin/main:<path>`; analysis run with the repo `.venv` (pandas 2.x,
sklearn 1.10, scipy).

## TL;DR

The dataset is **better than the old data but not a clean/fair test**. The two
headline claims are **partly real**:

- **Content-pairing is REAL.** Every one of the 5,000 AI rows is generated from a
  specific paired human text (verified 5,000/5,000 from the stored prompts), and
  that human text is in the dataset. This genuinely removes the *topic* confound.
- **Length calibration is REAL.** Mean paired length ratio (AI words / human
  words) = **0.965** (median 0.969) — matching the documented ≈0.97. Class means
  are within ~3–5%.

But the dataset still carries a strong **stylometric (surface) confound**: a
classifier using **no word content at all** separates human from AI at **86–89%
accuracy**, and **punctuation alone** reaches **72%**. A real content model
(TF-IDF) reaches 96.6%. So the dataset remains easy to "win" on formatting
artifacts rather than content — the same *kind* of problem as the older data,
just subtler.

## 1. How the dataset is actually built (pipeline trace)

1. `scripts/build_human.py` — assembles `human_5000.csv`: takes type-0 rows from
   the repo root CSVs (AIGTxt science abstracts + `ratthachat/writing-prompts`
   Reddit fiction), dedupes on case/whitespace-normalised text, tops the science
   side up to 2,500 with fresh AIGTxt abstracts, and takes 2,500 fiction. Output
   = 2,500 + 2,500 = 5,000 unique human texts.
2. `scripts/generate.py --pair human_5000.csv` — `build_paired_jobs()` reads the
   human CSV, splits it into sci/story source lists, and for job `i` builds the
   prompt with `genlib.compose_paired_prompt(sci_src[i % len(sci_src)], ...)`.
   **The paired human text is embedded verbatim in the prompt** (`SCI_PAIR` /
   `STORY_PAIR` templates). 3,000 sci + 3,000 story jobs (6,000 attempts). Output
   appended to `raw_ai.jsonl` (one record per attempt, with `prompt`, `text`,
   `ok`, `reason`, `usage`).
3. `scripts/validate.py` — `build()` keeps `ok` rows, strips text, does a global
   normalised dedupe against the human set + itself, and takes the **first 2,500
   valid sci and 2,500 valid story in file order**; writes `dataset.csv`
   (`text,type,source`) and `metadata.json`.

**Is content-pairing real in the code? YES.** The prompt is literally built from
the paired human text, and `raw_ai.jsonl` stores that prompt. Reconstructing the
source from each prompt and matching against `dataset.csv`:

- **5,000 / 5,000** AI rows matched to a paired human source.
- **5,000 / 5,000** of those sources are present in the human half of the dataset.
- 4,910 distinct humans used; 4,820 used by 1 AI text, 90 used by 2 (max 2). So
  pairing is effectively 1:1.

This is a real design improvement: human and AI share subjects, so a detector
cannot use topic to separate them.

## 2. Length calibration — real

Word-count distributions (`dataset.csv`, `.str.split()`):

| class:source | n | mean | sd | median | min | max |
|---|---|---|---|---|---|---|
| 0:AIGTxt-abstract | 2500 | 174.0 | 55.3 | 168 | 38 | 514 |
| 1:deepseek-…-abstract | 2500 | 165.5 | 52.8 | 161 | 40 | 499 |
| 0:reddit-writingprompts | 2500 | 131.6 | 27.7 | 138 | 51 | 170 |
| 1:deepseek-…-story | 2500 | 128.9 | 30.2 | 136 | 45 | 175 |

- Overall human mean 152.8 vs AI 147.2 (≈3.7% apart).
- **Paired ratio** AI_words / human_words: mean **0.965**, median 0.969 — the
  documented calibration (`pair_calib` 1.32 sci / 1.19 story applied to the
  *requested* length) really does land the output at ≈0.97× the human length.
- Distributions overlap heavily but are *not* identical: KS p = 2.7e-20 overall,
  sci p = 8.1e-5, story p = 8.4e-21 (story is tight so a 2-word mean gap is
  significant). Length is approximately matched, not exactly.

## 3. Data-quality / leakage risks

### (a) Duplicates — clean
- 10,000 rows, **10,000 unique** normalised texts. **0** duplicates within a
  class, **0** keys shared across classes, **0** nulls, **0** empty.

### (b) AI near-duplicate of its paired human — the biggest data-quality risk
Because each AI text is a *paraphrase* of its paired human text, overlap is
substantial and sometimes verbatim:

- Token Jaccard (AI vs paired human): mean **0.250** (sci 0.318, story 0.183),
  max 0.639.
- Word-level difflib ratio: mean 0.238; 161 pairs > 0.5, 21 > 0.6, 1 > 0.7.
- **Verbatim word runs**: **676 pairs share a ≥8-word run, 305 ≥10, 155 ≥12,
  71 ≥15, max 41 words**. The 41-word run is an entire reference list
  ("Banner et al. [4], Banner and Ghomrasni [5], McKean and Shepp [31], …")
  reproduced verbatim — driven by the prompt explicitly asking the model to
  include the source's bracketed citations. So **≈13.5% of pairs contain an
  ≥8-word verbatim span**; the "do not copy sentences" instruction was not fully
  honoured.

Note this pairing also *mitigates* classic content leakage: content maps to both
classes, so memorising a subject does not leak the label.

### (c) Refusals / empty / truncated — essentially none
- Generation-time rejections (from `raw_ai.jsonl` `ok=False`, 119 = 2.0%):
  `no_final_punctuation` 64, `too_long` 51, `too_short` 4.
- In the final set: 0 empty; 3 texts < 45 words (min 38/40). 41 AI texts end in
  "?" (all dialogue); human side has 23 ending "!", a few in ","/")" — minor noise.

### (d) Surface artifacts that separate the classes — the biggest fairness risk
Features computed with **no word identity** (lengths, punctuation counts, casing,
lexical-diversity ratio). 5-fold CV on all 10,000 rows:

| feature set | accuracy |
|---|---|
| Word count only | 0.530 |
| **Punctuation counts only** | **0.718** |
| Strict structural (punct + casing + length counts) | 0.802 |
| **All surface features (LogReg)** | **0.860** |
| **All surface features (RandomForest)** | **0.891** |
| Per-domain surface-only (RF): sci 0.888 / story 0.896 | |
| Content baseline: TF-IDF word(1,2) + LogReg | 0.966 |

Top surface discriminators and class means:

| feature | human | AI |
|---|---|---|
| type-token ratio (unique/total) | 0.679 | **0.757** |
| avg word length | 5.04 | 5.39 |
| commas | 9.17 | 10.06 |
| parentheses "(" | 1.30 | **0.28** |
| digits | 8.04 | **3.94** |
| contractions | 1.08 | 1.81 |

The parenthesis/digit gap is concentrated in science: human sci has 2.53 "(" and
14.76 digits vs AI sci 0.55 "(" and 7.50 digits. The model paraphrased the prose
but **dropped the numeric/statistical content and parentheticals** of the source
abstract, leaving a systematically "cleaner" style. This lets a detector reach
~72–89% with zero semantic content. (Per-domain RF at 0.89 shows this is not just
a sci-vs-story domain effect.)

## 4. Do the tests validate the README claims?

`tests/test_genlib.py` and `tests/test_validate.py` are **legitimate unit tests**
of the helper functions — prompt determinism, that the source is embedded,
`clean_output` strips preambles/markdown, `is_valid` rejects refusals, `norm`,
`dedupe`, `balance`, `is_bad`, and a synthetic end-to-end `build()` (2 humans,
4 raw rows) that checks per-domain cap + dedupe-against-human.

But they are **not** dataset-integrity tests. Nothing asserts the README's
headline claims about the *real* files: no test checks 5,000/5,000 balance, the
2,500/2,500 domain split, content-pairing, length matching, or AI↔human
near-duplication. Also, `validate.is_bad()` / `drop_invalid()` are tested but
**never called by `build()`** — the actual pipeline relies on the generation-time
`ok` flag (`genlib.is_valid`), so that validation path is dead code w.r.t. the
dataset. The tests would all pass even if the produced dataset were unbalanced or
full of paraphrases.

## 5. Bottom line

- **Content-pairing: real** (verified 5,000/5,000). Removes the topic confound —
  a genuine improvement over topic-unmatched older data.
- **Length calibration: real** (paired ratio ≈0.965; means within 3–5%).
- **Hygiene: good** (0 duplicates, 0 nulls, ~2% generation rejects, no refusals).
- **But the dataset is still NOT a fair test.** A content-free surface classifier
  reaches **86–89%** (punctuation alone 72%). The dominant residual confound is
  stylometric: higher lexical diversity, longer words, more commas/contractions,
  and (in science) far fewer parentheses/digits in the AI half. A detector can
  score high on formatting artifacts without any content understanding.
- **Worst data-quality finding:** the AI half is a paraphrase of its human source,
  with **13.5% of pairs sharing an ≥8-word verbatim span** (up to 41 words), so
  the classes are lexically entangled at the pair level.

Verdict: fairer than the older data on *topic*, but it still has a strong
*style/format* confound — not yet a clean content-matched detection benchmark.

---

## Sources / evidence

Files (read from `origin/main`):

```
git show origin/main:data/deepseek/README.md
git show origin/main:data/deepseek/metadata.json
git show origin/main:scripts/genlib.py scripts/generate.py scripts/build_human.py scripts/validate.py
git show origin/main:tests/test_genlib.py tests/test_validate.py
git show origin/main:prompts/deepseek-generation.md
git show origin/main:data/deepseek/{dataset.csv,human_5000.csv,raw_ai.jsonl,gen.log} > /tmp/ds/...
```

Key numbers (all reproduced with the commands below):

```
shape=(10000, 3); type 0=5000 / 1=5000; each source=2500; nulls=0
unique normalised texts=10000; within-class dups=0; cross-class shared keys=0
word-count means: human 152.8 / AI 147.2; sci 174.0 vs 165.5; story 131.6 vs 128.9
paired length ratio (AI/human): mean 0.965, median 0.969
pairing: 5000/5000 AI matched to a paired human source; 4910 distinct humans; max 2 AI/human
similarity AI-vs-paired-human: Jaccard mean 0.250 (sci 0.318 / story 0.183); word difflib 0.238
verbatim runs: >=8w: 676; >=10w: 305; >=12w: 155; >=15w: 71; max 41 (reference list)
invalid reasons: no_final_punctuation 64, too_long 51, too_short 4 (119 = 2.0%)
surface-only CV accuracy: wc-only 0.530; punctuation-only 0.718; strict-structural 0.802; RF(all) 0.891; LogReg(all) 0.860
content baseline TF-IDF(1,2)+LogReg: 0.966
class means: TTR 0.679 vs 0.757; avg_word_len 5.04 vs 5.39; "(" 1.30 vs 0.28; digits 8.04 vs 3.94; contractions 1.08 vs 1.81
```

Representative command (lengths, pairing, similarity, surface classifier) — a
single `.venv` script that: loads `dataset.csv` with pandas; parses the paired
source out of each `prompt` in `raw_ai.jsonl` via
`re.search(r"(?:Abstract|Writing):\n(.*?)\n\nRequirements:", prompt, re.S)`;
matches AI rows to sources on normalised text; computes Jaccard / `difflib`
word ratios / longest common run; and fits `RandomForestClassifier` /
`LogisticRegression` on 32 non-content features with `StratifiedKFold(5)`. Full
scripts and the exact per-run output are captured above.

Reproduction note: the README's `generate.py` line says `--n-sci 3000 --n-story
3000` (6,000 attempts) which matches `metadata.json` `attempts: 6000` /
`valid_attempts: 5881`, though the script default is 2500/2500.
