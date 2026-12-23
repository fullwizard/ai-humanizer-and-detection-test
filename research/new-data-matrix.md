# Detector matrix — new datasets only (Combined + DeepSeek)

Broad train→test matrix for the TF-IDF → LogisticRegression detector, using **only the two new datasets**. The old Luna/Sol/Astra (GPT-6) CSVs are excluded.

- **Combined** — `Combined_Dataset.csv` (`text,type`), 5 000 human / 5 000 AI.
- **DeepSeek** — `data/deepseek/dataset.csv` (`text,type,source`), 5 000 human / 5 000 AI.
  - *abstract* domain = `AIGTxt-abstract` (human) + `deepseek-4.1-flash-abstract` (AI) — 2 500 / 2 500.
  - *story* domain = `reddit-writingprompts` (human) + `deepseek-4.1-flash-story` (AI) — 2 500 / 2 500.

**Model:** `TfidfVectorizer` → `LogisticRegression(max_iter=1000)`. Seed 42.

**Feature sets**

| key | vectorizer |
|---|---|
| **a** | `TfidfVectorizer()` (unigram, default) |
| **b** | word `ngram_range=(1,2)`, `min_df=3`, `sublinear_tf=True` |
| **c** | char `analyzer='char'`, `ngram_range=(3,5)`, `min_df=3`, `sublinear_tf=True` |
| **d** | union of **b** + **c** (`FeatureUnion`) |
| **e** | word `ngram_range=(1,3)`, `min_df=2` |

**Protocol.** Every train and test set is class-balanced (50/50). For every train/test pair, any test row whose exact text also occurs in train is dropped before scoring (leakage guard). **The two datasets are text-disjoint** — 0 overlapping human texts (and 0 overlapping AI texts) were found in any pair, so the guard removed 0 rows everywhere. In-distribution uses a stratified 70/30 split.

---

## Main matrix — accuracy (seed 42)

| Category | Train → Test | n_train | n_test | a | b | c | d | e |
|---|---|---|---|---|---|---|---|---|
| **1. In-distribution (70/30)** | Combined | 7000 | 3000 | 0.973 | 0.982 | 0.987 | **0.988** | 0.975 |
| | DeepSeek-all | 7000 | 3000 | 0.946 | 0.966 | 0.963 | **0.972** | 0.944 |
| | DeepSeek-abstract | 3500 | 1500 | 0.961 | 0.975 | 0.966 | **0.976** | 0.960 |
| | DeepSeek-story | 3500 | 1500 | 0.960 | 0.973 | 0.969 | **0.982** | 0.965 |
| **2. Cross-generator** | Combined → DeepSeek | 10000 | 10000 | 0.571 | **0.608** | 0.563 | 0.575 | 0.592 |
| | DeepSeek → Combined | 10000 | 10000 | 0.605 | 0.619 | **0.638** | 0.633 | 0.585 |
| **3. Cross-domain (DeepSeek)** | abstract → story | 5000 | 5000 | 0.509 | 0.507 | 0.500 | 0.500 | **0.522** |
| | story → abstract | 5000 | 5000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| **4. Mixed-training** | abstract → story | 5000 | 5000 | 0.509 | 0.507 | 0.500 | 0.500 | 0.522 |
| | Combined + abstract → story | 15000 | 5000 | 0.626 | **0.670** | 0.609 | 0.630 | 0.656 |

Bold = best feature set for that row.

## Surface-only baseline (no word content)

Features: char length, word count, comma / period / digit / upper / lower counts, `!` `?` newline counts, plus casing and punctuation *ratios*. StandardScaler → LogisticRegression. In-distribution 70/30.

| Dataset | Surface-only acc |
|---|---|
| Combined | 0.844 |
| DeepSeek-all | 0.761 |
| DeepSeek-abstract | 0.821 |
| DeepSeek-story | 0.802 |

## In-distribution stability (mean ± sd over 7 seeds)

Cross-set rows below are **deterministic** (every set is already perfectly balanced, so no subsampling randomness exists); the 70/30 splits are the only stochastic part, shown here.

| Dataset | a | b | c | d | e |
|---|---|---|---|---|---|
| Combined | 0.975±0.002 | 0.983±0.001 | 0.986±0.004 | **0.990±0.001** | 0.976±0.002 |
| DeepSeek-all | 0.943±0.003 | 0.965±0.002 | 0.966±0.003 | **0.974±0.002** | 0.942±0.004 |
| DeepSeek-abstract | 0.957±0.003 | 0.975±0.004 | 0.973±0.004 | **0.979±0.003** | 0.955±0.004 |
| DeepSeek-story | 0.953±0.005 | 0.966±0.005 | 0.968±0.005 | **0.974±0.005** | 0.958±0.004 |

## Mean accuracy by feature set (all 10 text combos)

| Feature set | Mean acc |
|---|---|
| a: unigram | 0.716 |
| **b: word 1-2** | **0.731** |
| c: char 3-5 | 0.719 |
| d: word+char | 0.726 |
| e: word 1-3 | 0.722 |

---

## Read

- **Best feature set depends on the question.** In-distribution, **d (word+char union)** wins every dataset (0.972–0.990) with tiny variance (±0.001–0.005) — combining lexical and character n-grams is the strongest *in-family* detector. Across generators, **b (word 1-2)** generalizes best (0.608, 0.619) and carries the highest overall mean (0.731); char n-grams (c) are the strongest single direction DeepSeek→Combined (0.638) but don't help the reverse. Plain unigram (a) and the wide word 1-3 (e) are consistently mid-pack.
- **Cross-generator does cross ~0.5 — but only just.** Combined → DeepSeek = **0.563–0.608**, DeepSeek → Combined = **0.585–0.638**. With n_test = 10 000 the binomial SE is ≈0.005, so these sit **11–28 SE above chance**: real transfer, not a coin flip. But they are **30–40 points below in-distribution (~0.97–0.99)**. The detector learns a family-specific signal that leaks only partially across generators.
- **Cross-domain is chance.** abstract ↔ story is 0.500–0.522 in every feature set — the same generator's abstract and story modes share nothing a lexical model can transfer.
- **Mixed training helps a lot.** Adding Combined to the abstract training set lifts story-test accuracy from **0.507 → 0.670** (b). This is not leakage (datasets are disjoint) — Combined supplies a broader human/AI signal (its human texts are informal, close to the story domain) that a single narrow domain lacks.
- **Much of the in-distribution edge is surface, not vocabulary.** A word-free baseline (length / punctuation / digit / casing counts) already reaches **0.844** on Combined and **0.761–0.821** on DeepSeek. Length calibration and formatting carry a large share of the in-family signal; word n-grams add the remaining ~0.13–0.21.

Scripts: `research/run_matrix.py` (main matrix), `research/seedcheck.py` (seed variance). Raw numbers reproducible with seed 42.
