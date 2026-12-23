# Detector accuracy across train/test combos

Model: TF-IDF → LogisticRegression. Two feature sets: **unigram** (baseline) and **word 1–2 + char 3–5** (the notebook's strong model). All test sets are class-balanced. Shared human texts are held out of every cross-set test (no leakage).

## Results

| Category | Train → Test | Unigram | Word+char |
|---|---|---|---|
| **In-distribution** (random 70/30) | Old abstracts (GPT-6) | 1.000 | 1.000 |
| | Old stories (GPT-6) | 0.995 | 0.999 |
| | Combined_Dataset | 0.974 | 0.990 |
| | DeepSeek — all | 0.942 | 0.975 |
| | DeepSeek — abstracts | 0.951 | 0.980 |
| | DeepSeek — stories | 0.954 | 0.975 |
| **Same family, new version** | GPT-6 → GPT-6 (abstracts) | 0.999 | 1.000 |
| | GPT-6 → GPT-6 (stories) | 0.988 | 0.997 |
| **Different family** | GPT-6 → DeepSeek (abstracts) | 0.500 | 0.500 |
| | DeepSeek → GPT-6 (abstracts) | 0.656 | 0.641 |
| | GPT-6 → DeepSeek (stories) | 0.492 | 0.497 |
| | DeepSeek → GPT-6 (stories) | 0.485 | 0.494 |
| | Combined(GPT-6) → DeepSeek | 0.571 | 0.575 |
| | DeepSeek → Combined(GPT-6) | 0.605 | 0.633 |
| **Cross-domain** (same generator) | DeepSeek abstract → story | 0.509 | 0.500 |
| | DeepSeek story → abstract | 0.500 | 0.500 |

## The finding

- **Same model family** (GPT-6 versions Luna/Sol/Astra, or DeepSeek held out): **~0.99**.
- **Different model family** (GPT-6 ↔ DeepSeek): **~0.50 — a coin flip.**
- **Different domain** (abstract ↔ story): **~0.50.**

The detector is **model-family-specific**. It learns "what GPT-6 output looks like" and does not transfer to a different model (DeepSeek 4.1 Flash). Earlier "cross-generator = 1.000" results were across *versions of the same family*, not across families.

## BERT+LR (frozen `bert-base-uncased` embeddings + LogisticRegression)

The notebook's cells 99/105. Same protocol, subsampled to 1000 per pool, max_length 256. Run locally (CPU).

| setup | BERT+LR | TF-IDF (same subsample) |
|---|---|---|
| same-gen abstract GPT-6 → GPT-6 | 1.000 | 1.000 |
| cross-gen abstract GPT-6 → DeepSeek | **0.500** | 0.501 |
| cross-gen abstract DeepSeek → GPT-6 | 0.569 | 0.593 |
| same-gen story GPT-6 → GPT-6 | 0.999 | 0.992 |
| cross-gen story GPT-6 → DeepSeek | **0.499** | 0.492 |
| cross-gen story DeepSeek → GPT-6 | 0.485 | 0.489 |

**BERT+LR is indistinguishable from TF-IDF** — perfect within a family (1.00), coin-flip across families (~0.49–0.57). Frozen BERT embeddings add nothing to cross-generator generalization. (Note: this is the *frozen* embedding + LR, not fine-tuned BERT.)

## DeepSeek dataset audit (agent report, `deepseek-audit.md`)

- Content-pairing and length calibration are **real** (length ratio ≈0.97).
- But **not a clean benchmark**: a classifier using **no word content** still separates the classes at **86–89%** (punctuation alone 0.718). AI has higher type-token ratio, longer words, more contractions, and — in science — far fewer parentheses (0.55 vs 2.53) and digits (7.50 vs 14.76): the model dropped the source's numeric/citation content.
- 13.5% of pairs share an ≥8-word verbatim run (up to 41 words).
