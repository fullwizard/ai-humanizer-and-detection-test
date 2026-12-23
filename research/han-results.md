# HAN (Hierarchical Attention Network) detector — real implementation, cross-family transfer

Implementation of the team's Colab HAN (cells 129–142), run on CPU, and tested for
transfer across AI model families. Code lives in `research/han/`.

## What was built (faithful to the Colab)

- **Sentence split** with nltk `sent_tokenize`, cap **32 sentences**, cap **126 tokens/sentence**.
- **Frozen BERT** (`google-bert/bert-base-uncased`, `BertTokenizer`/`BertModel` explicitly), keeping
  **per-token** 768-d vectors (`last_hidden_state`) — **no mean-pooling**.
- **Word level:** Bi-LSTM(768→32, bidirectional, `batch_first`) + attention over tokens
  (`Linear(64,32)→Tanh→Linear(32,1)`, masked softmax) → 64-d sentence vector.
- **Sentence level:** Bi-LSTM(64→32, bidirectional) + attention over sentences → 64-d doc vector.
- **Classifier:** `Dropout(0.3)` + `Linear(64,1)`; loss `BCEWithLogits`; `AdamW` lr=1e-3;
  up to 5 epochs, early-stop patience 2 on a 10 % stratified validation split; batch 64.

**Performance-only deviations (semantics unchanged):** packed RNNs (`pack_padded_sequence`) so
padding costs nothing, and length-bucketed batches so a batch pads only to a similar-length max.
The BERT token vectors are cached once per dataset (`research/han/encode.py`) and reused across folds.

## Data

- `data/multifamily/dataset.csv` (branch `multifamily-dataset`) — 3962 passages:
  **2000 human** + **1962 AI** across 8 families (~245 each): claude-sonnet-5, gpt-4o, glm-4.6,
  qwen-3.8-max, kimi-k3, minimax-m3, nemotron-3-ultra, deepseek-4.1-flash. `type` 0 = human, 1 = AI.
- `Combined_Dataset.csv` — 10 000 passages, 5000 human / 5000 AI (different pipeline).

All splits are class-balanced and shared with the baselines via `research/han/splits.py`
(fixed seed 42), so HAN and the TF-IDF baseline see byte-identical train/test sets.

## Results (accuracy, test sets 50/50)

### HAN

| Experiment | n_train | n_test | Accuracy |
|---|---|---|---|
| In-family (claude-sonnet-5, half train / half test) | 246 | 248 | **0.855** |
| LOFO mean over 8 families | 3346 | 478 | **0.950** |
| Cross-pipeline (all multifamily → Combined) | 3924 | 10000 | **0.611** |

**LOFO per held-out family:**

| Held-out family | HAN acc | word-TFIDF acc |
|---|---|---|
| claude-sonnet-5 | 0.971 | 0.979 |
| gpt-4o | 0.946 | 0.939 |
| glm-4.6 | 0.977 | 0.973 |
| qwen-3.8-max | 0.946 | 0.973 |
| kimi-k3 | 0.929 | 0.956 |
| minimax-m3 | 0.956 | 0.956 |
| nemotron-3-ultra | 0.946 | 0.973 |
| deepseek-4.1-flash | 0.933 | 0.973 |
| **MEAN** | **0.950** | **0.965** |

### Baselines (word-TFIDF and ppl+burstiness both reproduced here on the identical splits)

| Method | LOFO mean | Cross-pipeline |
|---|---|---|
| **HAN (this work)** | **0.950** | **0.611** |
| word-TFIDF → LogReg (reproduced, same splits) | 0.965 | 0.563 |
| word-TFIDF (previously measured) | 0.97 | 0.57 |
| perplexity + burstiness — sentence-level (reproduced here) | 0.638 | 0.689 |
| perplexity + burstiness — token-level (reproduced here) | 0.609 | 0.721 |
| perplexity + burstiness (previously measured) | 0.74 | 0.60 |

**On reproducing the ppl+burstiness baseline.** The previously-measured numbers (LOFO 0.74,
cross 0.60) do **not** reproduce cleanly here: my GPT-2 ppl+burstiness proxy gives LOFO
**0.61–0.64** (lower than 0.74) and cross-pipeline **0.69–0.72** (higher than 0.60). Two variants
were tried — sentence-level burstiness (std of per-sentence mean log-prob, the classic definition)
and token-level burstiness (std of per-token NLL). Both disagree with the earlier number in the
same direction, which suggests the earlier 0.74/0.60 came from a different protocol (different
split sizes, or a stronger perplexity model). The reproduced numbers are reported as-is.

## Findings

1. **LOFO (train on 7 families + humans, test the held-out family + humans): HAN mean = 0.950.**
   This is essentially the same as the word-TFIDF baseline (0.965) — HAN is *slightly worse*, not
   better. Every family is detected well when the *other seven* are in the training set; the HAN
   does not add transfer the linear lexical model lacks. (LOFO here is *not* the hard test: the
   held-out family's style is largely covered by the other seven.)

2. **Cross-pipeline (train all multifamily, test Combined): HAN = 0.611.** Above chance and above
   word-TFIDF (0.563), and about level with the perplexity+burstiness proxy (0.60).

3. **Does HAN beat the perplexity+burstiness proxy on cross-pipeline? — No.**
   - Against the previously-measured 0.60: HAN 0.611 is a **tie** (binomial SE ≈ 0.005, so the gap
     is ~2 SE — at most marginal).
   - Against my reproductions: HAN 0.611 is **below** both the sentence-level (0.689) and token-level
     (0.721) ppl+burstiness proxies.
   The honest read: **the frozen-BERT HAN does not beat a zero-training statistical proxy on
   cross-pipeline transfer.** A ~4M-parameter HAN buys nothing over either word-TFIDF or
   perplexity+burstiness for detecting an unseen generator family.

   (Note the contrast: on **LOFO**, HAN 0.950 and TF-IDF 0.965 both clearly beat ppl+burstiness
   0.61–0.64. So HAN/TF-IDF win *in-family-ish*; the trained advantage evaporates exactly on the
   cross-pipeline test.)

4. **In-family (half one family → other half): HAN = 0.855** vs word-TFIDF 0.952. On this small,
   narrow split the HAN is *worse* than TF-IDF — but this is **undertraining, not a defect.** With
   only ~222 training passages the HAN was still improving at the 5-epoch cap (val loss decreasing
   every epoch). Re-running the same split with a higher epoch cap (`research/han/infam_check.py`):

   | epochs | in-family test acc |
   |---|---|
   | 5 (Colab spec) | 0.77–0.86 |
   | 15 | 0.948 |
   | 30 | 0.952 |
   | 60 | 0.952 |

   With enough epochs the in-family HAN reaches ~0.95 — i.e. it matches TF-IDF *given enough data
   and epochs*. The spec's 5-epoch cap leaves it undertrained on the tiny in-family split. LOFO and
   cross-pipeline used the 5-epoch cap too, but there the training sets are ~15× larger and the
   validation loss had essentially converged by epoch 4–5, so those numbers are not epoch-limited.

## Runtime

- BERT encode (frozen, per-token, CPU, 18 threads): multifamily **744 s** (38 468 sentences);
  Combined **2749 s** (91 304 sentences, slowed by concurrent jobs). ~1 hour of BERT encoding total.
- HAN training: each LOFO fold **130–156 s** (5 epochs); cross-pipeline **157 s**.
- ppl+burstiness baselines: GPT-2 feature extraction ~25–35 min each (13 962 passages).
  Whole job (encode + all experiments + baselines) ≈ **3 h** wall on 20 CPU cores, no GPU.

## Approximations / honesty notes

- **Two burstiness variants were run.** The classic proxy uses *sentence-level* perplexity variation
  (std of per-sentence mean log-prob) — that is the "sentence-level" row. A cheaper *token-level*
  variant (std of per-token NLL) is also reported; it needs no sentence boundary mapping. They agree
  to within ~0.03 on cross-pipeline and both disagree with the earlier 0.60, so the conclusion does
  not hinge on the choice.
- **LOFO is weak evidence.** Training on 7 families and holding out the 8th still leaks style
  (the 7 cover the held-out one). The cross-pipeline number (0.611) is the meaningful transfer test.
- **No formatting-stripping (de-leak) run.** Experiment #4 (lowercase + strip punctuation) was not
  run — it requires a second full BERT re-encode (~1 h) and the budget did not allow it. The
  cross-pipeline number therefore still includes surface/formatting signal (prior work showed a
  word-free surface baseline already reaches ~0.76–0.84 in-distribution).
- **Frozen BERT, not fine-tuned.** As specified. Prior work in this repo found frozen-BERT+LR is
  indistinguishable from TF-IDF; the HAN result here is consistent with that.

## Reproduce

```
# from the repo directory, with .venv
.venv/bin/python research/han/encode.py --in /tmp/mf.csv --out research/han/cache/mf.pt --threads 18
.venv/bin/python research/han/encode.py --in Combined_Dataset.csv --out research/han/cache/combined.pt --threads 18
.venv/bin/python research/han/run_han.py --stages 1,2,3
.venv/bin/python research/han/baseline_tfidf.py
.venv/bin/python research/han/baseline_ppl.py
```
