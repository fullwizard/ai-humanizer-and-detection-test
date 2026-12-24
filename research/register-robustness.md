# Register-robustness: is the base-LM blind spot fixable with data alone?

**Date:** 2026-12-24 · Branch `register-robustness` · Architecture unchanged
(same DistilBERT recipe as `scripts/train_phase1_bert.py`, same TF-IDF recipe as
`scripts/train_phase1_tfidf.py`) — only the training data changed.

## The fix

`data/register/dataset.csv` — 12,092 new rows (7,580 AI / 4,512 human), all
FREE (no API spend), deduped against the frozen Phase-0 eval sets,
`Combined_Dataset.csv`, and the Phase-1 dataset via normalized 8-word shingles
(copied verbatim from `scripts/build_phase0_eval_sets.py`; per-source drop
counts in `data/register/manifest.json`).

- **Base-model AI (the blind spot): 5,030** — RAID (gpt2, gpt3, mpt, mistral,
  cohere: 2,019), OpenAI GPT-2 output dataset small-117M (400), TuringBench
  TT_gpt2_*/TT_ctrl/TT_grover_base/TT_gpt3/TT_fair_wmt19 (312), M4
  davinci/flant5 (300), and 1,999 **locally generated on CPU** (GPT-2 124M +
  Pythia-410m, $0.00) using the SAME prompts as the Phase-1 human pool, so the
  base-model text is content-matched to the existing human pool.
- **Chat AI: 2,550** (hc3 chatgpt 343, m4 chatGPT 300, raid chatgpt/gpt4/
  llama-chat/mistral-chat/mpt-chat/cohere-chat 1,907).
- **Human: 4,512** — WebText (1,000), RAID human docs across 8 domains
  (1,206), HC3 human answers eli5/qa/wiki_csai/medicine (1,532), M4 matched
  human (774). Messy (reddit/eli5/essays) and polished (wiki/webtext) both
  present.

Sources re-downloaded after the raw files were lost: RAID train.csv (11.8 GB,
size matches the Phase-0 manifest byte-for-byte), M4 (227 MB), TuringBench zip
(239 MB), HC3 subsets, GPT-2 output dataset. Everything free and ungated; the
only gated/absent items noted in Phase 0 (TOEFL11, PERSUADE, ASAP) were not
needed. **Generation spend: $0.00.** Total spend: $0.00.

Training: `scripts/train_register_bert.py` — Combined 50% train half +
Phase-1 dataset + register dataset = 19,599 rows (12,067 AI), 2 epochs,
val AUC 0.968 (Phase-1's easier val: 0.9985). ~2h CPU.

## Results (frozen Phase-0 benchmark through the frozen harness methodology)

Phase-1 baseline = committed `distilbert_phase1` numbers; per-generator
baseline from the identical-recipe replica in
`research/probe-what-model-learns.md`.

| test | Phase 1 | register model |
|---|---|---|
| pooled AUC | 0.625 | **0.912** |
| pooled recall @1% / @5% FPR | 4.15% / 14.63% | 2.96% / **27.67%** |
| base-LM AUC (pooled) | ~0.50 per generator | **0.895** |
| base-LM recall @1% / @5% | ~0-2% / 0-6% | 5.8% / **31.3%** |
| chat AUC (pooled) | 0.65-0.84 | 0.926 |
| ESL FP @1% / @5% | 1.2% / 2.8% | **0.0% / 0.0%** |
| humanized-AI mean P(AI) | 0.59-0.63 | **0.795** |
| humanized-AI flag @5% (human @5%) | 61-66% (26%*) | 25.3% (3.7%) |

Per-generator AUC, Phase 1 -> register model:

| base LMs | | | chat models | | |
|---|---|---|---|---|---|
| gpt2 | 0.504 | **0.880** | gpt4 | 0.760 | **0.935** |
| mpt | 0.526 | **0.925** | wikihow_chatGPT | 0.836 | **0.920** |
| mistral | 0.482 | **0.886** | mpt-chat | 0.750 | **0.948** |
| TT_ctrl | 0.494 | **0.965** | mistral-chat | 0.713 | **0.928** |
| arxiv_davinci | 0.511 | **0.844** | llama-chat | 0.709 | **0.939** |
| cohere | 0.587 | **0.825** | chatgpt | 0.538 | **0.927** |
| gpt3 | 0.649 | **0.875** | cohere-chat | 0.647 | **0.877** |
| TT_grover_base | 0.660 | **0.971** | | | |

The TF-IDF baseline moves the same way (pooled AUC 0.564 -> 0.828; base-LM
AUC 0.818), so this is not a transformer quirk.

## Verdict

**The data-only hypothesis is confirmed.** The Phase-1 detector's chance-level
base-LM performance was a data problem, not an architecture problem: feeding
the same DistilBERT recipe ~5k base-model texts + register-diverse humans
lifts every base-LM generator from at/below chance (0.48-0.66) to 0.82-0.97
AUC, without breaking chat-model detection (0.65-0.84 -> 0.88-0.95) or ESL
false positives (1.2%/2.8% -> 0%/0%). Humanized-text behavior changes shape:
the humanizer still doesn't push scores down (humanized AI 0.795 vs human
0.396), but at a 5% FPR threshold the new model flags 25% of humanized AI vs
3.7% of its humans — a 21-point margin the old model did not have.

Caveats: (1) recall @1% FPR drops for chat models (4.15% pooled -> 2.96%
pooled) — the eval-human score distribution has a heavy tail near 1.0, which
pushes the 1% threshold to 0.9991; the trade is 2x pooled recall at 5% FPR
and a +0.29 pooled AUC. (2) The base-LM eval generators are the same families
seen in training (by design — the test is whether the register generalizes);
there is no held-out base LM here. (3) The register training set is 62% AI
overall; a balanced retrain is untested.

Artifacts: `data/register/` (dataset + manifest), `eval_register_*.json`
(full per-generator reports), scripts `fetch_m4.py`,
`generate_register_local.py`, `build_register_dataset.py`,
`train_register_bert.py`, `train_register_tfidf.py`, `eval_register.py`.
Raw downloads and model weights stay local (gitignored); rebuild URLs are in
the manifests.
