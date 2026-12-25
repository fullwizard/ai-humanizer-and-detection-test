# Gemini OOD test — unseen family + unseen pipeline

Round question: what happens to the champion detector when the generator is a
completely unseen model family (Google Gemini) **and** an unseen prompt
pipeline (new mirror templates, no shared wording with `genlib.compose_paired_prompt`)?

## Build ($0.00, free tier)

- `scripts/sample_gemini_human_docs.py` — 500 held-out human docs from the
  frozen phase-0 eval sets (250 `academic` = essay register, 125 `reddit` +
  125 `reviews` = casual register; 100–450 words), re-verified with 8-word
  shingles against Combined_Dataset (1.75M training shingles).
- `scripts/gen_gemini_ood.py` — content-paired Gemini mirrors (~300 words),
  3 NEW templates per register (different wording/structure requirements from
  genlib), 8 workers, exponential backoff on 429/5xx. Raw API responses in
  `raw/<model>.jsonl` (resumable, keyed by job_id; failures are retried).
- `scripts/assemble_gemini_dataset.py` — validation (refusal/markdown/length)
  + 8-word-shingle dedup against Combined_Dataset, ALL frozen phase-0 eval
  sets, and the paired human docs. Writes `dataset.csv`
  (`text,type,source,model,domain`; type 1 = Gemini).
- `scripts/eval_gemini_ood.py` — frozen-harness pattern: DistilBERT champion
  (`models/pools_b`, 27,197-row train_b arm) and TF-IDF baseline replica
  (phase1 joblib), thresholds picked with `evaluation/harness.threshold_for_fpr`
  on the 500 paired human scores (thr 1% = 0.99826, thr 5% = 0.98895).

## What happened

- `gemini-3.1-pro-preview` is 429-quota-blocked on the free tier (probe +
  retries) — its share moved to flash-lite per the round brief.
- `gemini-3.5-flash` free tier sustained ~2 successes/min under 429s; after
  ~45 min it had 20 usable texts, and the remaining share moved to flash-lite
  (`scripts/reassign_gemini_models.py`). Total API requests ≈ 330.
- flash-lite generated 435 usable mirrors; 38 dropped as 8-word shingle
  overlaps with the eval/training corpora (echoed common phrasings), 0
  refusals, 0 markdown leaks.

## Results (data/gemini_ood/dataset.csv: 917 rows, 417 AI / 500 human)

DistilBERT champion — pooled AUC **0.989**, rec@1% FPR **82.3%**
(prec 98.6%), rec@5% FPR **96.4%** (prec 94.1%), mean P(AI) 0.988.
Per register (flash-lite): essay AUC 0.994 (rec@1 84.6%), casual AUC 0.984
(rec@1 78.8%). Flash (n=20, small-n caveat): AUC 0.996, rec@1 90%.

TF-IDF baseline replica — pooled AUC 0.873, rec@1% 16.5%, rec@5% 40.8%,
mean P(AI) on AI only 0.330.

Reference on the frozen phase-0 benchmark (same champion): RAID chat
aggregate AUC 0.956, rec@1% 7.6%, rec@5% 77.3%. Gemini is therefore MORE
detectable than the known chat models — a brand-new family did not degrade
the champion; the "gap" is +0.03 AUC in the favorable direction.

## Caveats

- The paired humans are the frozen eval-set docs the champion is honest on,
  and the mirrors are clean ~300-word prose — a mildly favorable comparison
  for the champion vs. messier production text.
- The 5 lowest-scoring Gemini texts (the evasion cases, `evaluation/results/
  gemini_ood/*/results.json`) are all casual register: first-person venting
  with lowercase/no-apostrophe style, dramatic anecdotes, one Spanish-language
  reply, and an asterisk-emphasis musing — the register, not the vendor,
  is what slips past.
