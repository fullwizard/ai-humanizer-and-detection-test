# FROZEN evaluation sets — DO NOT TRAIN ON THESE

These files are the phase-0 frozen evaluation sets, built on 2026-12-24 by
`scripts/build_phase0_eval_sets.py` (seed 20221231). **They are evaluation-only:
no detector, humanizer, or analysis loop may train, tune, fit, select prompts,
or otherwise adapt anything on any document in this directory.** They exist so
that every future detector is measured on the same yardstick, forever.

Provenance and integrity:

- `manifest.json` — exact composition per genre (counts, sources, models) and
  the dedup policy.
- `checksums.sha256` — SHA256 of every jsonl here. Verify with
  `cd data/phase0/eval_sets && sha256sum -c checksums.sha256`.
- Rebuilding from raw reproduces the same sets (fixed seed, fixed sampling).

Dedup policy (why these sets can be trusted next to the training data): every
candidate was reduced to normalized 8-word shingles and dropped if it shared
any shingle with `Combined_Dataset.csv` (the project's training corpus, human
and AI halves alike) or with any other accepted candidate. Candidates shorter
than 40 words were dropped.

Human-text vintage: human documents come from pre-2022 or pre-ChatGPT sources
(Gutenberg classics pre-1930; RAID human split from archive corpora; M4 human
text crawled before the M4 cutoff; HC3 human answers collected before ChatGPT
existed). AI documents are 2021-2024 generations (GPT-2/GPT-3/davinci,
ChatGPT, GPT-4, Cohere, Llama-chat, Mistral, MPT, FLAN-T5, Bloomz, Grover,
CTRL). Per-source dates are documented in the manifests under `data/phase0/*/manifest.json`.

## Composition (n = human / ai)

| file | human | ai | sources (human) | AI models |
|---|---|---|---|---|
| academic.jsonl | 500 | 500 | M4 arxiv+peerread, RAID abstracts | chatgpt, davinci, gpt2/3/4, cohere(-chat), llama-chat, mistral, mpt(-chat) |
| books.jsonl | 500 | 500 | Gutenberg chunks, RAID books | RAID's 11 models |
| news.jsonl | 500 | 500 | RAID news | RAID's 11 models |
| reviews.jsonl | 500 | 500 | RAID reviews | RAID's 11 models |
| recipes.jsonl | 500 | 500 | RAID recipes | RAID's 11 models |
| poetry.jsonl | 500 | 500 | RAID poetry | RAID's 11 models |
| reddit.jsonl | 500 | 500 | M4 reddit, RAID reddit | RAID's 11 models + M4 chatGPT/davinci/flant5 |
| wiki.jsonl | 500 | 500 | M4 wikipedia, RAID wiki, HC3 wiki_csai | RAID models + M4 + chatgpt |
| eli5.jsonl | 500 | 500 | HC3 reddit_eli5 (pre-ChatGPT ELI5 answers) | chatgpt |
| finance.jsonl | 500 | 500 | HC3 finance | chatgpt |
| medicine.jsonl | 500 | 132 | HC3 medicine | chatgpt (all HC3 that passed filters) |
| qa.jsonl | 216 | 500 | HC3 open_qa | chatgpt |
| howto.jsonl | 500 | 500 | M4 wikihow | M4 chatGPT/davinci/bloomz |
| tb_news.jsonl | 500 | 500 | TuringBench AA (human news) | TuringBench GPT-2/GPT-3/Grover/CTRL |
| esl_human.jsonl | 500 | — | ELLIPSE (US ELL student essays, grades 8-12) | human-only |

The ESL set is **human-only on purpose**: a detector's score distribution on
it directly measures its false-positive reality on non-native student writing
(a healthy detector scores near 0 there, and its 1%/5% FPR thresholds should
misfire on at most ~1%/5% of these docs).

RAID rows are non-adversarial only (`attack == 'none'`); adversarial attacks
are future work. RAID-test was not used (its labels are leaderboard-held-out).

## Format

One JSON object per line:

```json
{"id": "wiki-0-0001", "text": "...", "label": 0, "genre": "wiki",
 "source": "raid", "model": "human", "length_words": 312}
```

`label` 1 = AI-generated, 0 = human-written.
