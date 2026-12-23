# Multi-family humanized dataset (`data/multifamily-humanized/`)

3,924 English texts, balanced **1,962 human** (`type` 0) / **1,962 humanized-AI**
(`type` 1), two domains per class (scientific abstracts, short fiction).

This is the multi-family dataset with its **AI half humanized**: the human rows
are kept exactly as they are in `data/multifamily/dataset.csv`, and each of the
1,962 AI rows is replaced by a humanized rewrite of that same text. The result
lets the team compare each of the 8 model families against a humanized version
of its own output, rather than raw AI text.

## Files

| file | what |
|---|---|
| `dataset.csv` | the final set — columns `text,type,source,model,domain` |
| `metadata.json` | model, date, counts, token totals, cost estimate |
| `raw_humanized.jsonl` | every rewrite attempt, one JSON object per line (audit trail) |
| `humanize.log` | generation run log |
| `humanizer_SKILL.md` | the Humanizer skill used as the instruction prompt |

## `source` / `model` values

Human half (unchanged from the multi-family dataset):

- `source=AIGTxt-abstract`, `model=human` — human scientific-paper abstracts
- `source=reddit-writingprompts`, `model=human` — human short fiction

Humanized half (`source = humanized-<model>`, `model` = the original model):

- `humanized-claude-sonnet-5`, `humanized-gpt-4o`, `humanized-glm-4.6`,
  `humanized-qwen-3.8-max`, `humanized-kimi-k3`, `humanized-minimax-m3`,
  `humanized-nemotron-3-ultra`, `humanized-deepseek-4.1-flash`

A humanized row keeps the original AI row's `model` and `domain`; only `text`
is replaced and `source` is re-tagged with the `humanized-` prefix.

### Rows per model (humanized)

| model | rows |
|---|---|
| claude-sonnet-5 | 247 |
| gpt-4o | 244 |
| glm-4.6 | 245 |
| qwen-3.8-max | 244 |
| kimi-k3 | 247 |
| minimax-m3 | 247 |
| nemotron-3-ultra | 239 |
| deepseek-4.1-flash | 249 |

## How it was built

Each AI row of `data/multifamily/dataset.csv` (`type` 1) was rewritten by
`[FW] DeepSeek 4.1 Flash - Fireworks` through the router
(`https://router.rewis/v1`, OpenAI-style chat completions), using the
**Humanizer** skill as the instruction prompt:

- Skill: <https://github.com/blader/humanizer> — `SKILL.md` (MIT). The full
  `SKILL.md` text (plus a short operator note) is the system prompt; the AI
  text is the user message. See `scripts/humanize.py`.
- The skill strips AI tells (not-X-but-Y framing, one-line closers, forced
  triads, inflated significance, stock AI words, chatbot residue, …) while
  preserving meaning, facts, numbers, names, citations, and the writer's
  conclusion.
- Settings mirror `scripts/generate.py`: `temperature=1.0`, `max_tokens=4000`,
  `reasoning_effort="none"`, concurrency 16, retries with backoff, resumable
  JSONL output.

Assembly (`scripts/build_humanized.py`): keep the human rows verbatim, take the
last valid rewrite per id, drop empty / refusal / truncated / non-English /
too-short rewrites, dedupe (normalised) globally, then trim to an equal
human / humanized split (preserving the sci/story domain balance).

### Rewrites returned unchanged

The skill leaves prose it judges already good alone. Of 1,962 rewrites, 92 came
back byte-for-byte identical on the first pass; re-rolling those
(`--redo-unchanged`) cut it to **36 (1.8%)**. Recorded as
`rows_returned_unchanged` in `metadata.json`.

## Cost

~11.06M tokens (10.63M prompt + 0.43M completion) over 2,054 attempts →
**≈$3.71** at a blended estimate. See `metadata.json`.

## Reproduce

```sh
uv venv && uv pip install -r requirements.txt
python scripts/humanize.py                 # rewrites the AI rows -> raw_humanized.jsonl
python scripts/humanize.py --redo-unchanged # re-roll rewrites that came back identical
python scripts/build_humanized.py          # assembles dataset.csv + metadata.json
python -m pytest tests/ -q
```

`humanize.py` is resumable (ids already done are skipped) and `--redo-unchanged`
re-rolls any rewrite that came back identical. The humanizer skill is vendored
at `data/multifamily-humanized/humanizer_SKILL.md`; refresh it from the URL
above.
