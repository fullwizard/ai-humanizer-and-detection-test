# Humanized dataset (`data/humanized/`)

10,000 English texts, balanced 5,000 human (`type` 0) / 5,000 humanized-AI
(`type` 1), two domains per class (scientific abstracts, short fiction) in a
2,500 / 2,500 split.

This is the DeepSeek dataset with its **AI half humanized**: the 5,000 human
rows are kept exactly as they are in `data/deepseek/dataset.csv`, and each of
the 5,000 AI rows is replaced by a humanized rewrite of that same text. The
result is human-vs-humanized-AI rather than human-vs-raw-AI.

## Files

| file | what |
|---|---|
| `dataset.csv` | the final set — columns `text,type,source` |
| `metadata.json` | model, date, counts, token totals, cost estimate |
| `raw_humanized.jsonl` | every rewrite attempt, one JSON object per line (audit trail) |
| `humanize.log` | generation run log |
| `humanizer_SKILL.md` | the Humanizer skill used as the instruction prompt |
| `humanizer_README.md` | the skill's README (context) |

## `source` values

Human half (unchanged from the DeepSeek dataset):

- `AIGTxt-abstract` — human scientific-paper abstracts (AIGTxt, Alhijawi et al. 2024)
- `reddit-writingprompts` — human short fiction (ratthachat/writing-prompts)

Humanized half (original AI source with a `humanized-` prefix):

- `humanized-deepseek-4.1-flash-abstract` — humanized rewrites of the generated abstracts
- `humanized-deepseek-4.1-flash-story` — humanized rewrites of the generated fiction

## How it was built

Each AI row of `data/deepseek/dataset.csv` (`type` 1) was rewritten by
`[FW] DeepSeek 4.1 Flash - Fireworks` through the router
(`https://router.rewis/v1`, OpenAI-style chat completions), using the
**Humanizer** skill as the instruction prompt:

- Skill: <https://github.com/blader/humanizer> — `SKILL.md` (MIT). The full
  `SKILL.md` text is the system prompt; the AI text is the user message. See
  `scripts/humanize.py`.
- The skill's job is to strip AI tells (not-X-but-Y framing, one-line closers,
  forced triads, inflated significance, stock AI words, chatbot residue, …)
  while preserving meaning, facts, numbers, names, citations, and the writer's
  conclusion.
- Settings mirror `scripts/generate.py`: `temperature=1.0`, `max_tokens=4000`,
  `reasoning_effort="none"`, concurrency 16, retries with backoff, resumable
  JSONL output.

Assembly (`scripts/build_humanized.py`): keep the human rows verbatim, take the
last valid rewrite per id, drop empty / refusal / truncated / non-English /
too-short rewrites, dedupe (normalised) globally, and trim to an equal split.

### Rewrites returned unchanged

The skill leaves prose it judges already good alone. Of 5,000 rewrites, 11
(0.2%) are byte-for-byte the original after re-rolling the verbatim ones a few
times (`--redo-unchanged`); the rest were changed. Recorded as
`rows_returned_unchanged` in `metadata.json`.

## Reproduce

```sh
uv venv && uv pip install -r requirements.txt
python scripts/humanize.py                 # rewrites the 5,000 AI rows -> raw_humanized.jsonl
python scripts/build_humanized.py          # assembles dataset.csv + metadata.json
python -m pytest tests/ -q
```

`humanize.py` is resumable (ids already done are skipped) and `--redo-unchanged`
re-rolls any rewrite that came back identical. The humanizer skill is vendored
at `data/humanized/humanizer_SKILL.md`; refresh it from the URL above.
