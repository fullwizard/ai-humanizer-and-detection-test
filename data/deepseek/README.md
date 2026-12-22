# DeepSeek dataset (`data/deepseek/`)

10,000 English texts, balanced 5,000 human (`type` 0) / 5,000 AI (`type` 1),
two domains per class (scientific abstracts, short fiction) in a 2,500 / 2,500 split.

## Files

| file | what |
|---|---|
| `dataset.csv` | the final set — columns `text,type,source` |
| `metadata.json` | model, date, counts, token totals, cost estimate, prompt pools |
| `human_5000.csv` | the human half as assembled (intermediate) |
| `raw_ai.jsonl` | every generation attempt, one JSON object per line (audit trail) |
| `gen.log` | generation run log |

## `source` values

- `AIGTxt-abstract` — human scientific-paper abstracts (AIGTxt, Alhijawi et al. 2024)
- `reddit-writingprompts` — human short fiction (ratthachat/writing-prompts)
- `deepseek-4.1-flash-abstract` — AI abstracts, generated
- `deepseek-4.1-flash-story` — AI fiction, generated

## How it was built

- Human: the 4,618 unique type-0 texts already in the repo CSVs, topped up to
  2,500 science abstracts with fresh rows from the AIGTxt GitHub repo, plus the
  2,500 Reddit-writing-prompt pieces. See `scripts/build_human.py`.
- AI: generated with `[FW] DeepSeek 4.1 Flash - Fireworks` via the router
  (OpenAI-style chat completions). Generation is **content-paired**: each AI
  text is generated from a paired human text (same research / same premise),
  so content is matched and a detector cannot separate the classes on subject
  matter. Length is calibrated to track the human lengths. See
  `scripts/generate.py` (`--pair`) and `scripts/genlib.py`.
- Assemble + validate: `scripts/validate.py` (dedupe, drop refusals/empty/
  truncated, check 5,000/5,000 balance and length stats).

## Reproduce

```sh
uv venv && uv pip install -r requirements.txt
python scripts/build_human.py     # needs the AIGTxt repo cloned to /tmp/aigtxt
python scripts/generate.py --pair data/deepseek/human_5000.csv \
    --n-sci 3000 --n-story 3000 --reasoning none
python scripts/validate.py
python -m pytest tests/ -q
```
