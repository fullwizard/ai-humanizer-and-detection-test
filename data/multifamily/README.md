# Multi-family AI-text dataset (`data/multifamily/`)

A dataset whose AI half comes from **8 different model families / labs**, so the
team can run a proper *leave-one-family-out* experiment — train on N−1 families,
test on the held-out family — rather than a single-generator setup like
`data/deepseek/`.

- **8 models** from 8 labs (Anthropic, OpenAI, Zhipu, Alibaba, Moonshot,
  MiniMax, NVIDIA, DeepSeek), all served through the `https://router.rewis/v1`
  router.
- **One fixed, content-paired prompt set** of 250 prompts, identical for every
  model: 125 scientific-abstract + 125 short-fiction. Each prompt is built from
  a paired human text via `genlib.compose_paired_prompt`, so the classes share
  subject matter and the families differ only by generator.
- **~250 AI texts per model** → **1,962 AI rows**, plus a balanced **2,000 human
  rows** (the shared negative class) → **3,962 rows total**.

## Files

| file | what |
|---|---|
| `dataset.csv` | the final set — columns `text,type,source,model,domain` |
| `metadata.json` | models used, per-model counts, tokens, cost estimate, date |
| `raw/<model_slug>.jsonl` | every generation attempt, one JSON object per line (audit trail, resumable) |
| `gen.log` | generation run log |

`type`: 1 = AI, 0 = human. `domain`: `sci` (scientific abstract) or `story`
(short fiction). `model`: the model slug, or `human`.

## Models used

| slug | router model id | family |
|---|---|---|
| `claude-sonnet-5` | `[AN] Claude Sonnet 5 - Anthropic` | anthropic |
| `gpt-4o` | `[GH] gpt-4o - GitHub Copilot` | openai |
| `glm-4.6` | `[ZAI] GLM 4.6 - Z.AI` | zhipu |
| `qwen-3.8-max` | `[FW] Qwen 3.8 Max - Fireworks` | alibaba |
| `kimi-k3` | `[FW] Kimi K3 - Fireworks` | moonshot |
| `minimax-m3` | `[FW] MiniMax M3 - Fireworks` | minimax |
| `nemotron-3-ultra` | `[FW] Nemotron 3 Ultra NVFP4 - Fireworks` | nvidia |
| `deepseek-4.1-flash` | `[FW] DeepSeek 4.1 Flash - Fireworks` | deepseek |

## Counts per model (kept / 250 attempts)

| model | sci | story | total |
|---|---|---|---|
| claude-sonnet-5 | 125 | 122 | 247 |
| gpt-4o | 125 | 119 | 244 |
| glm-4.6 | 123 | 122 | 245 |
| qwen-3.8-max | 125 | 119 | 244 |
| kimi-k3 | 124 | 123 | 247 |
| minimax-m3 | 125 | 122 | 247 |
| nemotron-3-ultra | 124 | 115 | 239 |
| deepseek-4.1-flash | 125 | 124 | 249 |
| **human** | 1000 | 1000 | 2000 |

Every model completed all 250 requests with **0 errors**. A handful of outputs
per model were dropped (duplicate / refusal / too-short), so counts are 239–249
rather than exactly 250.

## How it was built

- **Prompts**: the same 250 jobs for every model. Abstract prompts pair with the
  125 first scientific abstracts in `data/deepseek/human_5000.csv`; story prompts
  pair with the first 125 fiction pieces. Prompt composition is deterministic
  (`genlib`), so all families see byte-identical prompts.
- **Generation**: `scripts/generate_multifamily.py` — async, bounded concurrency
  (16), retries with backoff, resumable JSONL (re-runs skip ids already `ok`).
  Settings: `temperature=1.0`, `max_tokens=8000`, `reasoning_effort=none`.
- **Human half**: a deterministic sample (seed 42) of 1,000 abstracts +
  1,000 fiction pieces from `data/deepseek/human_5000.csv`, labelled
  `model="human"`.
- **Assembly**: `scripts/build_multifamily.py`.

### A note on validation (read this)

The raw JSONL keeps genlib's strict verdict (`ok`, `reason`). But the assembled
`dataset.csv` uses a **relaxed** rule: a generation is kept if it is non-empty,
not a refusal, ends with punctuation, and is at least genlib's *lower* word bound.
We deliberately do **not** enforce genlib's *upper* bound for stories (175 words):
that cap is calibrated to DeepSeek, and every other family overshoots it, so
enforcing it would drop most stories from most families and break the
matched-prompt design. The strict-`ok` counts are in `metadata.json`
(`strict_ok`) if you want the stricter subset.

## Tokens / cost

- Total: **2.19 M tokens**, estimated **~$1.31** at a blended $0.60/M
  (rough; real per-model pricing differs).

## Reproduce

```sh
uv venv && uv pip install --python .venv/bin/python openai pandas
python scripts/generate_multifamily.py --n-sci 125 --n-story 125 --concurrency 16
python scripts/build_multifamily.py
```

Re-running `generate_multifamily.py` resumes: ids already recorded as `ok` are
skipped, so an interrupted run can be restarted safely.

## Using it for leave-one-family-out

```python
import pandas as pd
df = pd.read_csv("data/multifamily/dataset.csv")
held_out = "nemotron-3-ultra"
train = df[(df.model != held_out)]                 # N-1 families + all humans
test  = df[(df.model == held_out) | (df.model == "human")]  # held-out family vs human
```

See `data/public-datasets.md` for external datasets (M4, RAID, HC3, M4GT-Bench,
SemEval-2024 Task 8, TuringBench) to benchmark against.
