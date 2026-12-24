# Multi-pipeline dataset (`data/multipipeline/`)

1,500 AI texts from **10 generation pipelines** (1,500 humans included for
experiments). A *pipeline* is a **(model × temperature × prompt-template)**
combo — the three dimensions are varied together so pipelines differ in
generation *setup*, not just in which model wrote them.

| pipeline (slug) | model | temp | template |
|---|---|---|---|
| `sonnet5-t10-formal` | `[AN] Claude Sonnet 5 - Anthropic` | 1.0 | formal |
| `sonnet5-t03-casual` | `[AN] Claude Sonnet 5 - Anthropic` | 0.3 | casual |
| `gpt4o-t07-formal` | `[GH] gpt-4o - GitHub Copilot` | 0.7 | formal |
| `glm46-t10-formal` | `[ZAI] GLM 4.6 - Z.AI` | 1.0 | formal |
| `qwen38-t03-story` | `[FW] Qwen 3.8 Max - Fireworks` | 0.3 | story |
| `kimik3-t10-story` | `[FW] Kimi K3 - Fireworks` | 1.0 | story |
| `minimax3-t07-formal` | `[FW] MiniMax M3 - Fireworks` | 0.7 | formal |
| `deepseek41-t12-casual` | `[FW] DeepSeek 4.1 Flash - Fireworks` | 1.2 | casual |
| `nemotron3-t05-formal` | `[FW] Nemotron 3 Ultra NVFP4 - Fireworks` | 0.5 | formal |
| `glm53f-t10-story` | `[FW] GLM 5.3 Flash - Fireworks` | 1.0 | story |

Templates: **formal** = new academic abstract about the same research;
**casual** = explain the same research to a general reader, casual register;
**story** = a different piece answering the same writing prompt.

## Files

| file | what |
|---|---|
| `dataset.csv` | columns `text,type,source,model,temperature,template,pipeline`; AI rows `type=1` (`source`=pipeline slug), human rows `type=0`, `pipeline="human"` |
| `metadata.json` | per-pipeline counts, token totals, cost estimate, template specs |
| `raw/<slug>.jsonl` | every generation attempt per pipeline (resumable audit trail) |
| `gen.log` | generation run log |
| `results.json` | cross-pipeline detection experiment results (see below) |

## How it was built

- Content-paired, like the DeepSeek dataset: every AI prompt embeds a paired
  human text from `data/deepseek/human_5000.csv` (`AIGTxt-abstract` humans for
  formal/casual, `reddit-writingprompts` humans for story), so AI and human
  classes share subject matter and a detector cannot separate them on topic.
- Prompt composition is deterministic per (template, index) — see
  `scripts/mp_genlib.py` — so runs are resumable and reproducible.
- 240 jobs per pipeline, first 150 valid kept (lenient length rule: template
  minimum, global 700-word cap); exact-normalised duplicates dropped across
  all AI rows and against the human pool.
- Human rows: 1,000 abstracts + 1,000 stories sampled from
  `human_5000.csv` (seed 42), enough for balanced train/test splits in every
  experiment fold.

## Cross-pipeline experiment

`scripts/experiment_multipipeline.py` (TF-IDF word 1-2 grams + logistic
regression, seed 42, balanced classes, asserted no train/test overlap):

1. **baseline** — train on ONE pipeline + 150 humans, test on a different
   pipeline + 150 disjoint humans, over all 90 ordered pipeline pairs.
2. **LOPO** — leave-one-pipeline-out: train on the other 9 pipelines + balanced
   humans, test on the held-out pipeline + 150 humans.
3. **in-dist** — diagnostic ceiling: train/test on disjoint halves of the same
   pipeline.

The question: does training across many *pipelines* lift held-out-pipeline
accuracy above what single-pipeline training gives? See `results.json` and the
PR description for the numbers.

## Reproduce

```sh
uv venv && uv pip install -r requirements.txt
python scripts/generate_multipipeline.py --jobs 240
python scripts/assemble_multipipeline.py
python scripts/experiment_multipipeline.py
python -m pytest tests/ -q
```
