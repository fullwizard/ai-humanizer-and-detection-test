# AI text detector and humanizer

Research project: detect AI text with naive Bayes / logistic regression, then humanize it by swapping the words the model flags. Colab notebook lives in `notebooks/`; the CSVs at the root are labeled `type` 0 = human, 1 = AI.

- Setup: `uv venv && uv pip install -r requirements.txt`
- Dataset prompt: `prompts/dataset-generation.md`
- Model keys go in `.env` (gitignored), never in the repo.
- Shared repo (friends push here): work on a branch and open a PR.
