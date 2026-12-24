#!/usr/bin/env bash
# Extract the frozen phase-0 eval sets from the phase0-eval-foundation branch
# into a local (git-ignored) directory, to use as the dedup reference corpus.
# These files must NEVER be committed from here — they already live on their own branch.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=data/pools/_dedup_refs/eval_sets
mkdir -p "$D"
for f in academic books eli5 esl_human finance howto medicine news poetry qa recipes reddit reviews tb_news wiki; do
  git show "origin/phase0-eval-foundation:data/phase0/eval_sets/$f.jsonl" > "$D/$f.jsonl"
done
git show "origin/phase0-eval-foundation:data/phase0/eval_sets/manifest.json" > "$D/manifest.json"
ls "$D"
