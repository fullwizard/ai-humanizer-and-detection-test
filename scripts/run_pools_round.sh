#!/usr/bin/env bash
# Orchestrates the pools-integration round: 4 DistilBERT runs (same recipe as
# PR #10, only training data varies) + frozen-benchmark eval for each.
# Sequential; resilient (a failed step doesn't abort the remaining ones).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || PY=/home/rewis/projects/ai-humanizer-and-detection-test/.venv/bin/python
mkdir -p logs

run_one () {
  local name="$1" csv="$2"
  echo "=== [$(date -Is)] train $name from $csv ===" >> logs/pools_round.log
  "$PY" scripts/train_pools_bert.py --train-csv "$csv" \
      --model-dir "models/pools_${name}" --run-name "$name" \
      > "logs/train_${name}.log" 2>&1
  local rc=$?
  echo "=== [$(date -Is)] train $name rc=$rc ===" >> logs/pools_round.log
  if [ $rc -eq 0 ]; then
    echo "=== [$(date -Is)] eval $name ===" >> logs/pools_round.log
    "$PY" scripts/eval_pools.py --detector "pools_${name}" \
        --out "data/pools_train/eval_${name}.json" \
        > "logs/eval_${name}.log" 2>&1
    echo "=== [$(date -Is)] eval $name rc=$? ===" >> logs/pools_round.log
  fi
}

run_one a           data/pools_train/train_a.csv
run_one b           data/pools_train/train_b.csv
run_one b_matched   data/pools_train/train_b_matched.csv
run_one c           data/pools_train/train_c.csv
echo "=== [$(date -Is)] ALL DONE ===" >> logs/pools_round.log
