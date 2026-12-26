#!/usr/bin/env bash
# Resilient round-2 runner: b_matched then c, each with --resume so a restart
# continues from the last epoch checkpoint instead of restarting.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || PY=/home/rewis/projects/ai-humanizer-and-detection-test/.venv/bin/python
LOG=logs/pools_round2.log
echo "=== [$(date -Is)] round2 start ===" >> "$LOG"

run_one () {
  local name="$1" csv="$2"
  echo "=== [$(date -Is)] train $name (resume) from $csv ===" >> "$LOG"
  "$PY" scripts/train_pools_bert.py --train-csv "$csv" --resume \
      --model-dir "models/pools_${name}" --run-name "$name" \
      > "logs/train_${name}.log" 2>&1
  local rc=$?
  echo "=== [$(date -Is)] train $name rc=$rc ===" >> "$LOG"
  if [ $rc -eq 0 ]; then
    echo "=== [$(date -Is)] eval $name ===" >> "$LOG"
    "$PY" scripts/eval_pools.py --detector "pools_${name}" \
        --out "data/pools_train/eval_${name}.json" \
        > "logs/eval_${name}.log" 2>&1
    echo "=== [$(date -Is)] eval $name rc=$? ===" >> "$LOG"
  fi
}

run_one b_matched data/pools_train/train_b_matched.csv
run_one c         data/pools_train/train_c.csv
echo "=== [$(date -Is)] ROUND2 DONE ===" >> "$LOG"
