#!/usr/bin/env bash
# Re-run all four frozen-benchmark evals with the patched eval_pools.py
# (precision / realized-FPR / per-text score dumps), then regenerate tables.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || PY=/home/rewis/projects/ai-humanizer-and-detection-test/.venv/bin/python
LOG=logs/final_evals.log
echo "=== [$(date -Is)] final evals start ===" >> "$LOG"
for name in c a b b_matched; do
  "$PY" scripts/eval_pools.py --detector "pools_${name}" \
      --out "data/pools_train/eval_${name}.json" \
      >> "logs/eval_${name}.log" 2>&1
  echo "=== [$(date -Is)] eval $name rc=$? ===" >> "$LOG"
done
"$PY" scripts/make_pools_report.py >> "$LOG" 2>&1
echo "=== [$(date -Is)] FINAL EVALS DONE ===" >> "$LOG"
