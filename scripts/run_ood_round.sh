#!/bin/bash
# Sequential driver for the OOD family-holdout round (restart-safe, nohup).
# Order: GLM (already running) -> eval -> moonshot -> eval -> deepseek ->
# eval -> champion OOD eval -> aggregate report. Each stage commits.
PY=/home/rewis/projects/ai-humanizer-and-detection-test/.venv/bin/python
export OMP_NUM_THREADS=6
export OMP_WAIT_POLICY=PASSIVE
export TORCH_THREADS=6
cd /home/rewis/projects/ai-humanizer-and-detection-test/.claude/worktrees/agent-a6e16c4ffec291cec || exit 1

echo "waiting for GLM holdout training to finish..."
while [ ! -f models/ood_holdout_glm/training_metadata.json ]; do sleep 60; done
sleep 5

for fam in glm moonshot deepseek; do
  LOG=data/pools_train/logs_$fam.log
  if [ ! -f models/ood_holdout_$fam/training_metadata.json ]; then
    $PY scripts/train_pools_bert.py \
        --train-csv data/pools_train/train_b_minus_$fam.csv \
        --model-dir models/ood_holdout_$fam >> $LOG 2>&1
  fi
  $PY scripts/eval_ood.py --detector models/ood_holdout_$fam \
      --slug holdout_$fam >> $LOG 2>&1
  $PY scripts/eval_pools.py --detector ood_holdout_$fam \
      --out data/ood/eval_frozen_holdout_$fam.json >> $LOG 2>&1
  git add evaluation/results/ood data/ood 2>/dev/null
  git commit -q -m "OOD holdout $fam: train + eval results (auto-commit)" || true
  echo "=== $fam done ==="
done

$PY scripts/eval_ood.py --detector models/pools_b --slug pools_b \
    >> data/pools_train/logs_eval_champ.log 2>&1
git add evaluation/results/ood && git commit -q -m "Champion pools_b on OOD eval sets (auto-commit)" || true
$PY scripts/make_ood_report.py
git add evaluation/results/ood scripts && git commit -q -m "OOD summary table (auto-commit)" || true
echo ALL_OOD_DONE
