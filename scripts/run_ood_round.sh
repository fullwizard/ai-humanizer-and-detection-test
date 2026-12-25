#!/bin/bash
# Sequential driver for the OOD family-holdout round (restart-safe, nohup).
# GLM training was launched separately; the driver waits for it, then runs
# every remaining training + eval + incremental commit in order.
PY=/home/rewis/projects/ai-humanizer-and-detection-test/.venv/bin/python
export TORCH_THREADS=16
cd /home/rewis/projects/ai-humanizer-and-detection-test/.claude/worktrees/agent-a6e16c4ffec291cec || exit 1

echo "waiting for GLM holdout training to finish..."
while [ ! -f models/ood_holdout_glm/training_metadata.json ]; do sleep 60; done
sleep 10

for fam in glm moonshot deepseek; do
  LOG=data/pools_train/logs_$fam.log
  if [ ! -f models/ood_holdout_$fam/training_metadata.json ]; then
    $PY scripts/train_pools_bert.py \
        --train-csv data/pools_train/train_b_minus_$fam.csv \
        --model-dir models/ood_holdout_$fam --resume >> $LOG 2>&1
  fi
  $PY scripts/eval_ood.py --detector models/ood_holdout_$fam \
      --slug holdout_$fam >> $LOG 2>&1
  $PY scripts/eval_pools.py --detector ood_holdout_$fam \
      --out data/ood/eval_frozen_holdout_$fam.json >> $LOG 2>&1
  git add evaluation/results/ood data/ood 2>/dev/null
  git commit -q -m "OOD holdout $fam: train + eval results (auto-commit)" || true
  echo "=== $fam done ==="
done
echo ALL_OOD_DONE
