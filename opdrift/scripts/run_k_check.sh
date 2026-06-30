#!/bin/bash
# One-off robustness check of the single global constant K (budget B=log(N/K))
# on ONE offline task only -- NOT a per-task sweep (see report, claim C3).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); SEED=${1:-0}
for K in 2 4 8; do
  cd $ROOT/offline_o2o && python main.py \
    --offline_task=ogbench-antmaze-large-navigate-task1 \
    --agent=agents/opdrift.py --agent.num_positives=$K \
    --offline_steps=1000000 --seed=$SEED --run_group=opdrift_K${K} &
done; wait
