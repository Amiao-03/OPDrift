#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p run_logs/queues/launchers run_logs/queues/pids
STAMP=$(date +%Y%m%d_%H%M%S)

for GPU in 0 1 2 3 4 5 6 7; do
  QUEUE="configs/antmaze_large_multitask/queue_task1_final_delay100_16seed_gpu${GPU}.yaml"
  LOG="run_logs/queues/launchers/task1_final_delay100_16seed_gpu${GPU}_${STAMP}.log"
  PID="run_logs/queues/pids/task1_final_delay100_16seed_gpu${GPU}_${STAMP}.pid"
  CUDA_VISIBLE_DEVICES="$GPU" \
    WANDB_MODE=offline \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    D4RL_SUPPRESS_IMPORT_ERROR=1 \
    setsid -f /root/miniconda3/envs/fql/bin/python scripts/launch_antmaze_yaml_queue.py "$QUEUE" > "$LOG" 2>&1 &
  echo "$!" > "$PID"
  printf 'gpu=%s pid=%s log=%s pid_file=%s\n' "$GPU" "$!" "$LOG" "$PID"
done
