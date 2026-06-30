#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p run_logs/queues/launchers

SESSION="${1:-opdrift_t2_seed0_phase2}"
STAMP=$(date +%Y%m%d_%H%M%S)

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

GPUS=(0 1 2 3 7)

for idx in "${!GPUS[@]}"; do
  GPU="${GPUS[$idx]}"
  QUEUE="configs/antmaze_large_multitask/queue_task2_phase2_seed0_gpu${GPU}.yaml"
  LOG="run_logs/queues/launchers/task2_phase2_seed0_tmux_gpu${GPU}_${STAMP}.log"
  CMD="bash scripts/run_antmaze_queue_tmux_worker.sh ${GPU} ${QUEUE} ${LOG}"
  if [ "$idx" -eq 0 ]; then
    tmux new-session -d -s "$SESSION" -n "gpu${GPU}" "$CMD"
  else
    tmux new-window -t "$SESSION" -n "gpu${GPU}" "$CMD"
  fi
  echo "gpu=${GPU} queue=${QUEUE} log=${LOG}"
done

tmux list-windows -t "$SESSION"
