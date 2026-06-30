#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p run_logs/queues/launchers

SESSION="${1:-opdrift_t4_seed0_sweep}"
STAMP=$(date +%Y%m%d_%H%M%S)
RAW_QUEUE_TEMPLATE="${ANTMAZE_SWEEP_QUEUE_TEMPLATE:-configs/antmaze_large_multitask/queue_task4_seed0_sweep_gpu__GPU__.yaml}"
QUEUE_TEMPLATE="${RAW_QUEUE_TEMPLATE//\{GPU\}/__GPU__}"
GPU_LIST="${ANTMAZE_SWEEP_GPUS:-0 1 2 3 4 5 6 7}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

FIRST=1
for GPU in $GPU_LIST; do
  QUEUE="${QUEUE_TEMPLATE//__GPU__/$GPU}"
  LOG="run_logs/queues/launchers/task4_seed0_sweep_tmux_gpu${GPU}_${STAMP}.log"
  CMD="bash scripts/run_antmaze_queue_tmux_worker.sh ${GPU} ${QUEUE} ${LOG}"
  if [ "$FIRST" -eq 1 ]; then
    tmux new-session -d -s "$SESSION" -n "gpu${GPU}" "$CMD"
    FIRST=0
  else
    tmux new-window -t "$SESSION" -n "gpu${GPU}" "$CMD"
  fi
  echo "gpu=${GPU} queue=${QUEUE} log=${LOG}"
done

tmux list-windows -t "$SESSION"
