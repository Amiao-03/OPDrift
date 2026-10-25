#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <queue-prefix-without-_gpuN.yaml> [session]" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p run_logs/queues/launchers

PREFIX="$1"
SESSION="${2:-$(basename "$PREFIX")}"
STAMP=$(date +%Y%m%d_%H%M%S)
GPU_LIST="${ANTMAZE_FINAL_GPUS:-0,1,2,3,4,5,6,7}"

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
if [ "${#GPUS[@]}" -eq 0 ]; then
  echo "empty ANTMAZE_FINAL_GPUS" >&2
  exit 2
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

for GPU in "${GPUS[@]}"; do
  GPU="${GPU//[[:space:]]/}"
  QUEUE="${PREFIX}_gpu${GPU}.yaml"
  if [ ! -f "$QUEUE" ]; then
    echo "missing queue file: $QUEUE" >&2
    exit 1
  fi
done

FIRST=1
for GPU in "${GPUS[@]}"; do
  GPU="${GPU//[[:space:]]/}"
  QUEUE="${PREFIX}_gpu${GPU}.yaml"
  LOG="run_logs/queues/launchers/$(basename "$PREFIX")_tmux_gpu${GPU}_${STAMP}.log"
  printf -v CMD \
    'env OPDRIFT_CONDA_ROOT=%q OPDRIFT_CONDA_ENV=%q OPDRIFT_PYTHON_BIN=%q bash scripts/run_antmaze_queue_tmux_worker.sh %q %q %q' \
    "${OPDRIFT_CONDA_ROOT:-}" \
    "${OPDRIFT_CONDA_ENV:-}" \
    "${OPDRIFT_PYTHON_BIN:-}" \
    "$GPU" \
    "$QUEUE" \
    "$LOG"
  if [ "$FIRST" -eq 1 ]; then
    tmux new-session -d -s "$SESSION" -n "gpu${GPU}" "$CMD"
    FIRST=0
  else
    tmux new-window -t "$SESSION" -n "gpu${GPU}" "$CMD"
  fi
  echo "gpu=${GPU} queue=${QUEUE} log=${LOG}"
done

tmux list-windows -t "$SESSION"
