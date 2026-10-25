#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

SWEEP_SESSION="${SWEEP_SESSION:-puzzle4x4_t1_seed0_pivot}"
CONFIG_DIR="configs/puzzle_4x4_100m_sparse_singletask"
QUEUE_PREFIX="${CONFIG_DIR}/queue_task1_seed0_pivot"
QUEUE_SUFFIX="${QUEUE_SUFFIX:-b}"
STAMP=$(date +%Y%m%d_%H%M%S)

export ANTMAZE_FINAL_GPUS="${ANTMAZE_FINAL_GPUS:-0,1,2,3}"
export OPDRIFT_CONDA_ENV="${OPDRIFT_CONDA_ENV:-opdrift}"
PYTHON_BIN="${OPDRIFT_PYTHON_BIN:-$HOME/miniconda3/envs/$OPDRIFT_CONDA_ENV/bin/python}"

if ! tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
  echo "tmux session missing: $SWEEP_SESSION" >&2
  exit 1
fi

"$PYTHON_BIN" scripts/generate_puzzle4x4_task1_pivot_plus_sweep.py \
  --queue-suffix "$QUEUE_SUFFIX"

IFS=',' read -r -a GPUS <<< "$ANTMAZE_FINAL_GPUS"
for GPU in "${GPUS[@]}"; do
  GPU="${GPU//[[:space:]]/}"
  QUEUE="${QUEUE_PREFIX}_gpu${GPU}${QUEUE_SUFFIX}.yaml"
  if [ ! -f "$QUEUE" ]; then
    echo "missing queue file: $QUEUE" >&2
    exit 1
  fi

  WINDOW="gpu${GPU}${QUEUE_SUFFIX}"
  if tmux list-windows -t "$SWEEP_SESSION" -F '#{window_name}' | grep -qx "$WINDOW"; then
    echo "tmux window already exists: ${SWEEP_SESSION}:${WINDOW}" >&2
    exit 1
  fi

  LOG="run_logs/queues/launchers/$(basename "$QUEUE_PREFIX")_tmux_${WINDOW}_${STAMP}.log"
  printf -v CMD \
    'env OPDRIFT_CONDA_ROOT=%q OPDRIFT_CONDA_ENV=%q OPDRIFT_PYTHON_BIN=%q bash scripts/run_antmaze_queue_tmux_worker.sh %q %q %q' \
    "${OPDRIFT_CONDA_ROOT:-}" \
    "${OPDRIFT_CONDA_ENV:-}" \
    "${OPDRIFT_PYTHON_BIN:-}" \
    "$GPU" \
    "$QUEUE" \
    "$LOG"
  tmux new-window -t "$SWEEP_SESSION" -n "$WINDOW" "$CMD"
  echo "gpu=${GPU} queue=${QUEUE} log=${LOG}"
done

tmux list-windows -t "$SWEEP_SESSION"
