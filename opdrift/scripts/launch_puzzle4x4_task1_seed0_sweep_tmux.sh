#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WATCH_SESSION="${1:-p4s_t1_seed0_watch}"
SWEEP_SESSION="${SWEEP_SESSION:-puzzle4x4_t1_seed0_sweep1}"
export ANTMAZE_FINAL_GPUS="${ANTMAZE_FINAL_GPUS:-0,1,2,3}"
export OPDRIFT_CONDA_ENV="${OPDRIFT_CONDA_ENV:-opdrift}"

if tmux has-session -t "$WATCH_SESSION" 2>/dev/null; then
  echo "tmux session already exists: $WATCH_SESSION" >&2
  exit 1
fi

if tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
  echo "initial sweep session already exists: $SWEEP_SESSION" >&2
  exit 1
fi

bash scripts/launch_antmaze_final_16seed_tmux.sh \
  configs/puzzle_4x4_100m_sparse_singletask/queue_task1_seed0_sweep1 \
  "$SWEEP_SESSION"

tmux new-session -d -s "$WATCH_SESSION" \
  "cd '$ROOT' && ANTMAZE_FINAL_GPUS='$ANTMAZE_FINAL_GPUS' OPDRIFT_CONDA_ENV='$OPDRIFT_CONDA_ENV' bash scripts/watch_puzzle_task1_seed0_then_launch_final.sh"

tmux list-windows -t "$WATCH_SESSION"
