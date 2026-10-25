#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WATCH_SESSION="${1:-p4s_t1_seed0_pivot_watch}"
SWEEP_SESSION="${SWEEP_SESSION:-puzzle4x4_t1_seed0_pivot}"
CONFIG_DIR="configs/puzzle_4x4_100m_sparse_singletask"
QUEUE_PREFIX="${CONFIG_DIR}/queue_task1_seed0_pivot"

export ANTMAZE_FINAL_GPUS="${ANTMAZE_FINAL_GPUS:-0,1,2,3}"
export OPDRIFT_CONDA_ENV="${OPDRIFT_CONDA_ENV:-opdrift}"
PYTHON_BIN="${OPDRIFT_PYTHON_BIN:-$HOME/miniconda3/envs/$OPDRIFT_CONDA_ENV/bin/python}"

if tmux has-session -t "$WATCH_SESSION" 2>/dev/null; then
  echo "tmux session already exists: $WATCH_SESSION" >&2
  exit 1
fi

if tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SWEEP_SESSION" >&2
  exit 1
fi

"$PYTHON_BIN" scripts/generate_puzzle4x4_task1_pivot_sweep.py

bash scripts/launch_antmaze_final_16seed_tmux.sh "$QUEUE_PREFIX" "$SWEEP_SESSION"

tmux new-session -d -s "$WATCH_SESSION" \
  "cd '$ROOT' && TASK_ID=1 SESSION='$SWEEP_SESSION' CONFIG_DIR='$CONFIG_DIR' PATTERNS_RAW='P4S_T1_PIVOT_*' QUEUE_GLOB='queue_task1_seed0_pivot_gpu*.yaml' BASELINE_TASK=1 FOLLOWUP_THRESHOLD=71 WIDE_DONE=1 WIDE2_DONE=1 FINAL_TAG=seed0_peak NEXT_TASK_ID=2 LOG='run_logs/queues/launchers/p4s_t1_seed0_pivot_then_final.log' SUMMARY_LOG='run_logs/queues/launchers/p4s_t1_seed0_pivot_summary.log' DECISION_LOG='run_logs/queues/launchers/p4s_t1_seed0_pivot_extend_decision.log' PYTHON_BIN='$PYTHON_BIN' bash scripts/watch_puzzle_seed0_then_launch_final.sh"

tmux list-windows -t "$WATCH_SESSION"
