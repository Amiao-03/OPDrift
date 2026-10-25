#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSION="${D4RL_WAIT_SESSION:-d4rl_target1_sweep}"
SESSION="${D4RL_UMAZE_ALPHA5_VAL_SESSION:-d4rl_umaze_alpha5_validation}"
LOG="run_logs/queues/launchers/d4rl_umaze_alpha5_validation_watch.log"
COMPLETE_MARKER="run_logs/queues/launchers/d4rl_umaze_alpha5_validation_complete_v1"

while tmux has-session -t "=${WAIT_SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${WAIT_SESSION}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] generating and launching ${SESSION}" >> "$LOG"
"$HOME/miniconda3/envs/opdrift/bin/python" scripts/generate_d4rl_umaze_alpha5_validation.py
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_antmaze/queue_umaze_alpha5_val_gpu*.yaml' "$SESSION" >> "$LOG" 2>&1

while tmux has-session -t "=${SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${SESSION}" >> "$LOG"
  sleep 300
done
touch "$COMPLETE_MARKER"
echo "[$(date -u +%FT%TZ)] completed ${SESSION}" >> "$LOG"
