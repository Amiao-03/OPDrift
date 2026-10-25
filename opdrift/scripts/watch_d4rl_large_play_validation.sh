#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSION="${D4RL_WAIT_SESSION:-d4rl_antmaze_earlystop_validation}"
SESSION="${D4RL_LARGE_PLAY_SESSION:-d4rl_large_play_validation}"
LOG="run_logs/queues/launchers/d4rl_large_play_validation_watch.log"

while tmux has-session -t "=${WAIT_SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${WAIT_SESSION}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] launching ${SESSION}" >> "$LOG"
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_antmaze/queue_large_play_val_gpu*.yaml' "$SESSION" >> "$LOG" 2>&1
