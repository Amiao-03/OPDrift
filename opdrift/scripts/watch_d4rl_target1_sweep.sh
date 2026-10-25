#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_MARKER="${D4RL_WAIT_MARKER:-run_logs/queues/launchers/d4rl_umaze_sweep_complete_v2}"
SESSION="${D4RL_TARGET1_SESSION:-d4rl_target1_sweep}"
LOG="run_logs/queues/launchers/d4rl_target1_sweep_watch.log"

while [ ! -f "$WAIT_MARKER" ]; do
  echo "[$(date -u +%FT%TZ)] waiting for ${WAIT_MARKER}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] launching ${SESSION}" >> "$LOG"
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_antmaze/queue_target1_sweep_gpu*.yaml' "$SESSION" >> "$LOG" 2>&1
