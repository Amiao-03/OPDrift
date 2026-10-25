#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSION="${D4RL_WAIT_SESSION:-d4rl_large_play_validation}"
SESSION="${D4RL_UMAZE_SWEEP_SESSION:-d4rl_umaze_sweep}"
LOG="run_logs/queues/launchers/d4rl_umaze_sweep_watch.log"

while tmux has-session -t "=${WAIT_SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${WAIT_SESSION}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] launching ${SESSION}" >> "$LOG"
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_antmaze/queue_umaze_sweep_gpu*.yaml' "$SESSION" >> "$LOG" 2>&1

while tmux has-session -t "=${SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${SESSION}" >> "$LOG"
  sleep 300
done
touch run_logs/queues/launchers/d4rl_umaze_sweep_complete_v2
