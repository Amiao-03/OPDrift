#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

PREVIOUS_SESSION="${D4RL_ADROIT_PREVIOUS_SESSION:-d4rl_adroit_pen_seed0_watch}"
NEXT_SESSION="${D4RL_ADROIT_REMAINING_SESSION:-d4rl_adroit_remaining_seed0}"
WATCH_SESSION="${D4RL_ADROIT_REMAINING_WATCH_SESSION:-d4rl_adroit_remaining_watch}"

while tmux has-session -t "=${PREVIOUS_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${PREVIOUS_SESSION}"
  sleep 300
done

if tmux has-session -t "=${NEXT_SESSION}" 2>/dev/null; then
  echo "remaining seed-zero session already exists: ${NEXT_SESSION}" >&2
  exit 1
fi
OPDRIFT_CONDA_ENV=opdrift OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0 \
  bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_adroit_remaining/queue_seed0_gpu*.yaml' "${NEXT_SESSION}"

if tmux has-session -t "=${WATCH_SESSION}" 2>/dev/null; then
  echo "remaining watcher already exists: ${WATCH_SESSION}" >&2
  exit 1
fi
tmux new-session -d -s "${WATCH_SESSION}" \
  "env D4RL_ADROIT_REMAINING_SESSION=${NEXT_SESSION} bash scripts/watch_d4rl_adroit_remaining.sh"
echo "started ${NEXT_SESSION} and ${WATCH_SESSION}"
