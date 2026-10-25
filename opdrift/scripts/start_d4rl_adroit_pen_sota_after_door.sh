#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
PREVIOUS="${D4RL_DOOR_WATCH_SESSION:-d4rl_adroit_remaining_watch}"
NEXT="${D4RL_PEN_SOTA_SESSION:-d4rl_adroit_pen_sota_seed0}"
while tmux has-session -t "=${PREVIOUS}" 2>/dev/null; do
  echo "$(date -u '+%F %T UTC') waiting for ${PREVIOUS}"
  sleep 300
done
if tmux has-session -t "=${NEXT}" 2>/dev/null; then
  echo "${NEXT} already exists" >&2
  exit 1
fi
OPDRIFT_CONDA_ENV=opdrift OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0 \
  bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_adroit_pen_sota/queue_seed0_gpu*.yaml' "${NEXT}"
