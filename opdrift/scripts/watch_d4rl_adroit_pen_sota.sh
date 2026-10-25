#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
START_SESSION="${D4RL_PEN_SOTA_START_SESSION:-d4rl_adroit_pen_sota_start}"
SWEEP_SESSION="${D4RL_PEN_SOTA_SESSION:-d4rl_adroit_pen_sota_seed0}"

while tmux has-session -t "=${START_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%F %T UTC') waiting for ${START_SESSION}"
  sleep 300
done
while ! tmux has-session -t "=${SWEEP_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%F %T UTC') waiting for ${SWEEP_SESSION} to start"
  sleep 60
done
while tmux has-session -t "=${SWEEP_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%F %T UTC') waiting for ${SWEEP_SESSION}"
  sleep 300
done

python3 scripts/summarize_d4rl_adroit_pen_sota_seed0_tuning.py
echo "finished=$(date -u '+%F %T UTC')"
