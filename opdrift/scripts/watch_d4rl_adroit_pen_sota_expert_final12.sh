#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
SESSION="${D4RL_PEN_SOTA_EXPERT_FINAL_SESSION:-d4rl_adroit_pen_expert_final12}"
while tmux has-session -t "=${SESSION}" 2>/dev/null; do
  echo "$(date -u '+%F %T UTC') waiting for ${SESSION}"
  sleep 300
done
python3 scripts/summarize_d4rl_adroit_pen_sota_expert_top8of12.py
echo "finished=$(date -u '+%F %T UTC')"
