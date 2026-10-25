#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

FINAL_SESSION="${D4RL_FINAL_SESSION:-d4rl_antmaze_final_8seed}"
LOG="${D4RL_REEVAL_LOG:-run_logs/queues/launchers/d4rl_antmaze_reeval.log}"
mkdir -p "$(dirname "$LOG")"

while tmux has-session -t "=${FINAL_SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${FINAL_SESSION}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] launching checkpoint re-evaluation N=8" >> "$LOG"
"$HOME/miniconda3/envs/opdrift/bin/python" scripts/reeval_d4rl_antmaze_final.py \
  --num-samples=8 --episodes=50 --workers=4 >> "$LOG" 2>&1
echo "[$(date -u +%FT%TZ)] checkpoint re-evaluation complete" >> "$LOG"
