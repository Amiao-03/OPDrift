#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

REFINE_SESSION="${D4RL_REFINE_SESSION:-d4rl_antmaze_seed0_refine}"
REFINE200_SESSION="${D4RL_REFINE200_SESSION:-d4rl_antmaze_seed0_refine200}"
FINAL_SESSION="${D4RL_FINAL_SESSION:-d4rl_antmaze_final_8seed}"
LOG="${D4RL_PIPELINE_LOG:-run_logs/queues/launchers/d4rl_antmaze_pipeline.log}"
mkdir -p "$(dirname "$LOG")"

for session in "$REFINE_SESSION" "$REFINE200_SESSION"; do
  while tmux has-session -t "=${session}" 2>/dev/null; do
    echo "[$(date -u +%FT%TZ)] waiting for ${session}" >> "$LOG"
    sleep 300
  done
done

echo "[$(date -u +%FT%TZ)] selecting final configs after refine200" >> "$LOG"
"$HOME/miniconda3/envs/opdrift/bin/python" scripts/generate_d4rl_antmaze_pipeline.py prepare-final >> "$LOG" 2>&1

echo "[$(date -u +%FT%TZ)] launching 8-seed finals" >> "$LOG"
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_antmaze/queue_final_gpu*.yaml' "$FINAL_SESSION" >> "$LOG" 2>&1

while tmux has-session -t "=${FINAL_SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${FINAL_SESSION}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] final summary" >> "$LOG"
"$HOME/miniconda3/envs/opdrift/bin/python" scripts/generate_d4rl_antmaze_pipeline.py summarize-final >> "$LOG" 2>&1
