#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TUNE_SESSION="${D4RL_TUNE_SESSION:-d4rl_antmaze_seed0_tune}"
REFINE_SESSION="${D4RL_REFINE_SESSION:-d4rl_antmaze_seed0_refine}"
FINAL_SESSION="${D4RL_FINAL_SESSION:-d4rl_antmaze_final_8seed}"
LOG="${D4RL_PIPELINE_LOG:-run_logs/queues/launchers/d4rl_antmaze_pipeline.log}"
mkdir -p "$(dirname "$LOG")"

while tmux has-session -t "=${TUNE_SESSION}" 2>/dev/null; do
  echo "[$(date -u +%FT%TZ)] waiting for ${TUNE_SESSION}" >> "$LOG"
  sleep 300
done

echo "[$(date -u +%FT%TZ)] preparing conditional refinement" >> "$LOG"
REFINE_COUNT=$("$HOME/miniconda3/envs/opdrift/bin/python" scripts/generate_d4rl_antmaze_pipeline.py generate-refinement)
echo "[$(date -u +%FT%TZ)] refinement runs=${REFINE_COUNT}" >> "$LOG"
if [ "$REFINE_COUNT" -gt 0 ]; then
  OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
    'configs/d4rl_antmaze/queue_refine_gpu*.yaml' "$REFINE_SESSION" >> "$LOG" 2>&1
  while tmux has-session -t "=${REFINE_SESSION}" 2>/dev/null; do
    echo "[$(date -u +%FT%TZ)] waiting for ${REFINE_SESSION}" >> "$LOG"
    sleep 300
  done
fi

echo "[$(date -u +%FT%TZ)] selecting final configs" >> "$LOG"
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
