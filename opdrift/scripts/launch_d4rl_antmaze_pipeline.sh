#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TUNE_SESSION="${D4RL_TUNE_SESSION:-d4rl_antmaze_seed0_tune}"
WATCH_SESSION="${D4RL_WATCH_SESSION:-d4rl_antmaze_pipeline_watch}"

"$HOME/miniconda3/envs/opdrift/bin/python" scripts/generate_d4rl_antmaze_pipeline.py generate-tuning

OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_antmaze/queue_tune_gpu*.yaml' "$TUNE_SESSION"

if tmux has-session -t "=${WATCH_SESSION}" 2>/dev/null; then
  tmux kill-session -t "=${WATCH_SESSION}"
fi
tmux new-session -d -s "$WATCH_SESSION" \
  "cd '$ROOT' && D4RL_TUNE_SESSION='$TUNE_SESSION' bash scripts/watch_d4rl_antmaze_pipeline.sh"

echo "tuning_session=$TUNE_SESSION"
echo "watch_session=$WATCH_SESSION"
