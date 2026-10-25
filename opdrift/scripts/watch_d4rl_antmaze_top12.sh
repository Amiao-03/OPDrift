#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TRAIN_SESSION="${D4RL_TOP12_SESSION:-d4rl_antmaze_top12}"
LOG="run_logs/queues/launchers/d4rl_antmaze_top12_finalize.log"
mkdir -p "$(dirname "$LOG")"

exec >"$LOG" 2>&1
echo "started=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"

while tmux has-session -t "=${TRAIN_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${TRAIN_SESSION}"
  sleep 300
done

CONDA_ROOT="${OPDRIFT_CONDA_ROOT:-$HOME/miniconda3}"
PYTHON_BIN="${OPDRIFT_PYTHON_BIN:-$CONDA_ROOT/envs/opdrift/bin/python}"

"$PYTHON_BIN" scripts/reeval_d4rl_antmaze_group.py \
  --group D4RL_AM_MEDIUM_PLAY_FINAL_8SEED_500K \
  --task d4rl-antmaze-medium-play-v2 --slug medium_play --epoch 500000 \
  --seed-start 8 --seed-end 11 --samples 1 --episodes 32 --workers 4 \
  --out-dir run_logs/d4rl_antmaze_medium_play_evaln32

"$PYTHON_BIN" scripts/reeval_d4rl_antmaze_group.py \
  --group D4RL_AM_MEDIUM_DIVERSE_FINAL_8SEED_500K \
  --task d4rl-antmaze-medium-diverse-v2 --slug medium_diverse --epoch 500000 \
  --seed-start 8 --seed-end 11 --samples 1 --episodes 8 --workers 4 \
  --out-dir run_logs/d4rl_antmaze_evaln8

"$PYTHON_BIN" scripts/summarize_d4rl_antmaze_top8of12_bootstrap_ci.py
echo "finished=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
