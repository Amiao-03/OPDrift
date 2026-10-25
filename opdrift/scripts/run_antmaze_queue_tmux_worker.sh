#!/bin/bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 GPU QUEUE [LOG]" >&2
  exit 2
fi

GPU="$1"
QUEUE="$2"
LOG="${3:-}"
QUEUE_ARGS=("${@:4}")

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p run_logs/queues/launchers

if [ -n "$LOG" ]; then
  mkdir -p "$(dirname "$LOG")"
  exec > "$LOG" 2>&1
fi

echo "started=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "gpu=${GPU}"
echo "queue=${QUEUE}"

export CUDA_VISIBLE_DEVICES="$GPU"
export WANDB_MODE=offline
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export D4RL_SUPPRESS_IMPORT_ERROR=1

CONDA_ROOT="${OPDRIFT_CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${OPDRIFT_CONDA_ENV:-fql}"
PYTHON_BIN="${OPDRIFT_PYTHON_BIN:-$CONDA_ROOT/envs/$CONDA_ENV/bin/python}"

exec "$PYTHON_BIN" scripts/launch_antmaze_yaml_queue.py "$QUEUE" "${QUEUE_ARGS[@]}"
