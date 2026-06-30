#!/bin/bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 GPU QUEUE [LOG]" >&2
  exit 2
fi

GPU="$1"
QUEUE="$2"
LOG="${3:-}"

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

exec /root/miniconda3/envs/fql/bin/python scripts/launch_antmaze_yaml_queue.py "$QUEUE"
