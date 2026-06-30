#!/bin/bash
# Foreground worker used by launch_antmaze_full.sh.
set -euo pipefail

MODE=${1:-opdrift-l2}
SEED=${2:-0}
EXTRA=("${@:3}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)

cd "$ROOT"
CONDA_ROOT="${OPDRIFT_CONDA_ROOT:-/root/miniconda3}"
CONDA_ENV="${OPDRIFT_CONDA_ENV:-fql}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

PY_SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
NVIDIA_LIBS=$(find "$PY_SITE/nvidia" -maxdepth 3 -type d -name lib | paste -sd:)
export LD_LIBRARY_PATH="$NVIDIA_LIBS:/usr/local/cuda-12.1/targets/x86_64-linux/lib:${OPDRIFT_EXTRA_LD_LIBRARY_PATH:-}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

exec bash scripts/run_antmaze_task1.sh "$MODE" "$SEED" \
  --eval_interval=100000 \
  --log_interval=5000 \
  --save_interval=1000000 \
  "${EXTRA[@]}"
