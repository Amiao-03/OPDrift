#!/bin/bash
set -euo pipefail

TASK=${1:?D4RL offline task is required}
SEED=${2:?seed is required}
RESTORE_PATH=${3:?checkpoint directory is required}
OUT=${4:?output CSV is required}
NUM_SAMPLES=${5:-8}
EPISODES=${6:-50}
EPOCH=${7:-500000}
SELECTION_Q_AGG=${8:-mean}
ACTION_SOURCE=${9:-actor}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

CONDA_ROOT="${OPDRIFT_CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${OPDRIFT_CONDA_ENV:-opdrift}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

PY_SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
NVIDIA_LIBS=$(find "$PY_SITE/nvidia" -maxdepth 3 -type d -name lib | paste -sd:)
export CPATH="$CONDA_PREFIX/include:${CPATH:-}"
export LIBRARY_PATH="$CONDA_PREFIX/lib:${LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$MUJOCO_PY_MUJOCO_PATH/bin:/usr/lib/nvidia:$NVIDIA_LIBS:/usr/local/cuda-12.1/targets/x86_64-linux/lib:${OPDRIFT_EXTRA_LD_LIBRARY_PATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0
export JAX_PLATFORMS=cpu

exec python offline_o2o/eval_checkpoint.py \
  --offline_task="$TASK" \
  --agent=offline_o2o/agents/opdrift.py \
  --agent.agent_name=opdrift \
  --agent.enable_guidance=false \
  --agent.eval_action_source="$ACTION_SOURCE" \
  --agent.eval_num_samples="$NUM_SAMPLES" \
  --agent.selection_q_agg="$SELECTION_Q_AGG" \
  --seed="$SEED" \
  --restore_path="$RESTORE_PATH" \
  --restore_epoch="$EPOCH" \
  --eval_episodes="$EPISODES" \
  --out="$OUT"
