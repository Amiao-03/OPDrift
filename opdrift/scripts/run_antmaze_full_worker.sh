#!/bin/bash
# Foreground worker used by launch_antmaze_full.sh.
set -euo pipefail

MODE=${1:-opdrift-l2}
SEED=${2:-0}
EXTRA=("${@:3}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)

RUN_GROUP=""
OFFLINE_TASK=""
for ARG in "${EXTRA[@]}"; do
  case "$ARG" in
    --run_group=*) RUN_GROUP=${ARG#--run_group=} ;;
    --offline_task=*) OFFLINE_TASK=${ARG#--offline_task=} ;;
  esac
done

if [[ "$RUN_GROUP" == OPDRIFT_D4RL_O2O_2M_20260722_* ]]; then
  GPU_ID=${CUDA_VISIBLE_DEVICES:-unknown}
  if [[ -e "$ROOT/offline_o2o/o2o_20260722/control/disable_gpu${GPU_ID}" ]]; then
    echo "[campaign] GPU${GPU_ID} disabled; run skipped: $RUN_GROUP seed=$SEED"
    exit 0
  fi
  if [[ -e "$ROOT/offline_o2o/o2o_20260722/control/stop_launcher_${PPID}" ]]; then
    echo "[campaign] launcher ${PPID} retired; run skipped: $RUN_GROUP seed=$SEED"
    exit 0
  fi
fi

DEDUP_DONE_FILE=""
if [[ -n "$RUN_GROUP" && -e "$ROOT/run_logs/queues/dedup_enabled/$RUN_GROUP" ]]; then
  DEDUP_KEY=$(printf '%s_seed%s' "${OFFLINE_TASK:-task}" "$SEED" | tr -c 'A-Za-z0-9._-' '_')
  DEDUP_DIR="$ROOT/run_logs/queues/dedup/$RUN_GROUP"
  DEDUP_DONE_FILE="$DEDUP_DIR/$DEDUP_KEY.done"
  DEDUP_SKIP_FILE="$DEDUP_DIR/$DEDUP_KEY.skip"
  DEDUP_LOCK_FILE="$DEDUP_DIR/$DEDUP_KEY.lock"
  mkdir -p "$DEDUP_DIR"
  if [[ -e "$DEDUP_SKIP_FILE" ]]; then
    echo "[dedup] excluded run skipped: $RUN_GROUP $DEDUP_KEY"
    exit 0
  fi
  if [[ -e "$DEDUP_DONE_FILE" ]]; then
    echo "[dedup] completed run skipped: $RUN_GROUP $DEDUP_KEY"
    exit 0
  fi
  exec {DEDUP_LOCK_FD}>"$DEDUP_LOCK_FILE"
  if ! flock -n "$DEDUP_LOCK_FD"; then
    echo "[dedup] active run skipped: $RUN_GROUP $DEDUP_KEY"
    exit 0
  fi
  if [[ -e "$DEDUP_SKIP_FILE" ]]; then
    echo "[dedup] excluded run skipped: $RUN_GROUP $DEDUP_KEY"
    exit 0
  fi
  if [[ -e "$DEDUP_DONE_FILE" ]]; then
    echo "[dedup] completed run skipped: $RUN_GROUP $DEDUP_KEY"
    exit 0
  fi
fi

cd "$ROOT"
CONDA_ROOT="${OPDRIFT_CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV="${OPDRIFT_CONDA_ENV:-fql}"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

PY_SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
NVIDIA_LIBS=$(find "$PY_SITE/nvidia" -maxdepth 3 -type d -name lib | paste -sd:)
export PATH="$CONDA_PREFIX/bin:$PATH"
export CPATH="$CONDA_PREFIX/include:${CPATH:-}"
export LIBRARY_PATH="$CONDA_PREFIX/lib:${LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$MUJOCO_PY_MUJOCO_PATH/bin:/usr/lib/nvidia:$NVIDIA_LIBS:/usr/local/cuda-12.1/targets/x86_64-linux/lib:${OPDRIFT_EXTRA_LD_LIBRARY_PATH:-}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export D4RL_SUPPRESS_IMPORT_ERROR="${D4RL_SUPPRESS_IMPORT_ERROR:-1}"

ABLATION_HOLD_FILE="$ROOT/offline_o2o/ablation_20260715/.hold_d4rl_until_ogbench_recovery"
for ARG in "${EXTRA[@]}"; do
  if [[ "$ARG" == --run_group=BSAG_DBP_FINAL_ABL_20260716_R1_D4RL_* && -e "$ABLATION_HOLD_FILE" ]]; then
    while [[ -e "$ABLATION_HOLD_FILE" ]]; do
      sleep 60
    done
    break
  fi
done

GIANT_PRIORITY_HOLD_FILE="$ROOT/offline_o2o/ablation_20260715/.hold_ogbench_large_until_giant_recovery"
for ARG in "${EXTRA[@]}"; do
  if [[ "$ARG" == --run_group=BSAG_DBP_FINAL_ABL_20260716_R1_OGBENCH_LARGE_* && -e "$GIANT_PRIORITY_HOLD_FILE" ]]; then
    while [[ -e "$GIANT_PRIORITY_HOLD_FILE" ]]; do
      sleep 60
    done
    break
  fi
done

for ARG in "${EXTRA[@]}"; do
  if [[ "$ARG" == --offline_task=d4rl-* || "$ARG" == *"d4rl-antmaze"* || "$ARG" == *"antmaze-umaze-v2"* || "$ARG" == *"antmaze-medium-"* || "$ARG" == *"antmaze-large-play-v2"* || "$ARG" == *"antmaze-large-diverse-v2"* ]]; then
    export OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0
    D4RL_BRIDGE="$ROOT/offline_o2o/.d4rl_bridge"
    if [[ -d "$D4RL_BRIDGE" ]]; then
      export PYTHONPATH="$D4RL_BRIDGE${PYTHONPATH:+:$PYTHONPATH}"
    fi
    break
  fi
done

set +e
bash scripts/run_antmaze_task1.sh "$MODE" "$SEED" \
  --eval_interval=100000 \
  --log_interval=5000 \
  --save_interval=1000000 \
  "${EXTRA[@]}"
STATUS=$?
set -e

if [[ "$STATUS" -eq 0 && -n "$DEDUP_DONE_FILE" ]]; then
  DONE_TMP="$DEDUP_DONE_FILE.$$.tmp"
  printf 'completed=%s\nrun_group=%s\ntask=%s\nseed=%s\n' \
    "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$RUN_GROUP" "$OFFLINE_TASK" "$SEED" >"$DONE_TMP"
  mv "$DONE_TMP" "$DEDUP_DONE_FILE"
fi

exit "$STATUS"
