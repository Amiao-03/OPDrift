#!/bin/bash
set -euo pipefail

SESSION=${1:-opdrift_giant_t1_recover_sweep}
CONFIG_DIR=configs/antmaze_giant_singletask

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

for GPU in 0 1 2 3 4 5 6 7; do
  CMD="CUDA_VISIBLE_DEVICES=${GPU} WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false D4RL_SUPPRESS_IMPORT_ERROR=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl /root/miniconda3/envs/fql/bin/python scripts/launch_antmaze_yaml_queue.py ${CONFIG_DIR}/queue_task1_recover_sweep_gpu${GPU}.yaml"
  if [ "$GPU" = "0" ]; then
    tmux new-session -d -s "$SESSION" -n "gpu${GPU}" "$CMD"
  else
    tmux new-window -t "$SESSION" -n "gpu${GPU}" "$CMD"
  fi
done

tmux ls | grep "$SESSION"
