#!/bin/bash
set -euo pipefail

SESSION=${1:-opdrift_giant_t3_final_12seed}
PREFIX=configs/antmaze_giant_singletask/queue_task3_final_seed0_11

bash scripts/launch_antmaze_final_16seed_tmux.sh "$PREFIX" "$SESSION"
