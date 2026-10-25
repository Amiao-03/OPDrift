#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
EXP_ROOT="offline_o2o/exp/fql"

done_group() {
  [ -f "$EXP_ROOT/$1"/sd000_*/params_500000.pkl ]
}

ORIGINAL=(base low_distill high_distill_lateq strong_opd)
DOOR_TASKS=(door_human door_cloned door_expert)
while true; do
  original_done=1
  for task in "${DOOR_TASKS[@]}"; do
    for variant in "${ORIGINAL[@]}"; do
      group="D4RL_ADROIT_${task^^}_${variant^^}_S0_500K"
      if ! compgen -G "$EXP_ROOT/$group/sd000_*/params_500000.pkl" >/dev/null; then
        original_done=0
      fi
    done
  done
  if [ "$original_done" -eq 1 ] && tmux has-session -t '=d4rl_adroit_remaining_seed0' 2>/dev/null; then
    echo "$(date -u '+%F %T UTC') all original Door candidates completed; stopping non-Door queue tail"
    tmux kill-session -t '=d4rl_adroit_remaining_seed0'
  fi

  gpu3_done=1
  for task in "${DOOR_TASKS[@]}"; do
    group="D4RL_ADROIT_${task^^}_MODERATE_OPD_S0_500K"
    if ! compgen -G "$EXP_ROOT/$group/sd000_*/params_500000.pkl" >/dev/null; then
      gpu3_done=0
    fi
  done
  if [ "$gpu3_done" -eq 1 ] && tmux has-session -t '=d4rl_adroit_remaining_seed0_gpu3' 2>/dev/null; then
    echo "$(date -u '+%F %T UTC') all GPU-3 Door candidates completed; stopping non-Door queue tail"
    tmux kill-session -t '=d4rl_adroit_remaining_seed0_gpu3'
  fi

  if ! tmux has-session -t '=d4rl_adroit_remaining_seed0' 2>/dev/null && ! tmux has-session -t '=d4rl_adroit_remaining_seed0_gpu3' 2>/dev/null; then
    exit 0
  fi
  sleep 120
done
