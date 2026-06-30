#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SESSION="${HMM_T4_FILL_SESSION:-hmm_t4_fill_12proc}"
STAMP=$(date -u '+%Y%m%d_%H%M%S')

run_window() {
  local window="$1"
  local gpu="$2"
  local queue="$3"
  local log="run_logs/queues/launchers/${window}_${STAMP}.log"
  tmux new-window -t "$SESSION" -n "$window" -c "$ROOT" \
    "bash scripts/run_antmaze_queue_tmux_worker.sh '$gpu' '$queue' '$log'"
}

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

tmux new-session -d -s "$SESSION" -n t4_bd40_s04 -c "$ROOT" \
  "bash scripts/run_antmaze_queue_tmux_worker.sh 0 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed04_gpu0.yaml run_logs/queues/launchers/t4_bd40_s04_${STAMP}.log"

run_window t4_bd40_s05 1 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed05_gpu1.yaml
run_window t4_bd40_s06 2 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed06_gpu2.yaml
run_window t4_bd40_s07 3 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed07_gpu3.yaml
run_window t4_bd40_s08 4 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed08_gpu4.yaml
run_window t4_bd40_s09 5 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed09_gpu5.yaml
run_window t4_bd40_s10 6 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed10_gpu6.yaml
run_window t4_bd40_s11 7 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed11_gpu7.yaml
run_window t4_bd20_s00 0 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd20_seed00_gpu0b.yaml
run_window t4_bd20_s01 1 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd20_seed01_gpu1b.yaml
run_window t4_bd20_s02 2 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd20_seed02_gpu2b.yaml
run_window t4_bd20_s03 3 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd20_seed03_gpu3b.yaml
run_window t4_bd40_s00r 4 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed00_gpu4b.yaml
run_window t4_bd40_s01r 5 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed01_gpu5b.yaml
run_window t4_bd40_s02 6 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed02_gpu6b.yaml
run_window t4_bd40_s03 7 configs/humanoidmaze_medium_singletask/queue_hmm_t4_fill_bd40_seed03_gpu7b.yaml

tmux ls
