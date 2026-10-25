#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

SWEEP_SESSION="${SWEEP_SESSION:-puzzle4x4_t1_seed0_sweep3}"
SUP2_SESSION="${SUP2_SESSION:-puzzle4x4_t1_seed0_sup2}"
CONFIG_DIR="${CONFIG_DIR:-configs/puzzle_4x4_100m_sparse_singletask}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
PATTERNS_RAW="${PATTERNS_RAW:-P4S_T1_SEL_* P4S_T1_SUP2_*}"
QUEUE_GLOB="${QUEUE_GLOB:-queue_task1_seed0_combo_gpu*.yaml}"
INTERVAL="${INTERVAL:-300}"
LOG="${LOG:-run_logs/queues/launchers/p4s_t1_seed0_dual_then_final.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/p4s_t1_seed0_dual_summary.log}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$LOG")"
mkdir -p "$(dirname "$SUMMARY_LOG")"

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"
}

append_summary() {
  local pattern_args=()
  read -r -a pattern_args <<< "$PATTERNS_RAW"
  {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dual seed0 progress"
    "$PYTHON_BIN" scripts/report_offline_progress.py "${pattern_args[@]}" \
      --root "$EXP_ROOT" || true
    echo
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] dual seed0 summary"
    "$PYTHON_BIN" scripts/summarize_offline_peaks.py "${pattern_args[@]}" \
      --root "$EXP_ROOT" \
      --config-dir "$CONFIG_DIR" \
      --queue-glob "$QUEUE_GLOB" \
      --baseline-csv "$CONFIG_DIR/qam_table2_baselines.csv" \
      --baseline-task 1 \
      --final-step 1000000 \
      --min-step 50000 \
      --top-k 8 \
      --sort-key peak || true
    echo
  } >>"$SUMMARY_LOG"
}

log "watching seed0 sessions: ${SWEEP_SESSION}, ${SUP2_SESSION}"
while tmux has-session -t "$SWEEP_SESSION" 2>/dev/null || tmux has-session -t "$SUP2_SESSION" 2>/dev/null; do
  append_summary
  sleep "$INTERVAL"
done

log "both seed0 sessions ended; handing off to generic seed0->final watcher"
exec env \
  TASK_ID=1 \
  SESSION=puzzle4x4_t1_seed0_dual_done \
  CONFIG_DIR="$CONFIG_DIR" \
  EXP_ROOT="$EXP_ROOT" \
  PATTERNS_RAW="$PATTERNS_RAW" \
  QUEUE_GLOB="$QUEUE_GLOB" \
  BASELINE_TASK=1 \
  FINAL_TAG=seed0_peak \
  NEXT_TASK_ID=2 \
  FOLLOWUP_THRESHOLD=71 \
  WIDE_DONE=1 \
  WIDE2_DONE=1 \
  LOG="$LOG" \
  SUMMARY_LOG="$SUMMARY_LOG" \
  PYTHON_BIN="$PYTHON_BIN" \
  bash scripts/watch_puzzle_seed0_then_launch_final.sh
