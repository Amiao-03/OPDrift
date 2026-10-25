#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

SESSIONS_RAW="${SESSIONS_RAW:?set SESSIONS_RAW to a space-separated tmux session list}"
PATTERNS_RAW="${PATTERNS_RAW:?set PATTERNS_RAW to one or more run-group patterns}"
CONFIG_DIR="${CONFIG_DIR:-configs/puzzle_4x4_100m_sparse_singletask}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
BASELINE_CSV="${BASELINE_CSV:-$CONFIG_DIR/qam_table2_baselines.csv}"
BASELINE_TASK="${BASELINE_TASK:-1}"
FINAL_STEP="${FINAL_STEP:-1000000}"
MIN_STEP="${MIN_STEP:-50000}"
TOP_K="${TOP_K:-12}"
SORT_KEY="${SORT_KEY:-peak}"
INTERVAL="${INTERVAL:-600}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/puzzle_multi_summary.log}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$SUMMARY_LOG")"

append_summary() {
  local pattern_args=()
  read -r -a pattern_args <<< "$PATTERNS_RAW"
  {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] multi-session summary"
    "$PYTHON_BIN" scripts/report_offline_progress.py "${pattern_args[@]}" || true
    echo
    "$PYTHON_BIN" scripts/summarize_offline_peaks.py "${pattern_args[@]}" \
      --root "$EXP_ROOT" \
      --baseline-csv "$BASELINE_CSV" \
      --baseline-task "$BASELINE_TASK" \
      --final-step "$FINAL_STEP" \
      --min-step "$MIN_STEP" \
      --top-k "$TOP_K" \
      --sort-key "$SORT_KEY" || true
    echo
  } >>"$SUMMARY_LOG"
}

any_session_alive() {
  local sessions=()
  read -r -a sessions <<< "$SESSIONS_RAW"
  local session
  for session in "${sessions[@]}"; do
    if tmux has-session -t "$session" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] watching sessions: $SESSIONS_RAW" >>"$SUMMARY_LOG"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] patterns: $PATTERNS_RAW" >>"$SUMMARY_LOG"

while any_session_alive; do
  append_summary
  sleep "$INTERVAL"
done

append_summary
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] all watched sessions finished" >>"$SUMMARY_LOG"
