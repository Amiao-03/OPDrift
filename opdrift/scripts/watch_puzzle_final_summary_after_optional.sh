#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSIONS_RAW="${WAIT_SESSIONS_RAW:?set WAIT_SESSIONS_RAW}"
OPTIONAL_SESSIONS_RAW="${OPTIONAL_SESSIONS_RAW:-}"
PATTERNS_RAW="${PATTERNS_RAW:?set PATTERNS_RAW}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
BASELINE_CSV="${BASELINE_CSV:-configs/puzzle_4x4_100m_sparse_singletask/qam_table2_baselines.csv}"
FINAL_STEP="${FINAL_STEP:-1000000}"
MIN_STEP="${MIN_STEP:-50000}"
TOP_K="${TOP_K:-8}"
SORT_KEY="${SORT_KEY:-topk_mean}"
INTERVAL="${INTERVAL:-300}"
LOG="${LOG:-run_logs/queues/launchers/p4s_all_final_summary_after_optional.log}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

any_session_active() {
  local raw="$1"
  if [ -z "$raw" ]; then
    return 1
  fi
  local sessions=()
  read -r -a sessions <<< "$raw"
  local session
  for session in "${sessions[@]}"; do
    if tmux has-session -t "=${session}" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

wait_for_sessions() {
  local raw="$1"
  local label="$2"
  while any_session_active "$raw"; do
    log "waiting ${label}: ${raw}"
    sleep "$INTERVAL"
  done
}

log "watch started wait_sessions=${WAIT_SESSIONS_RAW} optional_sessions=${OPTIONAL_SESSIONS_RAW:-none}"
wait_for_sessions "$WAIT_SESSIONS_RAW" "required"
wait_for_sessions "$OPTIONAL_SESSIONS_RAW" "optional"

read -r -a patterns <<< "$PATTERNS_RAW"
log "final summary"
"$PYTHON_BIN" scripts/report_offline_progress.py "${patterns[@]}" >>"$LOG" 2>&1 || true
echo >>"$LOG"
"$PYTHON_BIN" scripts/summarize_offline_peaks.py "${patterns[@]}" \
  --root "$EXP_ROOT" \
  --baseline-csv "$BASELINE_CSV" \
  --min-step "$MIN_STEP" \
  --final-step "$FINAL_STEP" \
  --top-k "$TOP_K" \
  --sort-key "$SORT_KEY" \
  --show-top 260 >>"$LOG" 2>&1 || true
log "final summary finished"
