#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSION="${WAIT_SESSION:?set WAIT_SESSION to the tmux session to watch for appearance}"
SUMMARY_SESSION="${SUMMARY_SESSION:?set SUMMARY_SESSION to the tmux session to create}"
SESSIONS_RAW="${SESSIONS_RAW:?set SESSIONS_RAW to the watched tmux sessions}"
PATTERNS_RAW="${PATTERNS_RAW:?set PATTERNS_RAW to the run-group patterns}"
INTERVAL="${INTERVAL:-120}"
SUMMARY_LOG="${SUMMARY_LOG:?set SUMMARY_LOG to the summary log path}"
LOG="${LOG:-run_logs/queues/launchers/wait_summary_${SUMMARY_SESSION}.log}"

mkdir -p "$(dirname "$LOG")"
mkdir -p "$(dirname "$SUMMARY_LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

log "watch started wait_session=${WAIT_SESSION} summary_session=${SUMMARY_SESSION}"

while ! tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  if tmux has-session -t "$SUMMARY_SESSION" 2>/dev/null; then
    log "summary session already exists before wait target appears: ${SUMMARY_SESSION}; exiting"
    exit 0
  fi
  sleep "$INTERVAL"
done

if tmux has-session -t "$SUMMARY_SESSION" 2>/dev/null; then
  log "summary session already exists after wait target appears: ${SUMMARY_SESSION}; exiting"
  exit 0
fi

log "wait session appeared: ${WAIT_SESSION}; launching summary session ${SUMMARY_SESSION}"
tmux new-session -d -s "$SUMMARY_SESSION" \
  "cd '$ROOT' && SESSIONS_RAW='$SESSIONS_RAW' PATTERNS_RAW='$PATTERNS_RAW' SUMMARY_LOG='$SUMMARY_LOG' bash scripts/watch_puzzle_multi_session_summary.sh"
log "summary session launched: ${SUMMARY_SESSION}"
