#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

SESSION="${SESSION:?SESSION is required}"
PATTERN="${PATTERN:-ANTG_T1_ROB2_*}"
SEEDS="${SEEDS:-0-1}"
INTERVAL="${INTERVAL:-600}"
LOG="${LOG:-run_logs/queues/launchers/watch_${SESSION}_summary.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/${SESSION}_summary.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

log "robust2 summary watcher started session=${SESSION} pattern=${PATTERN} seeds=${SEEDS}"

while tmux has-session -t "$SESSION" 2>/dev/null; do
  /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_robust2.py "$PATTERN" --seeds "$SEEDS" >"$SUMMARY_LOG.tmp" || true
  tail -n +1 "$SUMMARY_LOG.tmp" >"$SUMMARY_LOG"
  log "session still running; latest summary snapshot written to ${SUMMARY_LOG}"
  sleep "$INTERVAL"
done

log "session ended; writing final robust2 summary"
/root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_robust2.py "$PATTERN" --seeds "$SEEDS" --show-curves >"$SUMMARY_LOG"
cat "$SUMMARY_LOG" >>"$LOG"
log "robust2 summary watcher completed"
