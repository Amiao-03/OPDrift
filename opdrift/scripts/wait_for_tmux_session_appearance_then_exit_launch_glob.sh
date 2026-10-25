#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSION="${WAIT_SESSION:?set WAIT_SESSION to the tmux session to watch}"
LAUNCH_GLOB="${LAUNCH_GLOB:?set LAUNCH_GLOB to the queue-file glob to launch}"
LAUNCH_SESSION="${LAUNCH_SESSION:?set LAUNCH_SESSION to the tmux session name to create}"
INTERVAL="${INTERVAL:-120}"
LOG="${LOG:-run_logs/queues/launchers/wait_after_${WAIT_SESSION}_launch_${LAUNCH_SESSION}.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

log "watch started wait_session=${WAIT_SESSION} launch_glob=${LAUNCH_GLOB} launch_session=${LAUNCH_SESSION}"

while ! tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  if tmux has-session -t "$LAUNCH_SESSION" 2>/dev/null; then
    log "launch session already exists before wait target appears: ${LAUNCH_SESSION}; exiting"
    exit 0
  fi
  sleep "$INTERVAL"
done

log "wait session appeared: ${WAIT_SESSION}"

while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep "$INTERVAL"
done

if tmux has-session -t "$LAUNCH_SESSION" 2>/dev/null; then
  log "launch session already exists after wait target finished: ${LAUNCH_SESSION}; exiting"
  exit 0
fi

log "wait session finished; launching ${LAUNCH_SESSION}"
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh "$LAUNCH_GLOB" "$LAUNCH_SESSION" >>"$LOG" 2>&1
log "launch completed ${LAUNCH_SESSION}"
