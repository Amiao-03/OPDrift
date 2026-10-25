#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSIONS_RAW="${WAIT_SESSIONS_RAW:?set WAIT_SESSIONS_RAW to a space-separated tmux session list}"
BLOCK_SESSIONS_RAW="${BLOCK_SESSIONS_RAW:-}"
LAUNCH_GLOB="${LAUNCH_GLOB:?set LAUNCH_GLOB to the queue-file glob to launch}"
LAUNCH_SESSION="${LAUNCH_SESSION:?set LAUNCH_SESSION to the tmux session name to create}"
LAUNCHER="${LAUNCHER:-scripts/launch_antmaze_queue_glob_tmux.sh}"
ALLOW_EXISTING_SESSION="${ALLOW_EXISTING_SESSION:-0}"
INTERVAL="${INTERVAL:-120}"
LOG="${LOG:-run_logs/queues/launchers/wait_then_launch_${LAUNCH_SESSION}.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

all_sessions_done() {
  local sessions=()
  read -r -a sessions <<< "$WAIT_SESSIONS_RAW"
  local session
  for session in "${sessions[@]}"; do
    if tmux has-session -t "=${session}" 2>/dev/null; then
      return 1
    fi
  done
  return 0
}

any_block_session_active() {
  if [ -z "$BLOCK_SESSIONS_RAW" ]; then
    return 1
  fi
  local sessions=()
  read -r -a sessions <<< "$BLOCK_SESSIONS_RAW"
  local session
  for session in "${sessions[@]}"; do
    if tmux has-session -t "=${session}" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

log "watch started wait_sessions=${WAIT_SESSIONS_RAW} block_sessions=${BLOCK_SESSIONS_RAW:-none} launch_glob=${LAUNCH_GLOB} launch_session=${LAUNCH_SESSION} launcher=${LAUNCHER} allow_existing_session=${ALLOW_EXISTING_SESSION}"

while true; do
  if [ "$ALLOW_EXISTING_SESSION" != "1" ] && tmux has-session -t "=${LAUNCH_SESSION}" 2>/dev/null; then
    log "launch session already exists: ${LAUNCH_SESSION}; exiting"
    exit 0
  fi
  if all_sessions_done; then
    if any_block_session_active; then
      log "wait sessions finished, but at least one block session is still active; deferring launch"
      sleep "$INTERVAL"
      continue
    fi
    log "all wait sessions finished; launching ${LAUNCH_SESSION}"
    OPDRIFT_CONDA_ENV=opdrift bash "$LAUNCHER" "$LAUNCH_GLOB" "$LAUNCH_SESSION" >>"$LOG" 2>&1
    log "launch completed ${LAUNCH_SESSION}"
    exit 0
  fi
  sleep "$INTERVAL"
done
