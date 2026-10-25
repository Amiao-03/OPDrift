#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSION="${WAIT_SESSION:?set WAIT_SESSION}"
WAIT_WINDOWS_RAW="${WAIT_WINDOWS_RAW:?set WAIT_WINDOWS_RAW}"
LAUNCH_GLOB="${LAUNCH_GLOB:?set LAUNCH_GLOB}"
LAUNCH_SESSION="${LAUNCH_SESSION:?set LAUNCH_SESSION}"
LAUNCHER="${LAUNCHER:-scripts/launch_antmaze_queue_glob_tmux.sh}"
INTERVAL="${INTERVAL:-120}"
LOG="${LOG:-run_logs/queues/launchers/watch_tmux_windows_then_launch_glob.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

window_active() {
  local session="$1"
  local name="$2"
  if ! tmux has-session -t "=${session}" 2>/dev/null; then
    return 1
  fi
  tmux list-windows -t "$session" -F '#{window_name}' 2>/dev/null | grep -Fxq "$name"
}

any_window_active() {
  local windows=()
  read -r -a windows <<< "$WAIT_WINDOWS_RAW"
  local window
  for window in "${windows[@]}"; do
    if window_active "$WAIT_SESSION" "$window"; then
      return 0
    fi
  done
  return 1
}

log "watch started wait_session=${WAIT_SESSION} wait_windows=${WAIT_WINDOWS_RAW} launch_session=${LAUNCH_SESSION} launch_glob=${LAUNCH_GLOB}"
while any_window_active; do
  log "waiting for windows: ${WAIT_SESSION} ${WAIT_WINDOWS_RAW}"
  sleep "$INTERVAL"
done

if tmux has-session -t "=${LAUNCH_SESSION}" 2>/dev/null; then
  log "launch session already exists: ${LAUNCH_SESSION}"
  exit 0
fi

log "launching ${LAUNCH_SESSION}"
OPDRIFT_CONDA_ENV="${OPDRIFT_CONDA_ENV:-opdrift}" bash "$LAUNCHER" "$LAUNCH_GLOB" "$LAUNCH_SESSION" | tee -a "$LOG"
log "launch completed"
