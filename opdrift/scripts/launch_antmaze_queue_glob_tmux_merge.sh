#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <queue-glob-or-prefix> [session]" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p run_logs/queues/launchers

PATTERN="$1"
SESSION="${2:-$(basename "$PATTERN")}"
STAMP=$(date +%Y%m%d_%H%M%S)

if [[ "$PATTERN" == *"*"* || "$PATTERN" == *"?"* || "$PATTERN" == *"["* ]]; then
  mapfile -t QUEUES < <(compgen -G "$PATTERN" | sort)
else
  if [ -f "$PATTERN" ]; then
    QUEUES=("$PATTERN")
  else
    mapfile -t QUEUES < <(compgen -G "${PATTERN}_gpu*.yaml" | sort)
  fi
fi

if [ "${#QUEUES[@]}" -eq 0 ]; then
  echo "no queue files matched: $PATTERN" >&2
  exit 1
fi

session_exists=0
if tmux has-session -t "=${SESSION}" 2>/dev/null; then
  session_exists=1
fi

FIRST=$((1 - session_exists))
for QUEUE in "${QUEUES[@]}"; do
  BASENAME=$(basename "$QUEUE")
  if [[ "$BASENAME" != *_gpu*.yaml ]]; then
    echo "queue filename must match *_gpu<digits>[suffix].yaml: $BASENAME" >&2
    exit 1
  fi
  SUFFIX="${BASENAME##*_gpu}"
  SUFFIX="${SUFFIX%.yaml}"
  GPU="${SUFFIX%%[!0-9]*}"
  if [ -z "$GPU" ]; then
    echo "queue filename must include digits after final _gpu: $BASENAME" >&2
    exit 1
  fi
  WINDOW="gpu${SUFFIX}"
  if [ "$session_exists" -eq 1 ] && tmux list-windows -t "$SESSION" -F '#W' | grep -qx "$WINDOW"; then
    echo "skip existing window session=${SESSION} window=${WINDOW} queue=${QUEUE}"
    continue
  fi
  LOG="run_logs/queues/launchers/${BASENAME%.yaml}_tmux_${STAMP}.log"
  printf -v CMD \
    'env OPDRIFT_CONDA_ROOT=%q OPDRIFT_CONDA_ENV=%q OPDRIFT_PYTHON_BIN=%q bash scripts/run_antmaze_queue_tmux_worker.sh %q %q %q' \
    "${OPDRIFT_CONDA_ROOT:-}" \
    "${OPDRIFT_CONDA_ENV:-}" \
    "${OPDRIFT_PYTHON_BIN:-}" \
    "$GPU" \
    "$QUEUE" \
    "$LOG"
  if [ "$FIRST" -eq 1 ]; then
    tmux new-session -d -s "$SESSION" -n "$WINDOW" "$CMD"
    FIRST=0
    session_exists=1
  else
    tmux new-window -t "$SESSION" -n "$WINDOW" "$CMD"
  fi
  echo "gpu=${GPU} queue=${QUEUE} log=${LOG}"
done

tmux list-windows -t "$SESSION"
