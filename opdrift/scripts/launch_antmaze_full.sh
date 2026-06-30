#!/bin/bash
# Launch one long antmaze task1 run in the background.
# Usage: bash scripts/launch_antmaze_full.sh {fql|opdrift-l0|opdrift-l1|opdrift-l2} [seed] [extra main.py flags...]
set -euo pipefail

MODE=${1:-opdrift-l2}
SEED=${2:-0}
EXTRA=("${@:3}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG_DIR="$ROOT/run_logs"
mkdir -p "$LOG_DIR"

STAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/${MODE}_seed${SEED}_full_${STAMP}.log"
PID_FILE="$LOG_DIR/${MODE}_seed${SEED}_full_${STAMP}.pid"

setsid -f "$ROOT/scripts/run_antmaze_full_worker.sh" "$MODE" "$SEED" "${EXTRA[@]}" > "$LOG_FILE" 2>&1 &

PID=$!
printf '%s\n' "$PID" > "$PID_FILE"
printf 'pid=%s\nlog=%s\npid_file=%s\n' "$PID" "$LOG_FILE" "$PID_FILE"
