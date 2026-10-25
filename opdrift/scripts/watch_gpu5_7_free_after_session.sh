#!/bin/bash
set -euo pipefail

SESSION="${1:?usage: $0 <tmux-session-to-wait-for> [log-path]}"
LOG="${2:-run_logs/queues/launchers/p4s_free_gpu5_7_after_current_round.log}"

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p "$(dirname "$LOG")"

{
  echo "[watch] started=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo "[watch] policy=do_not_launch_new_jobs_on_gpu5_or_gpu7_after ${SESSION} finishes"
} >>"$LOG"

while tmux has-session -t "=${SESSION}" 2>/dev/null; do
  sleep 300
done

{
  echo "[watch] finished=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits \
    | awk -F, '$1 ~ /^ *(5|7)$/ {print "[watch] gpu"$1", mem"$2"/"$3", util"$4"%"}'
} >>"$LOG"
