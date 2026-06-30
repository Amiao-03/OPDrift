#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK2_SESSION="${TASK2_SESSION:-opdrift_t2_final_d8_16seed}"
TASK2_GROUP="${TASK2_GROUP:-ANTL_T2_FINAL_D8_BD010_1P5M}"
TASK3_SESSION="${TASK3_SESSION:-opdrift_t3_seed0_sweep}"
INTERVAL="${INTERVAL:-60}"
LOG="${LOG:-run_logs/queues/launchers/watch_task2_then_launch_task3.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

task2_complete() {
  /root/miniconda3/envs/fql/bin/python - "$TASK2_GROUP" <<'PY'
import sys
from pathlib import Path

group = sys.argv[1]
base = Path("offline_o2o/exp/fql") / group
complete = []
for seed in range(16):
    found = False
    for run_dir in sorted(base.glob(f"sd{seed:03d}_*")):
        if (run_dir / "params_1500000.pkl").exists():
            found = True
    if found:
        complete.append(seed)
missing = [seed for seed in range(16) if seed not in complete]
print(f"complete={complete} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

log "watcher started task2_session=${TASK2_SESSION} task2_group=${TASK2_GROUP} task3_session=${TASK3_SESSION}"

while true; do
  if task2_complete >>"$LOG" 2>&1; then
    log "task2 final 16 seeds complete; cleaning checkpoints before task3"
    /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
    log "launching task3 seed0 sweep"
    bash scripts/launch_antmaze_task3_seed0_sweep_tmux.sh "$TASK3_SESSION" >>"$LOG" 2>&1
    log "task3 launch command finished"
    exit 0
  fi

  if ! tmux has-session -t "$TASK2_SESSION" 2>/dev/null; then
    log "task2 tmux session ended before all 16 seeds completed; not launching task3"
    exit 1
  fi

  sleep "$INTERVAL"
done
