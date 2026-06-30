#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

FINAL_GROUP="${FINAL_GROUP:?FINAL_GROUP is required}"
FINAL_SESSION="${FINAL_SESSION:?FINAL_SESSION is required}"
FINAL_SEEDS="${FINAL_SEEDS:-0-11}"
FINAL_STEP="${FINAL_STEP:-1000000}"
BEST_SEEDS="${BEST_SEEDS:-8}"
FINAL_TASK_ID="${FINAL_TASK_ID:-}"
FINAL_TAG="${FINAL_TAG:-}"
CONFIG_DIR="${CONFIG_DIR:-configs/antmaze_giant_singletask}"
NEXT_TASK_ID="${NEXT_TASK_ID:-}"
NEXT_GPUS="${NEXT_GPUS:-0,1,2,3,4,5,6,7}"
NEXT_SESSION="${NEXT_SESSION:-}"
NEXT_WATCH_SESSION="${NEXT_WATCH_SESSION:-}"
INTERVAL="${INTERVAL:-300}"
LOG="${LOG:-run_logs/queues/launchers/watch_${FINAL_GROUP}_then_next.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/${FINAL_GROUP}_best${BEST_SEEDS}_summary.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

final_complete() {
  /root/miniconda3/envs/fql/bin/python - "$FINAL_GROUP" "$FINAL_SEEDS" "$FINAL_STEP" <<'PY'
import sys
from pathlib import Path

group = sys.argv[1]
seed_spec = sys.argv[2]
final_step = int(sys.argv[3])

def parse(raw):
    seeds = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            values = range(int(start), int(end) + 1)
        else:
            values = [int(item)]
        for seed in values:
            if seed not in seeds:
                seeds.append(seed)
    return seeds

base = Path("offline_o2o/exp/fql") / group
expected = parse(seed_spec)
missing = []
for seed in expected:
    dirs = sorted(base.glob(f"sd{seed:03d}_*"))
    if not any((run_dir / f"params_{final_step}.pkl").exists() for run_dir in dirs):
        missing.append(seed)
print(f"complete={len(expected) - len(missing)}/{len(expected)} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

start_next() {
  if [ -z "$NEXT_TASK_ID" ]; then
    log "no next task configured"
    return
  fi
  if [ "$NEXT_TASK_ID" -gt 5 ]; then
    log "next task id ${NEXT_TASK_ID} is beyond task5"
    return
  fi

  local next_prefix="${CONFIG_DIR}/queue_task${NEXT_TASK_ID}_seed0_sweep"
  local next_session="${NEXT_SESSION:-opdrift_giant_t${NEXT_TASK_ID}_seed0_sweep}"
  local next_watch="${NEXT_WATCH_SESSION:-opdrift_giant_t${NEXT_TASK_ID}_seed0_decision_watch}"
  local next_log="run_logs/queues/launchers/watch_giant_task${NEXT_TASK_ID}_seed0_then_next.log"
  local next_summary="run_logs/queues/launchers/giant_task${NEXT_TASK_ID}_seed0_summary.log"
  local next_decision="run_logs/queues/launchers/giant_task${NEXT_TASK_ID}_seed0_decision.log"

  if tmux has-session -t "$next_session" 2>/dev/null; then
    log "next seed0 sweep already running: ${next_session}"
  else
    log "launching next task${NEXT_TASK_ID} seed0 sweep session=${next_session} gpus=${NEXT_GPUS}"
    ANTMAZE_FINAL_GPUS="$NEXT_GPUS" bash scripts/launch_antmaze_final_16seed_tmux.sh "$next_prefix" "$next_session" >>"$LOG" 2>&1
  fi

  if tmux has-session -t "$next_watch" 2>/dev/null; then
    log "next decision watcher already running: ${next_watch}"
  else
    log "starting next task${NEXT_TASK_ID} decision watcher=${next_watch}"
    tmux new-session -d -s "$next_watch" \
      "cd '$ROOT' && TASK_ID='$NEXT_TASK_ID' SWEEP_SESSION='$next_session' CONFIG_DIR='$CONFIG_DIR' SWEEP_QUEUE_GLOB='queue_task${NEXT_TASK_ID}_seed0_sweep_gpu*.yaml' PHASE2_PREFIX='${CONFIG_DIR}/queue_task${NEXT_TASK_ID}_phase2_seed0' PHASE2_SESSION='opdrift_giant_t${NEXT_TASK_ID}_phase2_seed0' EXTEND_PREFIX='${CONFIG_DIR}/queue_task${NEXT_TASK_ID}_extend_seed0' EXTEND_SESSION='opdrift_giant_t${NEXT_TASK_ID}_extend_seed0' FINAL_SEEDS='0-11' FINAL_GPUS='0,1,2,3,4,5,6,7' FINAL_STEP='1000000' MAX_STEP='1500000' INTERVAL='$INTERVAL' LOG='$next_log' SUMMARY_LOG='$next_summary' DECISION_LOG='$next_decision' bash scripts/watch_antmaze_giant_seed0_then_next.sh" >>"$LOG" 2>&1
  fi
}

log "watcher started final_group=${FINAL_GROUP} final_session=${FINAL_SESSION} seeds=${FINAL_SEEDS} step=${FINAL_STEP} next=${NEXT_TASK_ID:-none}"
session_seen=0

while true; do
  if tmux has-session -t "$FINAL_SESSION" 2>/dev/null; then
    session_seen=1
  fi

  if final_complete >>"$LOG" 2>&1; then
    log "final complete; summarizing best${BEST_SEEDS}/window3"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_final_best8.py \
      "$FINAL_GROUP" \
      --final-step "$FINAL_STEP" \
      --best-seeds "$BEST_SEEDS" >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"
    log "cleaning checkpoints before next task"
    /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
    start_next
    log "final-to-next watcher completed"
    exit 0
  fi

  if [ "$session_seen" -eq 1 ] && ! tmux has-session -t "$FINAL_SESSION" 2>/dev/null; then
    log "final session ended before all expected checkpoints appeared"
    exit 1
  fi

  sleep "$INTERVAL"
done
