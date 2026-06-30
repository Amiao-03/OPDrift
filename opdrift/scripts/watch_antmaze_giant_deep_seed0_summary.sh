#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:-1}"
SWEEP_SESSION="${SWEEP_SESSION:-opdrift_giant_t${TASK_ID}_deep_seed0_sweep}"
CONFIG_DIR="${CONFIG_DIR:-configs/antmaze_giant_singletask}"
QUEUE_GLOB="${QUEUE_GLOB:-queue_task${TASK_ID}_deep_seed0_gpu*.yaml}"
FINAL_STEP="${FINAL_STEP:-1000000}"
INTERVAL="${INTERVAL:-300}"
LOG="${LOG:-run_logs/queues/launchers/watch_giant_task${TASK_ID}_deep_seed0_summary.log}"
DEEP_SUMMARY_LOG="${DEEP_SUMMARY_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_deep_seed0_summary.log}"
ALL_SUMMARY_LOG="${ALL_SUMMARY_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_all_seed0_summary_after_deep.log}"
DECISION_LOG="${DECISION_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_deep_seed0_table3_decision.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

seed0_complete() {
  /root/miniconda3/envs/fql/bin/python - "$CONFIG_DIR" "$QUEUE_GLOB" "$FINAL_STEP" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_seed0_windows import latest_seed0_dir

config_dir = Path(sys.argv[1])
queue_glob = sys.argv[2]
final_step = int(sys.argv[3])
base = Path("offline_o2o/exp/fql")

groups = []
for queue_path in sorted(config_dir.glob(queue_glob)):
    queue = load_queue(queue_path)
    for run in queue["runs"]:
        config_path = resolve_config(queue_path, str(run["config"]))
        cfg = load_simple_yaml(config_path)
        groups.append(str(cfg["run_group"]))

missing = []
for group in sorted(set(groups)):
    run_dir = latest_seed0_dir(base / group)
    if run_dir is None or not (run_dir / f"params_{final_step}.pkl").exists():
        missing.append(group)

print(f"complete={len(set(groups)) - len(missing)}/{len(set(groups))} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

log "deep watcher started task=${TASK_ID} session=${SWEEP_SESSION} queue_glob=${QUEUE_GLOB}"
session_seen=0

while true; do
  if tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
    session_seen=1
  fi

  if seed0_complete >>"$LOG" 2>&1; then
    log "deep seed0 sweep complete; writing summaries"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_seed0_windows.py \
      --config-dir "$CONFIG_DIR" \
      --queue-task "$TASK_ID" \
      --queue-glob "$QUEUE_GLOB" \
      --final-step "$FINAL_STEP" \
      "ANTG_T${TASK_ID}*" >"$DEEP_SUMMARY_LOG"
    cat "$DEEP_SUMMARY_LOG" >>"$LOG"

    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_seed0_windows.py \
      --config-dir "$CONFIG_DIR" \
      --baseline-task "$TASK_ID" \
      --final-step "$FINAL_STEP" \
      "ANTG_T${TASK_ID}*" >"$ALL_SUMMARY_LOG"
    cat "$ALL_SUMMARY_LOG" >>"$LOG"

    /root/miniconda3/envs/fql/bin/python scripts/decide_antmaze_giant_seed0_action.py \
      --task "$TASK_ID" \
      --config-dir "$CONFIG_DIR" \
      --queue-glob "$QUEUE_GLOB" \
      --final-step "$FINAL_STEP" \
      --max-step 1500000 >"$DECISION_LOG"
    cat "$DECISION_LOG" >>"$LOG"

    log "deep watcher completed summary_only"
    exit 0
  fi

  if [ "$session_seen" -eq 1 ] && ! tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
    log "deep sweep session ended before params_${FINAL_STEP}.pkl files appeared"
    exit 1
  fi

  sleep "$INTERVAL"
done
