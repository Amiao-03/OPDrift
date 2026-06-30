#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:-1}"
SWEEP_SESSION="${SWEEP_SESSION:-opdrift_giant_t${TASK_ID}_seed0_sweep}"
CONFIG_DIR="${CONFIG_DIR:-configs/antmaze_giant_singletask}"
SWEEP_QUEUE_GLOB="${SWEEP_QUEUE_GLOB:-queue_task${TASK_ID}_seed0_sweep_gpu*.yaml}"
PHASE2_PREFIX="${PHASE2_PREFIX:-${CONFIG_DIR}/queue_task${TASK_ID}_phase2_seed0}"
PHASE2_SESSION="${PHASE2_SESSION:-opdrift_giant_t${TASK_ID}_phase2_seed0}"
EXTEND_PREFIX="${EXTEND_PREFIX:-${CONFIG_DIR}/queue_task${TASK_ID}_extend_seed0}"
EXTEND_SESSION="${EXTEND_SESSION:-opdrift_giant_t${TASK_ID}_extend_seed0}"
EXTEND_TOP_N="${EXTEND_TOP_N:-4}"
NEXT_TASK_ON_EXTEND="${NEXT_TASK_ON_EXTEND:-}"
NEXT_TASK_GPUS_ON_EXTEND="${NEXT_TASK_GPUS_ON_EXTEND:-4,5,6,7}"
NEXT_TASK_AFTER_FINAL="${NEXT_TASK_AFTER_FINAL:-$((TASK_ID + 1))}"
FINAL_SEEDS="${FINAL_SEEDS:-0-11}"
FINAL_GPUS="${FINAL_GPUS:-0,1,2,3,4,5,6,7}"
FINAL_STEP="${FINAL_STEP:-1000000}"
MAX_STEP="${MAX_STEP:-1500000}"
INTERVAL="${INTERVAL:-60}"
LOG="${LOG:-run_logs/queues/launchers/watch_giant_task${TASK_ID}_seed0_then_next.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_seed0_summary.log}"
DECISION_LOG="${DECISION_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_seed0_decision.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

seed_suffix() {
  local raw="${1//[[:space:]]/}"
  if [ "$raw" = "0-15" ]; then
    printf '%s\n' "16seed"
    return
  fi
  raw="${raw//-/_}"
  raw="${raw//,/_}"
  printf 'seed%s\n' "$raw"
}

seed0_complete() {
  /root/miniconda3/envs/fql/bin/python - "$CONFIG_DIR" "$SWEEP_QUEUE_GLOB" "$FINAL_STEP" <<'PY'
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

launch_final() {
  log "freezing giant task${TASK_ID} final config"
  DECISION=$(/root/miniconda3/envs/fql/bin/python scripts/freeze_antmaze_seed0_winner.py \
    --task "$TASK_ID" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$SWEEP_QUEUE_GLOB" \
    --final-step "$FINAL_STEP" \
    --group-prefix ANTG)
  printf '%s\n' "$DECISION" >>"$LOG"
  FINAL_TAG=$(printf '%s\n' "$DECISION" | awk -F= '$1=="final_tag" {print $2}')
  FINAL_CONFIG=$(printf '%s\n' "$DECISION" | awk -F= '$1=="final_config" {print $2}')
  FINAL_GROUP=$(printf '%s\n' "$DECISION" | awk -F= '$1=="final_group" {print $2}')
  FINAL_QUEUE_SUFFIX=$(seed_suffix "$FINAL_SEEDS")
  FINAL_PREFIX="${CONFIG_DIR}/queue_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}"
  FINAL_SESSION_NAME="${FINAL_SESSION:-opdrift_giant_t${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}}"

  log "generating giant task${TASK_ID} final queues group=${FINAL_GROUP} seeds=${FINAL_SEEDS} config=${FINAL_CONFIG}"
  ANTMAZE_FINAL_GPUS="$FINAL_GPUS" /root/miniconda3/envs/fql/bin/python scripts/generate_antmaze_final_16seed_queues.py \
    --task "$TASK_ID" \
    --tag "$FINAL_TAG" \
    --config "$FINAL_CONFIG" \
    --out-dir "$CONFIG_DIR" \
    --seeds "$FINAL_SEEDS" \
    --queue-suffix "$FINAL_QUEUE_SUFFIX" >>"$LOG" 2>&1

  log "launching giant task${TASK_ID} final session=${FINAL_SESSION_NAME}"
  ANTMAZE_FINAL_GPUS="$FINAL_GPUS" bash scripts/launch_antmaze_final_16seed_tmux.sh "$FINAL_PREFIX" "$FINAL_SESSION_NAME" >>"$LOG" 2>&1
}

launch_final_summary_watch() {
  local watch_session="${FINAL_SUMMARY_SESSION:-opdrift_giant_t${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_summary_watch}"
  local watch_log="${FINAL_SUMMARY_WATCH_LOG:-run_logs/queues/launchers/watch_giant_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_best8.log}"
  local final_summary_log="${FINAL_SUMMARY_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_best8_summary.log}"
  if tmux has-session -t "$watch_session" 2>/dev/null; then
    log "final summary watcher already exists: ${watch_session}"
    return
  fi
  log "starting final best8/window3 watcher=${watch_session}"
  tmux new-session -d -s "$watch_session" \
    "cd '$ROOT' && GROUP='$FINAL_GROUP' SESSION='$FINAL_SESSION_NAME' FINAL_STEP='$FINAL_STEP' BEST_SEEDS=8 SEEDS='$FINAL_SEEDS' INTERVAL='$INTERVAL' LOG='$watch_log' SUMMARY_LOG='$final_summary_log' bash scripts/watch_antmaze_final_best8_summary.sh" >>"$LOG" 2>&1
}

launch_final_then_next_watch() {
  if [ -z "$NEXT_TASK_AFTER_FINAL" ] || [ "$NEXT_TASK_AFTER_FINAL" -gt 5 ]; then
    log "no final-to-next watcher needed next=${NEXT_TASK_AFTER_FINAL:-none}"
    return
  fi
  local watch_session="${FINAL_NEXT_SESSION:-opdrift_giant_t${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_then_t${NEXT_TASK_AFTER_FINAL}}"
  local watch_log="${FINAL_NEXT_LOG:-run_logs/queues/launchers/watch_giant_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_then_t${NEXT_TASK_AFTER_FINAL}.log}"
  local final_summary_log="${FINAL_NEXT_SUMMARY_LOG:-run_logs/queues/launchers/giant_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_best8_summary.log}"
  if tmux has-session -t "$watch_session" 2>/dev/null; then
    log "final-to-next watcher already exists: ${watch_session}"
    return
  fi
  log "starting final-to-next watcher=${watch_session} next_task=${NEXT_TASK_AFTER_FINAL}"
  tmux new-session -d -s "$watch_session" \
    "cd '$ROOT' && FINAL_GROUP='$FINAL_GROUP' FINAL_SESSION='$FINAL_SESSION_NAME' FINAL_SEEDS='$FINAL_SEEDS' FINAL_STEP='$FINAL_STEP' BEST_SEEDS=8 FINAL_TASK_ID='$TASK_ID' FINAL_TAG='$FINAL_TAG' CONFIG_DIR='$CONFIG_DIR' NEXT_TASK_ID='$NEXT_TASK_AFTER_FINAL' NEXT_GPUS='$FINAL_GPUS' INTERVAL='$INTERVAL' LOG='$watch_log' SUMMARY_LOG='$final_summary_log' bash scripts/watch_antmaze_giant_final_then_launch_seed0.sh" >>"$LOG" 2>&1
}

launch_phase2() {
  log "launching giant task${TASK_ID} phase2 tuning session=${PHASE2_SESSION} prefix=${PHASE2_PREFIX}"
  ANTMAZE_FINAL_GPUS="$FINAL_GPUS" bash scripts/launch_antmaze_final_16seed_tmux.sh "$PHASE2_PREFIX" "$PHASE2_SESSION" >>"$LOG" 2>&1
}

launch_extend() {
  log "generating giant task${TASK_ID} extension queues top_n=${EXTEND_TOP_N} max_step=${MAX_STEP}"
  /root/miniconda3/envs/fql/bin/python scripts/generate_antmaze_giant_extension_queues.py \
    --task "$TASK_ID" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$SWEEP_QUEUE_GLOB" \
    --final-step "$FINAL_STEP" \
    --max-step "$MAX_STEP" \
    --top-n "$EXTEND_TOP_N" \
    --queue-prefix "queue_task${TASK_ID}_extend_seed0" >>"$LOG" 2>&1
  log "launching giant task${TASK_ID} extension session=${EXTEND_SESSION} prefix=${EXTEND_PREFIX}"
  ANTMAZE_FINAL_GPUS="$FINAL_GPUS" bash scripts/launch_antmaze_final_16seed_tmux.sh "$EXTEND_PREFIX" "$EXTEND_SESSION" >>"$LOG" 2>&1

  if [ -n "$NEXT_TASK_ON_EXTEND" ]; then
    local next_prefix="${CONFIG_DIR}/queue_task${NEXT_TASK_ON_EXTEND}_seed0_sweep"
    local next_session="opdrift_giant_t${NEXT_TASK_ON_EXTEND}_seed0_sweep"
    if tmux has-session -t "$next_session" 2>/dev/null; then
      log "next task seed0 sweep already running on extension overlap: ${next_session}"
    else
      log "launching next task${NEXT_TASK_ON_EXTEND} seed0 sweep during extension gpus=${NEXT_TASK_GPUS_ON_EXTEND}"
      ANTMAZE_FINAL_GPUS="$NEXT_TASK_GPUS_ON_EXTEND" bash scripts/launch_antmaze_final_16seed_tmux.sh "$next_prefix" "$next_session" >>"$LOG" 2>&1
    fi
  fi
}

log "watcher started task=${TASK_ID} sweep_session=${SWEEP_SESSION} queue_glob=${SWEEP_QUEUE_GLOB}"
session_seen=0
phase2_used=0

while true; do
  if tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
    session_seen=1
  fi

  if seed0_complete >>"$LOG" 2>&1; then
    log "giant task${TASK_ID} seed0 sweep complete; summarizing"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_seed0_windows.py \
      --config-dir "$CONFIG_DIR" \
      --queue-task "$TASK_ID" \
      --queue-glob "$SWEEP_QUEUE_GLOB" \
      --final-step "$FINAL_STEP" \
      "ANTG_T${TASK_ID}*" >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"

    /root/miniconda3/envs/fql/bin/python scripts/decide_antmaze_giant_seed0_action.py \
      --task "$TASK_ID" \
      --config-dir "$CONFIG_DIR" \
      --queue-glob "$SWEEP_QUEUE_GLOB" \
      --final-step "$FINAL_STEP" \
      --max-step "$MAX_STEP" >"$DECISION_LOG"
    cat "$DECISION_LOG" >>"$LOG"
    ACTION=$(awk -F= '$1=="action" {print $2}' "$DECISION_LOG" | tail -1)

    if [ "$ACTION" = "final" ]; then
      launch_final
      launch_final_summary_watch
      launch_final_then_next_watch
    elif [ "$ACTION" = "extend" ]; then
      launch_extend
      SWEEP_SESSION="$EXTEND_SESSION"
      SWEEP_QUEUE_GLOB="queue_task${TASK_ID}_extend_seed0_gpu*.yaml"
      FINAL_STEP="$MAX_STEP"
      session_seen=0
      log "continuing watcher on extension session=${SWEEP_SESSION} queue_glob=${SWEEP_QUEUE_GLOB} final_step=${FINAL_STEP}"
      sleep "$INTERVAL"
      continue
    elif [ "$ACTION" = "phase2" ]; then
      if [ "$phase2_used" -eq 1 ]; then
        log "phase2 already used for task${TASK_ID}; no further automatic phase2"
      else
        launch_phase2
        SWEEP_SESSION="$PHASE2_SESSION"
        SWEEP_QUEUE_GLOB="queue_task${TASK_ID}_phase2_seed0_gpu*.yaml"
        session_seen=0
        phase2_used=1
        log "continuing watcher on phase2 session=${SWEEP_SESSION} queue_glob=${SWEEP_QUEUE_GLOB} final_step=${FINAL_STEP}"
        sleep "$INTERVAL"
        continue
      fi
    else
      log "decision action=${ACTION}; no launch"
    fi
    log "watcher completed action=${ACTION}"
    exit 0
  fi

  if [ "$session_seen" -eq 1 ] && ! tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
    log "sweep session ended before expected params_${FINAL_STEP}.pkl files appeared; not launching next action"
    exit 1
  fi

  sleep "$INTERVAL"
done
