#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:?set TASK_ID, e.g. 4}"
SWEEP_SESSION="${SWEEP_SESSION:-opdrift_t${TASK_ID}_seed0_sweep}"
CONFIG_DIR="${CONFIG_DIR:-configs/antmaze_large_multitask}"
SWEEP_QUEUE_GLOB="${SWEEP_QUEUE_GLOB:-queue_task${TASK_ID}_seed0_sweep_gpu*.yaml}"
SWEEP_GROUP_PATTERN="${SWEEP_GROUP_PATTERN:-ANTL_T${TASK_ID}*}"
SWEEP_EXTENDED="${SWEEP_EXTENDED:-0}"
ANTMAZE_SWEEP_AUTO_EXTEND="${ANTMAZE_SWEEP_AUTO_EXTEND:-1}"
EXTEND_QUEUE_GLOB="${EXTEND_QUEUE_GLOB:-}"
if [ -z "$EXTEND_QUEUE_GLOB" ] && [ "$TASK_ID" -eq 5 ]; then
  EXTEND_QUEUE_GLOB="queue_task5_seed0_sweep_1p5m_gpu*.yaml"
fi
EXTEND_QUEUE_TEMPLATE="${EXTEND_QUEUE_TEMPLATE:-configs/antmaze_large_multitask/queue_task${TASK_ID}_seed0_sweep_1p5m_gpu__GPU__.yaml}"
EXTEND_LAUNCH_SCRIPT="${EXTEND_LAUNCH_SCRIPT:-scripts/launch_antmaze_task${TASK_ID}_seed0_sweep_tmux.sh}"
EXTEND_SESSION="${EXTEND_SESSION:-${SWEEP_SESSION}_1p5m}"
INTERVAL="${INTERVAL:-60}"
LOG="${LOG:-run_logs/queues/launchers/watch_task${TASK_ID}_seed0_then_launch_final.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/task${TASK_ID}_seed0_final_decision_summary.log}"
EXTEND_DECISION_LOG="${EXTEND_DECISION_LOG:-run_logs/queues/launchers/task${TASK_ID}_seed0_extend_decision.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

select_final_gpus() {
  if [ -n "${ANTMAZE_FINAL_GPUS:-}" ]; then
    printf '%s\n' "$ANTMAZE_FINAL_GPUS"
    return
  fi

  local threshold="${ANTMAZE_FINAL_MAX_USED_MB:-5000}"
  local detected=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    detected=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
      | awk -F, -v threshold="$threshold" '
          {
            gsub(/^[ \t]+|[ \t]+$/, "", $1)
            gsub(/^[ \t]+|[ \t]+$/, "", $2)
            if (($2 + 0) <= threshold) {
              if (out != "") out = out ","
              out = out $1
            }
          }
          END { print out }
        ')
  fi

  if [ -n "$detected" ]; then
    printf '%s\n' "$detected"
  else
    printf '%s\n' "0,1,2,3,4,5,6,7"
  fi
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

seed0_sweep_complete() {
  /root/miniconda3/envs/fql/bin/python - "$TASK_ID" "$CONFIG_DIR" "$SWEEP_QUEUE_GLOB" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_seed0_windows import latest_seed0_dir

task = int(sys.argv[1])
config_dir = Path(sys.argv[2])
queue_glob = sys.argv[3]
base = Path("offline_o2o/exp/fql")
groups = {}
for queue_path in sorted(config_dir.glob(queue_glob)):
    queue = load_queue(queue_path)
    for run in queue["runs"]:
        config_path = resolve_config(queue_path, str(run["config"]))
        cfg = load_simple_yaml(config_path)
        group = str(cfg["run_group"])
        groups.setdefault(group, int(cfg.get("offline_steps", 1_500_000)))

missing = []
for group, offline_steps in groups.items():
    run_dir = latest_seed0_dir(base / group)
    ok = bool(run_dir and (run_dir / f"params_{offline_steps}.pkl").exists())
    if not ok:
        missing.append(group)

steps = sorted(set(groups.values()))
print(f"queue_glob={queue_glob} steps={steps} complete={len(groups) - len(missing)}/{len(groups)} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

sweep_final_step() {
  /root/miniconda3/envs/fql/bin/python - "$TASK_ID" "$CONFIG_DIR" "$SWEEP_QUEUE_GLOB" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config

task = int(sys.argv[1])
config_dir = Path(sys.argv[2])
queue_glob = sys.argv[3]
steps = []
for queue_path in sorted(config_dir.glob(queue_glob)):
    queue = load_queue(queue_path)
    for run in queue["runs"]:
        config_path = resolve_config(queue_path, str(run["config"]))
        cfg = load_simple_yaml(config_path)
        steps.append(int(cfg.get("offline_steps", 1_500_000)))
if not steps:
    raise SystemExit(f"no queue configs found for task={task} glob={queue_glob}")
print(max(steps))
PY
}

maybe_extend_sweep() {
  local current_final_step="$1"
  if [ "$ANTMAZE_SWEEP_AUTO_EXTEND" != "1" ] || [ "$SWEEP_EXTENDED" = "1" ] || [ -z "$EXTEND_QUEUE_GLOB" ]; then
    return 1
  fi

  log "checking whether task${TASK_ID} seed0 sweep should extend beyond ${current_final_step}"
  /root/miniconda3/envs/fql/bin/python scripts/decide_antmaze_extend_sweep.py \
    --task "$TASK_ID" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$SWEEP_QUEUE_GLOB" \
    --final-step "$current_final_step" >"$EXTEND_DECISION_LOG"
  cat "$EXTEND_DECISION_LOG" >>"$LOG"
  local decision
  decision=$(awk -F= '$1=="decision" {print $2}' "$EXTEND_DECISION_LOG" | tail -1)
  if [ "$decision" != "extend" ]; then
    log "task${TASK_ID} seed0 sweep will not extend; decision=${decision}"
    return 1
  fi

  log "task${TASK_ID} seed0 sweep shows late improvement; launching extension session=${EXTEND_SESSION} queue_glob=${EXTEND_QUEUE_GLOB}"
  /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
  ANTMAZE_SWEEP_QUEUE_TEMPLATE="$EXTEND_QUEUE_TEMPLATE" bash "$EXTEND_LAUNCH_SCRIPT" "$EXTEND_SESSION" >>"$LOG" 2>&1
  SWEEP_SESSION="$EXTEND_SESSION"
  SWEEP_QUEUE_GLOB="$EXTEND_QUEUE_GLOB"
  SWEEP_EXTENDED=1
  session_seen=0
  return 0
}

log "watcher started task=${TASK_ID} sweep_session=${SWEEP_SESSION} queue_glob=${SWEEP_QUEUE_GLOB}"
session_seen=0

while true; do
  if tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
    session_seen=1
  fi

  if seed0_sweep_complete >>"$LOG" 2>&1; then
    CURRENT_FINAL_STEP=$(sweep_final_step)
    log "task${TASK_ID} seed0 sweep complete; summarizing full checkpoint windows"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_seed0_windows.py \
      --queue-task "$TASK_ID" \
      --queue-glob "$SWEEP_QUEUE_GLOB" \
      --final-step "$CURRENT_FINAL_STEP" \
      "$SWEEP_GROUP_PATTERN" >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"

    if maybe_extend_sweep "$CURRENT_FINAL_STEP"; then
      sleep "$INTERVAL"
      continue
    fi

    log "freezing task${TASK_ID} top seed0 config"
    DECISION=$(/root/miniconda3/envs/fql/bin/python scripts/freeze_antmaze_seed0_winner.py \
      --task "$TASK_ID" \
      --config-dir "$CONFIG_DIR" \
      --queue-glob "$SWEEP_QUEUE_GLOB" \
      --final-step "$CURRENT_FINAL_STEP")
    printf '%s\n' "$DECISION" >>"$LOG"
    FINAL_GROUP=$(printf '%s\n' "$DECISION" | awk -F= '$1=="final_group" {print $2}')
    FINAL_TAG=$(printf '%s\n' "$DECISION" | awk -F= '$1=="final_tag" {print $2}')
    FINAL_CONFIG=$(printf '%s\n' "$DECISION" | awk -F= '$1=="final_config" {print $2}')
    FINAL_SEEDS="${ANTMAZE_FINAL_SEEDS:-0-7}"
    FINAL_QUEUE_SUFFIX="${ANTMAZE_FINAL_QUEUE_SUFFIX:-$(seed_suffix "$FINAL_SEEDS")}"
    FINAL_SESSION="${FINAL_SESSION:-opdrift_t${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}}"

    log "cleaning checkpoints before task${TASK_ID} final"
    /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
    FINAL_GPUS=$(select_final_gpus)
    log "selected task${TASK_ID} final GPUs=${FINAL_GPUS} max_used_mb=${ANTMAZE_FINAL_MAX_USED_MB:-5000}"
    log "generating task${TASK_ID} final seed batch queues seeds=${FINAL_SEEDS} suffix=${FINAL_QUEUE_SUFFIX} config=${FINAL_CONFIG} tag=${FINAL_TAG}"
    ANTMAZE_FINAL_GPUS="$FINAL_GPUS" /root/miniconda3/envs/fql/bin/python scripts/generate_antmaze_final_16seed_queues.py --task "$TASK_ID" --tag "$FINAL_TAG" --config "$FINAL_CONFIG" --seeds "$FINAL_SEEDS" --queue-suffix "$FINAL_QUEUE_SUFFIX" >>"$LOG" 2>&1
    log "launching task${TASK_ID} final seed batch session=${FINAL_SESSION}"
    ANTMAZE_FINAL_GPUS="$FINAL_GPUS" bash scripts/launch_antmaze_final_16seed_tmux.sh "configs/antmaze_large_multitask/queue_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}" "$FINAL_SESSION" >>"$LOG" 2>&1

    NEXT_TASK=$((TASK_ID + 1))
    POST_WATCH_SESSION="opdrift_auto_after_t${TASK_ID}_final"
    POST_LOG="run_logs/queues/launchers/watch_task${TASK_ID}_final_then_next.log"
    POST_SUMMARY="run_logs/queues/launchers/task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_summary.log"
    if tmux has-session -t "$POST_WATCH_SESSION" 2>/dev/null; then
      log "post-final watcher already exists: ${POST_WATCH_SESSION}"
    elif [ "$NEXT_TASK" -le 5 ]; then
      log "starting watcher to launch task${NEXT_TASK} after task${TASK_ID} final completes"
      tmux new-session -d -s "$POST_WATCH_SESSION" \
        "cd '$ROOT' && FINAL_GROUP='$FINAL_GROUP' FINAL_SESSION='$FINAL_SESSION' FINAL_SEEDS='$FINAL_SEEDS' FINAL_TASK_ID='$TASK_ID' FINAL_TAG='$FINAL_TAG' FINAL_CONFIG='$FINAL_CONFIG' FINAL_STEP='$CURRENT_FINAL_STEP' ANTMAZE_FINAL_GPUS='$FINAL_GPUS' NEXT_LAUNCH_SCRIPT='scripts/launch_antmaze_task${NEXT_TASK}_seed0_sweep_tmux.sh' NEXT_SESSION='opdrift_t${NEXT_TASK}_seed0_sweep' NEXT_WATCH_TASK='$NEXT_TASK' LOG='$POST_LOG' SUMMARY_LOG='$POST_SUMMARY' bash scripts/watch_final_then_launch_seed0_sweep.sh" >>"$LOG" 2>&1
    else
      log "starting watcher to summarize task${TASK_ID} final completion"
      tmux new-session -d -s "$POST_WATCH_SESSION" \
        "cd '$ROOT' && FINAL_GROUP='$FINAL_GROUP' FINAL_SESSION='$FINAL_SESSION' FINAL_SEEDS='$FINAL_SEEDS' FINAL_TASK_ID='$TASK_ID' FINAL_TAG='$FINAL_TAG' FINAL_CONFIG='$FINAL_CONFIG' FINAL_STEP='$CURRENT_FINAL_STEP' ANTMAZE_FINAL_GPUS='$FINAL_GPUS' LOG='$POST_LOG' SUMMARY_LOG='$POST_SUMMARY' bash scripts/watch_final_then_launch_seed0_sweep.sh" >>"$LOG" 2>&1
    fi

    log "task${TASK_ID} seed0-to-final launch command finished"
    exit 0
  fi

  if [ "$session_seen" -eq 1 ] && ! tmux has-session -t "$SWEEP_SESSION" 2>/dev/null; then
    log "task${TASK_ID} seed0 tmux session ended before expected groups completed; not launching final"
    exit 1
  fi

  sleep "$INTERVAL"
done
