#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:?set TASK_ID}"
CONFIG_DIR="${CONFIG_DIR:-configs/puzzle_4x4_100m_sparse_singletask}"
FINAL_GROUP="${FINAL_GROUP:?set FINAL_GROUP}"
FINAL_SESSION="${FINAL_SESSION:?set FINAL_SESSION}"
FINAL_EXTRA_SESSIONS_RAW="${FINAL_EXTRA_SESSIONS_RAW:-}"
FINAL_CONFIG="${FINAL_CONFIG:?set FINAL_CONFIG}"
FINAL_STEP="${FINAL_STEP:?set FINAL_STEP}"
FINAL_SEEDS="${FINAL_SEEDS:-0-11}"
TOP_K="${TOP_K:-8}"
FINAL_GPUS="${FINAL_GPUS:-0,1,2,3}"
FINAL_GPUS_EXPAND_SESSION="${FINAL_GPUS_EXPAND_SESSION:-}"
FINAL_GPUS_EXPANDED="${FINAL_GPUS_EXPANDED:-}"
FINAL_DUAL_PACK="${FINAL_DUAL_PACK:-0}"
MAX_WINDOWS_PER_GPU="${MAX_WINDOWS_PER_GPU:-2}"
NEXT_TASK_ID="${NEXT_TASK_ID:-}"
SEED0_DUAL_PACK="${SEED0_DUAL_PACK:-0}"
DUAL_SPLIT_SUFFIX="${DUAL_SPLIT_SUFFIX:-dual}"
EXTEND_NEAR_BEST_MARGIN="${EXTEND_NEAR_BEST_MARGIN:-}"
EXTEND_MIN_RISE="${EXTEND_MIN_RISE:-}"
EXTEND_MIN_PEAK_VALUE="${EXTEND_MIN_PEAK_VALUE:-}"
EXTEND_MIN_FINAL_VALUE="${EXTEND_MIN_FINAL_VALUE:-}"
EXTEND_REQUIRE_MONOTONE_TAIL="${EXTEND_REQUIRE_MONOTONE_TAIL:-0}"
INTERVAL="${INTERVAL:-600}"
LOG="${LOG:-run_logs/queues/launchers/p4s_t${TASK_ID}_final_then_next.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/${FINAL_GROUP}_top${TOP_K}_summary.log}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$LOG")"
mkdir -p "$(dirname "$SUMMARY_LOG")"

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"
}

any_final_session_active() {
  if tmux has-session -t "=${FINAL_SESSION}" 2>/dev/null; then
    return 0
  fi
  if [ -n "$FINAL_EXTRA_SESSIONS_RAW" ]; then
    local sessions=()
    read -r -a sessions <<< "$FINAL_EXTRA_SESSIONS_RAW"
    local session_name
    for session_name in "${sessions[@]}"; do
      if tmux has-session -t "=${session_name}" 2>/dev/null; then
        return 0
      fi
    done
  fi
  return 1
}

launch_queue_set() {
  local launch_target="$1"
  local session_name="$2"
  local dual_pack="${3:-0}"
  local launch_gpus="${4:-$FINAL_GPUS}"
  if [ "$dual_pack" = "1" ]; then
    ANTMAZE_FINAL_GPUS="$launch_gpus" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
      "$launch_target" "$session_name"
  else
    ANTMAZE_FINAL_GPUS="$launch_gpus" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_final_16seed_tmux.sh \
      "$launch_target" "$session_name"
  fi
}

resolve_final_gpus() {
  if [ -n "$FINAL_GPUS_EXPAND_SESSION" ] && [ -n "$FINAL_GPUS_EXPANDED" ]; then
    if ! tmux has-session -t "=${FINAL_GPUS_EXPAND_SESSION}" 2>/dev/null; then
      echo "$FINAL_GPUS_EXPANDED"
      return 0
    fi
  fi
  echo "$FINAL_GPUS"
}

resolve_max_windows_per_gpu() {
  if [ -n "$FINAL_GPUS_EXPAND_SESSION" ] && tmux has-session -t "=${FINAL_GPUS_EXPAND_SESSION}" 2>/dev/null; then
    echo 1
    return 0
  fi
  echo "$MAX_WINDOWS_PER_GPU"
}

next_task_already_started() {
  local next_task_id="$1"
  local existing_sessions=(
    "puzzle4x4_t${next_task_id}_seed0_follow"
    "p4s_t${next_task_id}_seed0_watch"
    "puzzle4x4_t${next_task_id}_follow_peak_12seed"
    "p4s_t${next_task_id}_final_watch"
    "p4s_t${next_task_id}_wait_launch"
    "p4s_t${next_task_id}_wait_watch"
  )

  local session_name
  for session_name in "${existing_sessions[@]}"; do
    if tmux has-session -t "=${session_name}" 2>/dev/null; then
      log "task${next_task_id} already has active session=${session_name}; skipping duplicate chained launch"
      return 0
    fi
  done

  local later_task_id
  for later_task_id in $(seq $((next_task_id + 1)) 5); do
    local later_sessions=(
      "puzzle4x4_t${later_task_id}_seed0_follow"
      "p4s_t${later_task_id}_seed0_watch"
      "puzzle4x4_t${later_task_id}_follow_peak_12seed"
      "p4s_t${later_task_id}_final_watch"
      "p4s_t${later_task_id}_wait_launch"
      "p4s_t${later_task_id}_wait_watch"
    )
    for session_name in "${later_sessions[@]}"; do
      if tmux has-session -t "=${session_name}" 2>/dev/null; then
        log "later task${later_task_id} already has active session=${session_name}; task${next_task_id} chain already progressed, skipping duplicate relaunch"
        return 0
      fi
    done
  done

  return 1
}

baseline_threshold() {
  "$PYTHON_BIN" - "$CONFIG_DIR/qam_table2_baselines.csv" "$1" <<'PY'
import csv
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
task_id = int(sys.argv[2])

if not csv_path.exists():
    raise SystemExit(0)

with csv_path.open(newline="") as f:
    for row in csv.DictReader(f):
        try:
            row_task = int(row["task"])
            value = float(row["best_mean"])
        except (KeyError, TypeError, ValueError):
            continue
        if row_task == task_id:
            print(int(value) if value.is_integer() else value)
            raise SystemExit(0)
PY
}

scale_threshold() {
  awk -v value="$1" -v ratio="$2" 'BEGIN {
    scaled = value * ratio
    rounded = int(scaled + 0.5)
    if (rounded < 1) {
      rounded = 1
    }
    print rounded
  }'
}

final_complete() {
  "$PYTHON_BIN" - "$FINAL_GROUP" "$FINAL_SEEDS" "$FINAL_STEP" <<'PY'
import sys
from pathlib import Path

group = sys.argv[1]
seed_spec = sys.argv[2]
final_step = int(sys.argv[3])
base = Path("offline_o2o/exp/fql") / group

def parse_seeds(raw: str):
    seeds = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            values = range(int(start_s), int(end_s) + 1)
        else:
            values = [int(item)]
        for seed in values:
            if seed not in seeds:
                seeds.append(seed)
    return seeds

expected = parse_seeds(seed_spec)
missing = []
for seed in expected:
    run_dirs = sorted(base.glob(f"sd{seed:03d}_*"))
    run_dir = run_dirs[-1] if run_dirs else None
    ok = run_dir is not None and (run_dir / f"params_{final_step}.pkl").exists()
    if not ok:
        missing.append(seed)
print(f"expected={expected} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

log "watching final session=${FINAL_SESSION} extra_sessions=${FINAL_EXTRA_SESSIONS_RAW:-none} group=${FINAL_GROUP} step=${FINAL_STEP}"
while true; do
  if final_complete >>"$LOG" 2>&1; then
    log "final group complete; writing top${TOP_K} peak summary"
    "$PYTHON_BIN" scripts/summarize_offline_peaks.py "$FINAL_GROUP" \
      --root offline_o2o/exp/fql \
      --baseline-csv "$CONFIG_DIR/qam_table2_baselines.csv" \
      --baseline-task "$TASK_ID" \
      --final-step "$FINAL_STEP" \
      --min-step 50000 \
      --top-k "$TOP_K" \
      --sort-key topk_mean >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"

    log "running checkpoint cleanup before next task"
    "$PYTHON_BIN" scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1 || true

    if [ -n "$NEXT_TASK_ID" ] && [ "$NEXT_TASK_ID" -le 5 ]; then
      if next_task_already_started "$NEXT_TASK_ID"; then
        log "next task already started elsewhere; no chained relaunch needed"
        exit 0
      fi

      effective_final_gpus="$(resolve_final_gpus)"
      log "task${NEXT_TASK_ID} next-seed0 gpu pool=${effective_final_gpus}"

      log "generating task${NEXT_TASK_ID} follow-up seed0 sweep from ${FINAL_CONFIG}"
      "$PYTHON_BIN" scripts/generate_puzzle4x4_followup_seed0.py \
        --source-config "$CONFIG_DIR/$FINAL_CONFIG" \
        --task "$NEXT_TASK_ID" \
        --config-dir "$CONFIG_DIR" \
        --gpus "$effective_final_gpus" | tee -a "$LOG"

      next_session="puzzle4x4_t${NEXT_TASK_ID}_seed0_follow"
      next_watch_session="p4s_t${NEXT_TASK_ID}_seed0_watch"
      next_prefix="$CONFIG_DIR/queue_task${NEXT_TASK_ID}_seed0_follow"
      next_launch_target="$next_prefix"
      next_queue_glob="queue_task${NEXT_TASK_ID}_seed0_follow_gpu*.yaml"
      if [ "$SEED0_DUAL_PACK" = "1" ]; then
        next_dual_prefix="queue_task${NEXT_TASK_ID}_seed0_follow_${DUAL_SPLIT_SUFFIX}"
        effective_max_windows_per_gpu="$(resolve_max_windows_per_gpu)"
        log "splitting task${NEXT_TASK_ID} seed0 follow-up queues for dual-pack prefix=${next_dual_prefix} max_windows_per_gpu=${effective_max_windows_per_gpu}"
        "$PYTHON_BIN" scripts/split_antmaze_queue_runs.py \
          --config-dir "$CONFIG_DIR" \
          --queue-glob "$next_queue_glob" \
          --out-prefix "$next_dual_prefix" \
          --max-files-per-gpu "$effective_max_windows_per_gpu" | tee -a "$LOG"
        next_launch_target="$CONFIG_DIR/${next_dual_prefix}_gpu*.yaml"
        next_queue_glob="${next_dual_prefix}_gpu*.yaml"
      fi
      if tmux has-session -t "=${next_session}" 2>/dev/null; then
        log "next seed0 session already exists: ${next_session}"
      else
        if [ "$SEED0_DUAL_PACK" = "1" ]; then
          log "launching task${NEXT_TASK_ID} seed0 follow-up session=${next_session} glob=${next_launch_target}"
        else
          log "launching task${NEXT_TASK_ID} seed0 follow-up session=${next_session}"
        fi
        launch_queue_set "$next_launch_target" "$next_session" "$SEED0_DUAL_PACK" "$effective_final_gpus" | tee -a "$LOG"
      fi

      if tmux has-session -t "=${next_watch_session}" 2>/dev/null; then
        log "next seed0 watcher already exists: ${next_watch_session}"
      else
        next_followup_threshold="$(baseline_threshold "$NEXT_TASK_ID")"
        next_extend_min_peak_value=""
        next_extend_min_final_value=""
        if [ -n "$next_followup_threshold" ]; then
          log "task${NEXT_TASK_ID} follow-up threshold=${next_followup_threshold}"
          next_extend_min_peak_value="$(scale_threshold "$next_followup_threshold" 0.85)"
          next_extend_min_final_value="$(scale_threshold "$next_followup_threshold" 0.75)"
          log "task${NEXT_TASK_ID} extend thresholds: peak>=${next_extend_min_peak_value}, final>=${next_extend_min_final_value}"
        fi
        log "starting task${NEXT_TASK_ID} seed0 watcher=${next_watch_session}"
        tmux new-session -d -s "$next_watch_session" \
          "cd '$ROOT' && TASK_ID='$NEXT_TASK_ID' SESSION='${next_session}' PATTERNS_RAW='P4S_T${NEXT_TASK_ID}_FOLLOW_*' QUEUE_GLOB='${next_queue_glob}' BASELINE_TASK='$NEXT_TASK_ID' FOLLOWUP_THRESHOLD='${next_followup_threshold}' FINAL_TAG='follow_peak' NEXT_TASK_ID='$((NEXT_TASK_ID + 1))' SEED0_DUAL_PACK='$SEED0_DUAL_PACK' FINAL_DUAL_PACK='$FINAL_DUAL_PACK' MAX_WINDOWS_PER_GPU='$MAX_WINDOWS_PER_GPU' DUAL_SPLIT_SUFFIX='$DUAL_SPLIT_SUFFIX' FINAL_GPUS='$FINAL_GPUS' FINAL_GPUS_EXPAND_SESSION='$FINAL_GPUS_EXPAND_SESSION' FINAL_GPUS_EXPANDED='$FINAL_GPUS_EXPANDED' EXTEND_NEAR_BEST_MARGIN='$EXTEND_NEAR_BEST_MARGIN' EXTEND_MIN_RISE='$EXTEND_MIN_RISE' EXTEND_MIN_PEAK_VALUE='${next_extend_min_peak_value}' EXTEND_MIN_FINAL_VALUE='${next_extend_min_final_value}' EXTEND_REQUIRE_MONOTONE_TAIL='$EXTEND_REQUIRE_MONOTONE_TAIL' PYTHON_BIN='$PYTHON_BIN' bash scripts/watch_puzzle_seed0_then_launch_final.sh" >>"$LOG" 2>&1
      fi
    else
      log "no next task configured; final summary complete"
    fi
    exit 0
  fi

  if ! any_final_session_active; then
    log "final tmux sessions ended before expected params_${FINAL_STEP}.pkl files appeared"
    exit 1
  fi

  sleep "$INTERVAL"
done
