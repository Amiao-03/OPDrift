#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:?set TASK_ID, e.g. 2}"
SESSION="${SESSION:-puzzle4x4_t${TASK_ID}_seed0_sweep}"
SEED0_EXTRA_SESSIONS_RAW="${SEED0_EXTRA_SESSIONS_RAW:-}"
CONFIG_DIR="${CONFIG_DIR:-configs/puzzle_4x4_100m_sparse_singletask}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
PATTERNS_RAW="${PATTERNS_RAW:-P4S_T${TASK_ID}_FOLLOW_*}"
QUEUE_GLOB="${QUEUE_GLOB:-queue_task${TASK_ID}_seed0_follow_gpu*.yaml}"
BASELINE_CSV="${BASELINE_CSV:-$CONFIG_DIR/qam_table2_baselines.csv}"
BASELINE_TASK="${BASELINE_TASK:-$TASK_ID}"
FINAL_STEP="${FINAL_STEP:-1000000}"
MAX_STEP="${MAX_STEP:-1500000}"
MIN_STEP="${MIN_STEP:-50000}"
FINAL_TAG="${FINAL_TAG:-follow_peak}"
FINAL_QUEUE_SUFFIX="${FINAL_QUEUE_SUFFIX:-12seed}"
FINAL_SEEDS="${FINAL_SEEDS:-0-11}"
FINAL_GPUS="${FINAL_GPUS:-0,1,2,3}"
FINAL_GPUS_EXPAND_SESSION="${FINAL_GPUS_EXPAND_SESSION:-}"
FINAL_GPUS_EXPANDED="${FINAL_GPUS_EXPANDED:-}"
FINAL_SESSION="${FINAL_SESSION:-puzzle4x4_t${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}}"
FINAL_DUAL_PACK="${FINAL_DUAL_PACK:-0}"
MAX_WINDOWS_PER_GPU="${MAX_WINDOWS_PER_GPU:-2}"
SEED0_DUAL_PACK="${SEED0_DUAL_PACK:-0}"
DUAL_SPLIT_SUFFIX="${DUAL_SPLIT_SUFFIX:-dual}"
EXTEND_TOP_N="${EXTEND_TOP_N:-1}"
EXTEND_QUEUE_PREFIX="${EXTEND_QUEUE_PREFIX:-queue_task${TASK_ID}_extend_seed0}"
EXTEND_SESSION="${EXTEND_SESSION:-puzzle4x4_t${TASK_ID}_seed0_extend}"
FOLLOWUP_THRESHOLD="${FOLLOWUP_THRESHOLD:-}"
FOLLOWUP_QUEUE_PREFIX="${FOLLOWUP_QUEUE_PREFIX:-queue_task${TASK_ID}_seed0_follow}"
FOLLOWUP_SESSION="${FOLLOWUP_SESSION:-puzzle4x4_t${TASK_ID}_seed0_follow}"
if [ -z "${FOLLOWUP_DONE+x}" ]; then
  if [[ "$SESSION" == "puzzle4x4_t${TASK_ID}_seed0_follow" ]] || [[ "$QUEUE_GLOB" == queue_task${TASK_ID}_seed0_follow* ]]; then
    FOLLOWUP_DONE=1
  else
    FOLLOWUP_DONE=0
  fi
fi
WIDE_THRESHOLD="${WIDE_THRESHOLD:-}"
WIDE_QUEUE_PREFIX="${WIDE_QUEUE_PREFIX:-}"
WIDE_SESSION="${WIDE_SESSION:-}"
WIDE_PATTERNS_RAW="${WIDE_PATTERNS_RAW:-}"
WIDE_QUEUE_GLOB="${WIDE_QUEUE_GLOB:-}"
WIDE_DONE="${WIDE_DONE:-0}"
WIDE2_THRESHOLD="${WIDE2_THRESHOLD:-}"
WIDE2_QUEUE_PREFIX="${WIDE2_QUEUE_PREFIX:-}"
WIDE2_SESSION="${WIDE2_SESSION:-}"
WIDE2_PATTERNS_RAW="${WIDE2_PATTERNS_RAW:-}"
WIDE2_QUEUE_GLOB="${WIDE2_QUEUE_GLOB:-}"
WIDE2_DONE="${WIDE2_DONE:-0}"
WIDE2_AFTER_WIDE="${WIDE2_AFTER_WIDE:-1}"
NEXT_TASK_ID="${NEXT_TASK_ID:-}"
STOP_AFTER_WINNER="${STOP_AFTER_WINNER:-0}"
INTERVAL="${INTERVAL:-600}"
LOG="${LOG:-run_logs/queues/launchers/p4s_t${TASK_ID}_seed0_then_final.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/p4s_t${TASK_ID}_seed0_peak_summary.log}"
DECISION_LOG="${DECISION_LOG:-run_logs/queues/launchers/p4s_t${TASK_ID}_seed0_extend_decision.log}"
EXTEND_NEAR_BEST_MARGIN="${EXTEND_NEAR_BEST_MARGIN:-}"
EXTEND_MIN_RISE="${EXTEND_MIN_RISE:-}"
EXTEND_MIN_PEAK_VALUE="${EXTEND_MIN_PEAK_VALUE:-}"
EXTEND_MIN_FINAL_VALUE="${EXTEND_MIN_FINAL_VALUE:-}"
EXTEND_REQUIRE_MONOTONE_TAIL="${EXTEND_REQUIRE_MONOTONE_TAIL:-0}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$LOG")"
mkdir -p "$(dirname "$SUMMARY_LOG")"

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"
}

if [ "$FOLLOWUP_DONE" = "1" ] && [[ "$QUEUE_GLOB" == queue_task${TASK_ID}_seed0_follow* ]]; then
  log "task${TASK_ID} is already running a follow-up seed0 sweep; recursive follow-up relaunch is disabled"
fi

launch_queue_set() {
  local launch_target="$1"
  local session_name="$2"
  local dual_pack="${3:-0}"
  if [ "$dual_pack" = "1" ]; then
    ANTMAZE_FINAL_GPUS="$FINAL_GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
      "$launch_target" "$session_name"
  else
    ANTMAZE_FINAL_GPUS="$FINAL_GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_final_16seed_tmux.sh \
      "$launch_target" "$session_name"
  fi
}

resolve_final_gpus() {
  if [ -n "$FINAL_GPUS_EXPAND_SESSION" ] && [ -n "$FINAL_GPUS_EXPANDED" ]; then
    if ! tmux has-session -t "$FINAL_GPUS_EXPAND_SESSION" 2>/dev/null; then
      echo "$FINAL_GPUS_EXPANDED"
      return 0
    fi
  fi
  echo "$FINAL_GPUS"
}

resolve_max_windows_per_gpu() {
  if [ -n "$FINAL_GPUS_EXPAND_SESSION" ] && tmux has-session -t "$FINAL_GPUS_EXPAND_SESSION" 2>/dev/null; then
    echo 1
    return 0
  fi
  echo "$MAX_WINDOWS_PER_GPU"
}

append_summary() {
  local pattern_args=()
  read -r -a pattern_args <<< "$PATTERNS_RAW"
  {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] seed0 peak summary"
    "$PYTHON_BIN" scripts/summarize_offline_peaks.py "${pattern_args[@]}" \
      --root "$EXP_ROOT" \
      --config-dir "$CONFIG_DIR" \
      --queue-glob "$QUEUE_GLOB" \
      --baseline-csv "$BASELINE_CSV" \
      --baseline-task "$BASELINE_TASK" \
      --final-step "$FINAL_STEP" \
      --min-step "$MIN_STEP" \
      --top-k 1 \
      --sort-key peak || true
    echo
  } >>"$SUMMARY_LOG"
}

watch_until_session_finishes() {
  local session_name="$1"
  log "watching session=${session_name}"
  while tmux has-session -t "$session_name" 2>/dev/null; do
    append_summary
    sleep "$INTERVAL"
  done
}

ensure_queue_runs_reached_target_for() {
  local queue_glob="$1"
  local target_step="$2"
  "$PYTHON_BIN" - "$CONFIG_DIR" "$queue_glob" "$EXP_ROOT" "$target_step" <<'PY'
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue

config_dir = Path(sys.argv[1])
queue_glob = sys.argv[2]
exp_root = Path(sys.argv[3])
fallback_step = int(sys.argv[4])


def latest_csv_step(path: Path) -> int:
    if not path.exists():
        return 0
    best = 0
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "step" not in (reader.fieldnames or []):
            return 0
        for row in reader:
            try:
                best = max(best, int(float(row["step"])))
            except (TypeError, ValueError):
                continue
    return best


def latest_run_dir(run_dirs):
    if not run_dirs:
        return None
    return sorted(run_dirs)[-1]


issues = []
queue_paths = sorted(config_dir.glob(queue_glob))
if not queue_paths:
    issues.append(f"no queue files matched {queue_glob} under {config_dir}")

for queue_path in queue_paths:
    queue = load_queue(queue_path)
    for run in queue.get("runs", []):
        config_name = str(run["config"])
        config_path = (queue_path.parent / config_name).resolve()
        cfg = load_simple_yaml(config_path)
        run_group = str(cfg.get("run_group", "")).strip()
        seed = int(run.get("seed", cfg.get("default_seed", 0)))
        target_step = int(cfg.get("offline_steps", fallback_step))
        if not run_group:
            issues.append(f"{queue_path.name}:{config_name}: missing run_group")
            continue
        run_dirs = sorted((exp_root / run_group).glob(f"sd{seed:03d}_*"))
        if not run_dirs:
            issues.append(f"{run_group}: seed={seed} has no run directory")
            continue
        run_dir = latest_run_dir(run_dirs)
        latest_eval = latest_csv_step(run_dir / "eval.csv")
        latest_train = latest_csv_step(run_dir / "train.csv")
        if not (run_dir / f"params_{target_step}.pkl").exists():
            issues.append(
                f"{run_group}: seed={seed} missing params_{target_step}.pkl "
                f"in latest_run={run_dir.name} "
                f"(latest_eval={latest_eval}, latest_train={latest_train})"
            )

if issues:
    print("queue_status=incomplete")
    for issue in issues:
        print(f"issue={issue}")
    raise SystemExit(1)

print("queue_status=complete")
PY
}

ensure_queue_runs_reached_target() {
  ensure_queue_runs_reached_target_for "$QUEUE_GLOB" "$FINAL_STEP"
}

watch_seed0_extra_sessions_if_needed() {
  if [ -z "$SEED0_EXTRA_SESSIONS_RAW" ]; then
    return 0
  fi

  local sessions=()
  read -r -a sessions <<< "$SEED0_EXTRA_SESSIONS_RAW"
  local session_name
  for session_name in "${sessions[@]}"; do
    if [ -z "$session_name" ]; then
      continue
    fi
    log "waiting for seed0 extra session=${session_name} to finish or queue to become complete"
    while true; do
      if tmux has-session -t "$session_name" 2>/dev/null; then
        watch_until_session_finishes "$session_name"
        break
      fi
      if ensure_queue_runs_reached_target >>"$LOG" 2>&1; then
        log "seed0 queues are complete while waiting for extra sessions"
        return 0
      fi
      sleep "$INTERVAL"
    done
  done
}

select_winner() {
  local pattern_args=()
  read -r -a pattern_args <<< "$PATTERNS_RAW"
  "$PYTHON_BIN" scripts/select_offline_peak_winner.py "${pattern_args[@]}" \
    --root "$EXP_ROOT" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$QUEUE_GLOB" \
    --final-step "$FINAL_STEP" \
    --min-step "$MIN_STEP" \
    --sort-key peak
}

select_final_config() {
  local pattern_args=()
  read -r -a pattern_args <<< "$PATTERNS_RAW"
  "$PYTHON_BIN" scripts/select_offline_peak_winner.py "${pattern_args[@]}" \
    --root "$EXP_ROOT" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$QUEUE_GLOB" \
    --final-step "$FINAL_STEP" \
    --min-step "$MIN_STEP" \
    --sort-key peak \
    --task "$TASK_ID" \
    --write-final-config \
    --final-tag "$FINAL_TAG"
}

maybe_extend() {
  local pattern_args=()
  read -r -a pattern_args <<< "$PATTERNS_RAW"
  local extra_args=()
  if [ -n "$EXTEND_NEAR_BEST_MARGIN" ]; then
    extra_args+=(--near-best-margin "$EXTEND_NEAR_BEST_MARGIN")
  fi
  if [ -n "$EXTEND_MIN_RISE" ]; then
    extra_args+=(--min-rise "$EXTEND_MIN_RISE")
  fi
  if [ -n "$EXTEND_MIN_PEAK_VALUE" ]; then
    extra_args+=(--min-peak-value "$EXTEND_MIN_PEAK_VALUE")
  fi
  if [ -n "$EXTEND_MIN_FINAL_VALUE" ]; then
    extra_args+=(--min-final-value "$EXTEND_MIN_FINAL_VALUE")
  fi
  if [ "$EXTEND_REQUIRE_MONOTONE_TAIL" = "1" ]; then
    extra_args+=(--require-monotone-tail)
  fi
  "$PYTHON_BIN" scripts/decide_offline_peak_extension.py "${pattern_args[@]}" \
    --root "$EXP_ROOT" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$QUEUE_GLOB" \
    --final-step "$FINAL_STEP" \
    --min-step 2 \
    "${extra_args[@]}" >"$DECISION_LOG"
  cat "$DECISION_LOG" >>"$LOG"
  local decision
  decision=$(awk -F= '$1=="decision" {print $2}' "$DECISION_LOG" | tail -1)
  if [ "$decision" != "extend" ]; then
    log "task${TASK_ID} seed0 sweep will not extend; decision=${decision}"
    return 2
  fi

  log "task${TASK_ID} shows late-stage rise; generating ${EXTEND_TOP_N} resume extensions to ${MAX_STEP}"
  "$PYTHON_BIN" scripts/generate_puzzle4x4_seed0_extension.py \
    --task "$TASK_ID" \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "$QUEUE_GLOB" \
    --final-step "$FINAL_STEP" \
    --max-step "$MAX_STEP" \
    --top-n "$EXTEND_TOP_N" \
    --queue-prefix "$EXTEND_QUEUE_PREFIX" \
    --gpus "$FINAL_GPUS" | tee -a "$LOG"

  if tmux has-session -t "$EXTEND_SESSION" 2>/dev/null; then
    log "extension session already exists: ${EXTEND_SESSION}"
  else
    ANTMAZE_FINAL_GPUS="$FINAL_GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_final_16seed_tmux.sh \
      "$CONFIG_DIR/${EXTEND_QUEUE_PREFIX}" "$EXTEND_SESSION" | tee -a "$LOG"
  fi

  SESSION="$EXTEND_SESSION"
  PATTERNS_RAW="$PATTERNS_RAW P4S_T${TASK_ID}_EXT_*"
  QUEUE_GLOB="${EXTEND_QUEUE_PREFIX}_gpu*.yaml"
  FINAL_STEP="$MAX_STEP"
  watch_until_session_finishes "$SESSION"
  ensure_queue_runs_reached_target
  return 0
}

watch_until_session_finishes "$SESSION"
watch_seed0_extra_sessions_if_needed
if ! ensure_queue_runs_reached_target | tee -a "$LOG"; then
  log "task${TASK_ID} seed0 sweep ended without all target checkpoints; aborting chained launch"
  exit 1
fi
log "task${TASK_ID} seed0 sweep finished; checking whether extension is needed"
extend_status=0
maybe_extend || extend_status=$?
if [ "$extend_status" -ne 0 ] && [ "$extend_status" -ne 2 ]; then
  log "task${TASK_ID} extension stage failed"
  exit "$extend_status"
fi

winner_output=$(select_winner)
echo "$winner_output" | tee -a "$LOG"
winner_config=$(echo "$winner_output" | awk -F= '/^winner_config=/{print $2}')
winner_peak_value=$(echo "$winner_output" | awk -F= '/^winner_peak_value=/{print $2}')

if [ -n "$WIDE_THRESHOLD" ] && [ "$WIDE_DONE" != "1" ] && [ -n "$WIDE_QUEUE_PREFIX" ] && [ -n "$WIDE_SESSION" ] && [ -n "$WIDE_PATTERNS_RAW" ] && [ -n "$WIDE_QUEUE_GLOB" ] && [ -n "$winner_config" ] && [ -n "$winner_peak_value" ]; then
  if awk -v cur="$winner_peak_value" -v thr="$WIDE_THRESHOLD" 'BEGIN { exit !(cur + 0 < thr + 0) }'; then
    log "task${TASK_ID} winner peak ${winner_peak_value} is below wide-sweep threshold ${WIDE_THRESHOLD}; launching broader seed0 sweep"
    SESSION="$WIDE_SESSION"
    PATTERNS_RAW="$PATTERNS_RAW $WIDE_PATTERNS_RAW"
    QUEUE_GLOB="${WIDE_QUEUE_GLOB}"
    WIDE_DONE=1
    if ensure_queue_runs_reached_target_for "$WIDE_QUEUE_GLOB" "$FINAL_STEP" >>"$LOG" 2>&1; then
      log "task${TASK_ID} wide seed0 sweep queue is already complete; reusing existing results"
    else
      if tmux has-session -t "$WIDE_SESSION" 2>/dev/null; then
        log "wide sweep session already exists: ${WIDE_SESSION}"
      else
        ANTMAZE_FINAL_GPUS="$FINAL_GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_final_16seed_tmux.sh \
          "$CONFIG_DIR/${WIDE_QUEUE_PREFIX}" "$WIDE_SESSION" | tee -a "$LOG"
      fi

      watch_until_session_finishes "$SESSION"
      if ! ensure_queue_runs_reached_target | tee -a "$LOG"; then
        log "task${TASK_ID} wide seed0 sweep ended without all target checkpoints; aborting chained launch"
        exit 1
      fi
    fi
    log "task${TASK_ID} wide seed0 sweep finished; checking whether extension is needed"
    extend_status=0
    maybe_extend || extend_status=$?
    if [ "$extend_status" -ne 0 ] && [ "$extend_status" -ne 2 ]; then
      log "task${TASK_ID} extension stage failed after wide sweep"
      exit "$extend_status"
    fi

    winner_output=$(select_winner)
    echo "$winner_output" | tee -a "$LOG"
    winner_config=$(echo "$winner_output" | awk -F= '/^winner_config=/{print $2}')
    winner_peak_value=$(echo "$winner_output" | awk -F= '/^winner_peak_value=/{print $2}')
  fi
fi

if [ -n "$WIDE2_THRESHOLD" ] && [ "$WIDE2_DONE" != "1" ] && [ -n "$WIDE2_QUEUE_PREFIX" ] && [ -n "$WIDE2_SESSION" ] && [ -n "$WIDE2_PATTERNS_RAW" ] && [ -n "$WIDE2_QUEUE_GLOB" ] && [ -n "$winner_config" ] && [ -n "$winner_peak_value" ]; then
  if [ "$WIDE2_AFTER_WIDE" != "1" ] || [ "$WIDE_DONE" = "1" ]; then
    if awk -v cur="$winner_peak_value" -v thr="$WIDE2_THRESHOLD" 'BEGIN { exit !(cur + 0 < thr + 0) }'; then
      log "task${TASK_ID} winner peak ${winner_peak_value} is below aggressive-sweep threshold ${WIDE2_THRESHOLD}; launching aggressive seed0 sweep"

      SESSION="$WIDE2_SESSION"
      PATTERNS_RAW="$PATTERNS_RAW $WIDE2_PATTERNS_RAW"
      QUEUE_GLOB="${WIDE2_QUEUE_GLOB}"
      WIDE2_DONE=1

      if ensure_queue_runs_reached_target_for "$WIDE2_QUEUE_GLOB" "$FINAL_STEP" >>"$LOG" 2>&1; then
        log "task${TASK_ID} aggressive sweep queue is already complete; reusing existing results"
      else
        if tmux has-session -t "$WIDE2_SESSION" 2>/dev/null; then
          log "aggressive sweep session already exists: ${WIDE2_SESSION}"
        else
          ANTMAZE_FINAL_GPUS="$FINAL_GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_final_16seed_tmux.sh \
            "$CONFIG_DIR/${WIDE2_QUEUE_PREFIX}" "$WIDE2_SESSION" | tee -a "$LOG"
        fi

        watch_until_session_finishes "$SESSION"
        if ! ensure_queue_runs_reached_target | tee -a "$LOG"; then
          log "task${TASK_ID} aggressive seed0 sweep ended without all target checkpoints; aborting chained launch"
          exit 1
        fi
      fi
      log "task${TASK_ID} aggressive seed0 sweep finished; checking whether extension is needed"
      extend_status=0
      maybe_extend || extend_status=$?
      if [ "$extend_status" -ne 0 ] && [ "$extend_status" -ne 2 ]; then
        log "task${TASK_ID} extension stage failed after aggressive sweep"
        exit "$extend_status"
      fi

      winner_output=$(select_winner)
      echo "$winner_output" | tee -a "$LOG"
      winner_config=$(echo "$winner_output" | awk -F= '/^winner_config=/{print $2}')
      winner_peak_value=$(echo "$winner_output" | awk -F= '/^winner_peak_value=/{print $2}')
    fi
  fi
fi

if [ -n "$FOLLOWUP_THRESHOLD" ] && [ "$FOLLOWUP_DONE" != "1" ] && [ -n "$winner_config" ] && [ -n "$winner_peak_value" ]; then
  if awk -v cur="$winner_peak_value" -v thr="$FOLLOWUP_THRESHOLD" 'BEGIN { exit !(cur + 0 < thr + 0) }'; then
    log "task${TASK_ID} winner peak ${winner_peak_value} is below follow-up threshold ${FOLLOWUP_THRESHOLD}; launching narrow follow-up seed0 sweep"
    "$PYTHON_BIN" scripts/generate_puzzle4x4_followup_seed0.py \
      --source-config "$CONFIG_DIR/$winner_config" \
      --task "$TASK_ID" \
      --config-dir "$CONFIG_DIR" \
      --gpus "$FINAL_GPUS" | tee -a "$LOG"

    SESSION="$FOLLOWUP_SESSION"
    PATTERNS_RAW="$PATTERNS_RAW P4S_T${TASK_ID}_FOLLOW_*"
    followup_launch_target="$CONFIG_DIR/${FOLLOWUP_QUEUE_PREFIX}"
    QUEUE_GLOB="${FOLLOWUP_QUEUE_PREFIX}_gpu*.yaml"
    if [ "$SEED0_DUAL_PACK" = "1" ]; then
      followup_dual_prefix="${FOLLOWUP_QUEUE_PREFIX}_${DUAL_SPLIT_SUFFIX}"
      effective_max_windows_per_gpu="$(resolve_max_windows_per_gpu)"
      log "splitting task${TASK_ID} follow-up seed0 queues for dual-pack prefix=${followup_dual_prefix} max_windows_per_gpu=${effective_max_windows_per_gpu}"
      "$PYTHON_BIN" scripts/split_antmaze_queue_runs.py \
        --config-dir "$CONFIG_DIR" \
        --queue-glob "${FOLLOWUP_QUEUE_PREFIX}_gpu*.yaml" \
        --out-prefix "$followup_dual_prefix" \
        --max-files-per-gpu "$effective_max_windows_per_gpu" | tee -a "$LOG"
      followup_launch_target="$CONFIG_DIR/${followup_dual_prefix}_gpu*.yaml"
      QUEUE_GLOB="${followup_dual_prefix}_gpu*.yaml"
    fi
    FOLLOWUP_DONE=1
    if ensure_queue_runs_reached_target_for "$QUEUE_GLOB" "$FINAL_STEP" >>"$LOG" 2>&1; then
      log "task${TASK_ID} follow-up sweep queue is already complete; reusing existing results"
    else
      if tmux has-session -t "$FOLLOWUP_SESSION" 2>/dev/null; then
        log "follow-up session already exists: ${FOLLOWUP_SESSION}"
      else
        if [ "$SEED0_DUAL_PACK" = "1" ]; then
          log "launching task${TASK_ID} follow-up seed0 session=${FOLLOWUP_SESSION} glob=${followup_launch_target}"
          launch_queue_set "$followup_launch_target" "$FOLLOWUP_SESSION" "$SEED0_DUAL_PACK" | tee -a "$LOG"
        else
          ANTMAZE_FINAL_GPUS="$FINAL_GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_final_16seed_tmux.sh \
            "$CONFIG_DIR/${FOLLOWUP_QUEUE_PREFIX}" "$FOLLOWUP_SESSION" | tee -a "$LOG"
        fi
      fi

      watch_until_session_finishes "$SESSION"
      if ! ensure_queue_runs_reached_target | tee -a "$LOG"; then
        log "task${TASK_ID} follow-up sweep ended without all target checkpoints; aborting chained launch"
        exit 1
      fi
    fi
    log "task${TASK_ID} follow-up seed0 sweep finished; checking whether extension is needed"
    extend_status=0
    maybe_extend || extend_status=$?
    if [ "$extend_status" -ne 0 ] && [ "$extend_status" -ne 2 ]; then
      log "task${TASK_ID} extension stage failed after follow-up"
      exit "$extend_status"
    fi
  fi
fi

if [ "$STOP_AFTER_WINNER" = "1" ]; then
  log "task${TASK_ID} stopping after winner selection by request; no final seed launch"
  exit 0
fi

log "selecting final winner config for task${TASK_ID}"
winner_output=$(select_final_config)
echo "$winner_output" | tee -a "$LOG"

final_group=$(echo "$winner_output" | awk -F= '/^final_group=/{print $2}')
final_config=$(echo "$winner_output" | awk -F= '/^final_config=/{print $2}')
if [ -z "$final_group" ] || [ -z "$final_config" ]; then
  log "failed to resolve final_group/final_config"
  exit 1
fi

effective_final_gpus="$(resolve_final_gpus)"
if [ "$effective_final_gpus" != "$FINAL_GPUS" ]; then
  log "expanding final GPU pool from ${FINAL_GPUS} to ${effective_final_gpus} because session ${FINAL_GPUS_EXPAND_SESSION} is no longer active"
  FINAL_GPUS="$effective_final_gpus"
fi

log "generating final seed queues from ${final_config}"
"$PYTHON_BIN" scripts/generate_antmaze_final_16seed_queues.py \
  --task "$TASK_ID" \
  --tag "$FINAL_TAG" \
  --config "$final_config" \
  --out-dir "$CONFIG_DIR" \
  --seeds "$FINAL_SEEDS" \
  --queue-suffix "$FINAL_QUEUE_SUFFIX" \
  --gpus "$FINAL_GPUS" | tee -a "$LOG"

final_prefix="$CONFIG_DIR/queue_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}"
final_launch_target="$final_prefix"
if [ "$FINAL_DUAL_PACK" = "1" ]; then
  final_dual_prefix="queue_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_${DUAL_SPLIT_SUFFIX}"
  effective_max_windows_per_gpu="$(resolve_max_windows_per_gpu)"
  log "splitting final seed queues for dual-pack prefix=${final_dual_prefix} max_windows_per_gpu=${effective_max_windows_per_gpu}"
  "$PYTHON_BIN" scripts/split_antmaze_queue_runs.py \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "queue_task${TASK_ID}_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}_gpu*.yaml" \
    --out-prefix "$final_dual_prefix" \
    --max-files-per-gpu "$effective_max_windows_per_gpu" | tee -a "$LOG"
  final_launch_target="$CONFIG_DIR/${final_dual_prefix}_gpu*.yaml"
fi
if tmux has-session -t "$FINAL_SESSION" 2>/dev/null; then
  log "final session already exists: ${FINAL_SESSION}"
else
  if [ "$FINAL_DUAL_PACK" = "1" ]; then
    log "launching final session=${FINAL_SESSION} glob=${final_launch_target}"
  else
    log "launching final session=${FINAL_SESSION} prefix=${final_prefix}"
  fi
  launch_queue_set "$final_launch_target" "$FINAL_SESSION" "$FINAL_DUAL_PACK" | tee -a "$LOG"
fi

final_watch_session="p4s_t${TASK_ID}_final_watch"
if tmux has-session -t "$final_watch_session" 2>/dev/null; then
  log "final watcher already exists: ${final_watch_session}"
else
  log "starting final watcher session=${final_watch_session}"
  tmux new-session -d -s "$final_watch_session" \
    "cd '$ROOT' && TASK_ID='$TASK_ID' CONFIG_DIR='$CONFIG_DIR' FINAL_GROUP='$final_group' FINAL_SESSION='$FINAL_SESSION' FINAL_CONFIG='$final_config' FINAL_STEP='$FINAL_STEP' FINAL_SEEDS='$FINAL_SEEDS' TOP_K=8 FINAL_GPUS='$FINAL_GPUS' FINAL_GPUS_EXPAND_SESSION='$FINAL_GPUS_EXPAND_SESSION' FINAL_GPUS_EXPANDED='$FINAL_GPUS_EXPANDED' FINAL_DUAL_PACK='$FINAL_DUAL_PACK' MAX_WINDOWS_PER_GPU='$MAX_WINDOWS_PER_GPU' NEXT_TASK_ID='$NEXT_TASK_ID' SEED0_DUAL_PACK='$SEED0_DUAL_PACK' DUAL_SPLIT_SUFFIX='$DUAL_SPLIT_SUFFIX' PYTHON_BIN='$PYTHON_BIN' bash scripts/watch_puzzle_final_then_launch_next.sh" >>"$LOG" 2>&1
fi

log "task${TASK_ID} final launch complete"
