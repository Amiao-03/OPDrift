#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:?set TASK_ID}"
FINAL_GROUP="${FINAL_GROUP:?set FINAL_GROUP}"
FINAL_CONFIG="${FINAL_CONFIG:?set FINAL_CONFIG}"
TARGET_VALUE="${TARGET_VALUE:?set TARGET_VALUE}"
CONFIG_DIR="${CONFIG_DIR:-configs/puzzle_4x4_100m_sparse_singletask}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
WATCH_SESSIONS_RAW="${WATCH_SESSIONS_RAW:-}"
BLOCK_SESSIONS_RAW="${BLOCK_SESSIONS_RAW:-}"
WAIT_FOR_SESSION_APPEAR="${WAIT_FOR_SESSION_APPEAR:-0}"
BASE_SEEDS="${BASE_SEEDS:-0-11}"
EXTRA_SEEDS="${EXTRA_SEEDS:-12-15}"
FINAL_STEP="${FINAL_STEP:-1000000}"
MIN_STEP="${MIN_STEP:-50000}"
TOP_K="${TOP_K:-8}"
FINAL_TAG="${FINAL_TAG:-follow_peak}"
GPUS="${GPUS:-0,1,2,3}"
DUAL_PACK="${DUAL_PACK:-1}"
MAX_WINDOWS_PER_GPU="${MAX_WINDOWS_PER_GPU:-2}"
MIN_PEAK_VALUE="${MIN_PEAK_VALUE:-}"
MIN_TOPK_MEAN="${MIN_TOPK_MEAN:-}"
INTERVAL="${INTERVAL:-300}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

seed_suffix="${EXTRA_SEEDS//,/_}"
seed_suffix="${seed_suffix//-/_}"
EXTRA_QUEUE_SUFFIX="${EXTRA_QUEUE_SUFFIX:-extra_seed${seed_suffix}}"
EXTRA_SESSION="${EXTRA_SESSION:-puzzle4x4_t${TASK_ID}_${FINAL_TAG}_${EXTRA_QUEUE_SUFFIX}}"
LOG="${LOG:-run_logs/queues/launchers/p4s_t${TASK_ID}_maybe_extra_${EXTRA_QUEUE_SUFFIX}.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/${FINAL_GROUP}_${EXTRA_QUEUE_SUFFIX}_decision.log}"

mkdir -p "$(dirname "$LOG")"
mkdir -p "$(dirname "$SUMMARY_LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

parse_sessions() {
  local raw="$1"
  read -r -a _sessions <<< "$raw"
}

any_watch_session_exists() {
  local _sessions=()
  parse_sessions "$WATCH_SESSIONS_RAW"
  local session_name
  for session_name in "${_sessions[@]}"; do
    if tmux has-session -t "=${session_name}" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

any_watch_session_active() {
  if [ -z "$WATCH_SESSIONS_RAW" ]; then
    return 1
  fi
  any_watch_session_exists
}

any_block_session_active() {
  if [ -z "$BLOCK_SESSIONS_RAW" ]; then
    return 1
  fi
  local _sessions=()
  parse_sessions "$BLOCK_SESSIONS_RAW"
  local session_name
  for session_name in "${_sessions[@]}"; do
    if tmux has-session -t "=${session_name}" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

seeds_complete() {
  local seed_spec="$1"
  "$PYTHON_BIN" - "$EXP_ROOT" "$FINAL_GROUP" "$seed_spec" "$FINAL_STEP" <<'PY'
import sys
from pathlib import Path

exp_root = Path(sys.argv[1])
group = sys.argv[2]
seed_spec = sys.argv[3]
final_step = int(sys.argv[4])
group_dir = exp_root / group

def parse_seeds(raw):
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

missing = []
for seed in parse_seeds(seed_spec):
    run_dirs = sorted(group_dir.glob(f"sd{seed:03d}_*"))
    run_dir = run_dirs[-1] if run_dirs else None
    if run_dir is None or not (run_dir / f"params_{final_step}.pkl").exists():
        missing.append(seed)

if missing:
    print("complete=0")
    print("missing=" + ",".join(str(seed) for seed in missing))
    raise SystemExit(1)
print("complete=1")
PY
}

decide_extra() {
  "$PYTHON_BIN" - \
    "$EXP_ROOT" \
    "$FINAL_GROUP" \
    "$TARGET_VALUE" \
    "$MIN_PEAK_VALUE" \
    "$MIN_TOPK_MEAN" \
    "$MIN_STEP" \
    "$FINAL_STEP" \
    "$TOP_K" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from summarize_offline_peaks import label, summarize_group

exp_root = Path(sys.argv[1])
group = sys.argv[2]
target = float(sys.argv[3])
min_peak_raw = sys.argv[4].strip()
min_topk_raw = sys.argv[5].strip()
min_step = int(sys.argv[6])
final_step = int(sys.argv[7])
top_k = int(sys.argv[8])

min_peak = float(min_peak_raw) if min_peak_raw else target * 0.75
min_topk = float(min_topk_raw) if min_topk_raw else target * 0.60
summary = summarize_group(exp_root / group, "evaluation/success", 100.0, min_step, final_step, top_k)
if summary is None:
    print("decision=skip_no_summary")
    raise SystemExit(2)

topk_stats = summary["topk_stats"]
topk_mean = topk_stats[0] if topk_stats else 0.0
peak = summary["peak"]
peak_value = peak[1] if peak else 0.0
peak_step = peak[0] if peak else 0

print(f"group={group}")
print(f"target={target:.1f}")
print(f"num_seeds={summary['num_seeds']}")
print(f"peak={peak_value:.1f}")
print(f"peak_step={label(peak_step)}")
print(f"top{top_k}_mean={topk_mean:.1f}")
print(f"min_peak_for_extra={min_peak:.1f}")
print(f"min_top{top_k}_mean_for_extra={min_topk:.1f}")

if topk_mean >= target:
    print("decision=skip_target_met")
    raise SystemExit(2)
if peak_value >= min_peak or topk_mean >= min_topk:
    print("decision=launch_extra")
    raise SystemExit(0)
print("decision=skip_not_promising")
raise SystemExit(2)
PY
}

log "watching task${TASK_ID} group=${FINAL_GROUP} base_seeds=${BASE_SEEDS} extra_seeds=${EXTRA_SEEDS} target=${TARGET_VALUE}"

if [ "$WAIT_FOR_SESSION_APPEAR" = "1" ] && [ -n "$WATCH_SESSIONS_RAW" ]; then
  while ! any_watch_session_exists && ! seeds_complete "$BASE_SEEDS" >>"$LOG" 2>&1; do
    log "waiting for watch session to appear: ${WATCH_SESSIONS_RAW}"
    sleep "$INTERVAL"
  done
fi

while any_watch_session_active; do
  log "base final session still active: ${WATCH_SESSIONS_RAW}"
  sleep "$INTERVAL"
done

until seeds_complete "$BASE_SEEDS" >>"$LOG" 2>&1; do
  log "base seeds are not complete yet; rechecking"
  sleep "$INTERVAL"
done

if seeds_complete "$EXTRA_SEEDS" >>"$LOG" 2>&1; then
  log "extra seeds already complete; no launch needed"
  exit 0
fi

set +e
decide_extra >"$SUMMARY_LOG" 2>&1
decision_status=$?
set -e
cat "$SUMMARY_LOG" | tee -a "$LOG"

if [ "$decision_status" -eq 2 ]; then
  log "not launching extra seeds"
  exit 0
fi
if [ "$decision_status" -ne 0 ]; then
  log "extra-seed decision failed with status=${decision_status}"
  exit "$decision_status"
fi

if tmux has-session -t "=${EXTRA_SESSION}" 2>/dev/null; then
  log "extra session already exists: ${EXTRA_SESSION}"
  exit 0
fi

while any_block_session_active; do
  log "extra decision passed, but block session is active: ${BLOCK_SESSIONS_RAW}; deferring launch"
  sleep "$INTERVAL"
done

log "generating extra seed queues session=${EXTRA_SESSION} gpus=${GPUS}"
"$PYTHON_BIN" scripts/generate_antmaze_final_16seed_queues.py \
  --task "$TASK_ID" \
  --tag "$FINAL_TAG" \
  --config "$FINAL_CONFIG" \
  --out-dir "$CONFIG_DIR" \
  --seeds "$EXTRA_SEEDS" \
  --queue-suffix "$EXTRA_QUEUE_SUFFIX" \
  --gpus "$GPUS" | tee -a "$LOG"

queue_prefix="queue_task${TASK_ID}_${FINAL_TAG}_${EXTRA_QUEUE_SUFFIX}"
launch_target="$CONFIG_DIR/${queue_prefix}"
if [ "$DUAL_PACK" = "1" ]; then
  dual_prefix="${queue_prefix}_dual"
  log "splitting extra queues prefix=${dual_prefix} max_windows_per_gpu=${MAX_WINDOWS_PER_GPU}"
  "$PYTHON_BIN" scripts/split_antmaze_queue_runs.py \
    --config-dir "$CONFIG_DIR" \
    --queue-glob "${queue_prefix}_gpu*.yaml" \
    --out-prefix "$dual_prefix" \
    --max-files-per-gpu "$MAX_WINDOWS_PER_GPU" | tee -a "$LOG"
  launch_target="$CONFIG_DIR/${dual_prefix}_gpu*.yaml"
fi

log "launching extra seeds target=${launch_target}"
ANTMAZE_FINAL_GPUS="$GPUS" OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  "$launch_target" "$EXTRA_SESSION" | tee -a "$LOG"
log "extra seed launch completed"
