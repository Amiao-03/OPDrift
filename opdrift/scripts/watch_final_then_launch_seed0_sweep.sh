#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

FINAL_GROUP="${FINAL_GROUP:?set FINAL_GROUP, e.g. ANTL_T3_FINAL_D8_BD010_1P5M}"
FINAL_SESSION="${FINAL_SESSION:?set FINAL_SESSION, e.g. opdrift_t3_final_d8_16seed}"
FINAL_SEEDS="${FINAL_SEEDS:-0-7}"
FINAL_TASK_ID="${FINAL_TASK_ID:-}"
FINAL_TAG="${FINAL_TAG:-}"
FINAL_CONFIG="${FINAL_CONFIG:-}"
FINAL_STEP="${FINAL_STEP:-}"
NEXT_LAUNCH_SCRIPT="${NEXT_LAUNCH_SCRIPT:-}"
NEXT_SESSION="${NEXT_SESSION:-}"
NEXT_WATCH_TASK="${NEXT_WATCH_TASK:-}"
NEXT_WATCH_SESSION="${NEXT_WATCH_SESSION:-}"
INTERVAL="${INTERVAL:-60}"
LOG="${LOG:-run_logs/queues/launchers/watch_final_then_launch_seed0_sweep.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/${FINAL_GROUP}_summary.log}"
FIRST_BATCH_MIN_FINAL="${FIRST_BATCH_MIN_FINAL:-94.0}"
FIRST_BATCH_MIN_WINDOW3="${FIRST_BATCH_MIN_WINDOW3:-95.0}"
FIRST_BATCH_MIN_CHECKPOINT="${FIRST_BATCH_MIN_CHECKPOINT:-96.0}"
FIRST_BATCH_MIN_FINAL_FLOOR="${FIRST_BATCH_MIN_FINAL_FLOOR:-90.0}"
if [ "${SUPPLEMENT_SEEDS+x}" != "x" ]; then
  SUPPLEMENT_SEEDS="8-15"
fi
TOPK="${TOPK:-}"
if [ -z "$TOPK" ]; then
  if [ "$FINAL_TASK_ID" = "5" ]; then
    TOPK=4
  else
    TOPK=8
  fi
fi
if [ "$FINAL_TASK_ID" = "5" ] && [ -z "${TASK5_ALLOW_SUPPLEMENT:-}" ]; then
  SUPPLEMENT_SEEDS=""
fi

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

if [ -z "$FINAL_STEP" ] && [ -n "$FINAL_CONFIG" ]; then
  FINAL_STEP=$(/root/miniconda3/envs/fql/bin/python - "$FINAL_CONFIG" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from launch_antmaze_yaml import load_simple_yaml

config = Path(sys.argv[1])
if not config.exists():
    config = Path("configs/antmaze_large_multitask") / sys.argv[1]
cfg = load_simple_yaml(config)
print(int(cfg.get("offline_steps", 1_500_000)))
PY
)
fi
FINAL_STEP="${FINAL_STEP:-1500000}"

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

final_complete() {
  /root/miniconda3/envs/fql/bin/python - "$FINAL_GROUP" "$FINAL_SEEDS" "$FINAL_STEP" <<'PY'
import sys
from pathlib import Path

group = sys.argv[1]
seed_spec = sys.argv[2]
final_step = int(sys.argv[3])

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

expected = parse_seeds(seed_spec)
base = Path("offline_o2o/exp/fql") / group
complete = []
for seed in expected:
    ok = False
    for run_dir in sorted(base.glob(f"sd{seed:03d}_*")):
        if (run_dir / f"params_{final_step}.pkl").exists():
            ok = True
    if ok:
        complete.append(seed)
missing = [seed for seed in expected if seed not in complete]
print(f"expected={expected} complete={complete} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

launch_supplement() {
  if [ -z "$FINAL_TASK_ID" ] || [ -z "$FINAL_TAG" ] || [ -z "$FINAL_CONFIG" ]; then
    log "cannot launch supplement seeds=${SUPPLEMENT_SEEDS}: FINAL_TASK_ID/FINAL_TAG/FINAL_CONFIG not set"
    return 1
  fi
  local supplement_suffix
  supplement_suffix=$(seed_suffix "$SUPPLEMENT_SEEDS")
  local supplement_session="${FINAL_SUPPLEMENT_SESSION:-${FINAL_SESSION}_${supplement_suffix}}"
  local supplement_gpus="${ANTMAZE_SUPPLEMENT_GPUS:-${ANTMAZE_FINAL_GPUS:-0,1,2,3,4,5,6,7}}"
  log "cleaning checkpoints before supplement seeds=${SUPPLEMENT_SEEDS}"
  /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
  log "generating supplement queues seeds=${SUPPLEMENT_SEEDS} suffix=${supplement_suffix} gpus=${supplement_gpus}"
  ANTMAZE_FINAL_GPUS="$supplement_gpus" /root/miniconda3/envs/fql/bin/python scripts/generate_antmaze_final_16seed_queues.py --task "$FINAL_TASK_ID" --tag "$FINAL_TAG" --config "$FINAL_CONFIG" --seeds "$SUPPLEMENT_SEEDS" --queue-suffix "$supplement_suffix" >>"$LOG" 2>&1
  log "launching supplement final session=${supplement_session}"
  ANTMAZE_FINAL_GPUS="$supplement_gpus" bash scripts/launch_antmaze_final_16seed_tmux.sh "configs/antmaze_large_multitask/queue_task${FINAL_TASK_ID}_${FINAL_TAG}_${supplement_suffix}" "$supplement_session" >>"$LOG" 2>&1
  FINAL_SESSION="$supplement_session"
  FINAL_SEEDS="${FINAL_SEEDS},${SUPPLEMENT_SEEDS}"
  SUPPLEMENT_SEEDS=""
  SUMMARY_LOG="run_logs/queues/launchers/task${FINAL_TASK_ID}_${FINAL_TAG}_16seed_summary.log"
}

first_batch_good() {
  /root/miniconda3/envs/fql/bin/python scripts/decide_antmaze_first_batch.py "$FINAL_GROUP" \
    --seeds "$FINAL_SEEDS" \
    --final-step "$FINAL_STEP" \
    --min-final "$FIRST_BATCH_MIN_FINAL" \
    --min-window3 "$FIRST_BATCH_MIN_WINDOW3" \
    --min-checkpoint "$FIRST_BATCH_MIN_CHECKPOINT" \
    --min-final-floor "$FIRST_BATCH_MIN_FINAL_FLOOR"
}

log "watcher started final_group=${FINAL_GROUP} final_session=${FINAL_SESSION} final_seeds=${FINAL_SEEDS} final_step=${FINAL_STEP} topk=${TOPK} supplement=${SUPPLEMENT_SEEDS:-none} next_session=${NEXT_SESSION:-none}"

while true; do
  if final_complete >>"$LOG" 2>&1; then
    log "final seeds complete seeds=${FINAL_SEEDS}; summarizing ${FINAL_GROUP}"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_large_1p5m.py --final-step "$FINAL_STEP" --best8 "$TOPK" "$FINAL_GROUP" >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"

    if [ -n "$SUPPLEMENT_SEEDS" ] && [ "$FINAL_SEEDS" != "0-15" ]; then
      if first_batch_good >>"$LOG" 2>&1; then
        log "first seed batch is strong enough; skipping supplement seeds=${SUPPLEMENT_SEEDS}"
        SUPPLEMENT_SEEDS=""
      else
        log "first seed batch is not strong enough; launching supplement seeds=${SUPPLEMENT_SEEDS}"
        launch_supplement
        sleep "$INTERVAL"
        continue
      fi
    fi

    log "cleaning checkpoints before next seed0 sweep"
    /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
    if [ -n "$NEXT_LAUNCH_SCRIPT" ]; then
      log "launching next seed0 sweep: ${NEXT_LAUNCH_SCRIPT} ${NEXT_SESSION}"
      bash "$NEXT_LAUNCH_SCRIPT" "$NEXT_SESSION" >>"$LOG" 2>&1
      if [ -n "$NEXT_WATCH_TASK" ]; then
        WATCH_SESSION="${NEXT_WATCH_SESSION:-opdrift_auto_t${NEXT_WATCH_TASK}_seed0_to_final}"
        if tmux has-session -t "$WATCH_SESSION" 2>/dev/null; then
          log "next seed0-to-final watcher already exists: ${WATCH_SESSION}"
        else
          log "starting next seed0-to-final watcher: task${NEXT_WATCH_TASK}"
          tmux new-session -d -s "$WATCH_SESSION" \
            "cd '$ROOT' && TASK_ID='$NEXT_WATCH_TASK' SWEEP_SESSION='$NEXT_SESSION' bash scripts/watch_seed0_sweep_then_launch_final.sh" >>"$LOG" 2>&1
        fi
      fi
      log "next seed0 sweep launch command finished"
    else
      log "no next seed0 sweep configured; final summary complete"
    fi
    exit 0
  fi

  if ! tmux has-session -t "$FINAL_SESSION" 2>/dev/null; then
    log "final tmux session ended before expected seeds completed; final_seeds=${FINAL_SEEDS}; not launching next sweep"
    exit 1
  fi

  sleep "$INTERVAL"
done
