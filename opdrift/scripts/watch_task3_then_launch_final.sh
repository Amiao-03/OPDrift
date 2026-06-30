#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK3_SESSION="${TASK3_SESSION:-opdrift_t3_seed0_sweep}"
FINAL_SESSION="${FINAL_SESSION:-opdrift_t3_final_d8_16seed}"
FREEZE_GROUP="${FREEZE_GROUP:-ANTL_T3_D8_BD010_1P5M}"
FINAL_CONFIG="${FINAL_CONFIG:-task3_final_d8_bd010_1p5m.yaml}"
FINAL_TAG="${FINAL_TAG:-final_d8}"
INTERVAL="${INTERVAL:-60}"
LOG="${LOG:-run_logs/queues/launchers/watch_task3_then_launch_final.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/task3_seed0_final_decision_summary.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

seed0_sweep_complete() {
  /root/miniconda3/envs/fql/bin/python - <<'PY'
from pathlib import Path

groups = [
    "ANTL_T3_BD008_1P5M",
    "ANTL_T3_BD012_1P5M",
    "ANTL_T3_BD015_1P5M",
    "ANTL_T3_D12_BD010_1P5M",
    "ANTL_T3_DELAY100_BD010_1P5M",
    "ANTL_T3_N008_BD010_1P5M",
    "ANTL_T3_N012_BD010_1P5M",
    "ANTL_T3_Q075_BD010_1P5M",
    "ANTL_T3_P2_D7_BD010_1P5M",
    "ANTL_T3_P2_D9_BD010_1P5M",
    "ANTL_T3_P2_D8_BD008_1P5M",
    "ANTL_T3_P2_D8_BD012_1P5M",
    "ANTL_T3_P2_D8_N008_BD010_1P5M",
    "ANTL_T3_P2_D8_Q090_BD010_1P5M",
    "ANTL_T3_DRIFT004_BD010_1P5M",
    "ANTL_T3_DRIFT006_BD010_1P5M",
    "ANTL_T3_REF015_BD010_1P5M",
]
base = Path("offline_o2o/exp/fql")
missing = []
for group in groups:
    ok = False
    for run_dir in sorted((base / group).glob("sd000_*")):
        if (run_dir / "params_1500000.pkl").exists():
            ok = True
    if not ok:
        missing.append(group)
print(f"complete={len(groups) - len(missing)}/{len(groups)} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

log "watcher started task3_session=${TASK3_SESSION} freeze_group=${FREEZE_GROUP} final_session=${FINAL_SESSION}"

while true; do
  if seed0_sweep_complete >>"$LOG" 2>&1; then
    log "task3 seed0 sweep complete; summarizing full checkpoint windows"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_seed0_windows.py 'ANTL_T3*_1P5M' >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"
    TOP_VARIANT=$(awk 'NR==2 {print $2}' "$SUMMARY_LOG")
    log "top_variant=${TOP_VARIANT}"

    if [ "$TOP_VARIANT" != "$FREEZE_GROUP" ]; then
      log "top variant is not ${FREEZE_GROUP}; not launching final automatically"
      exit 0
    fi

    log "confirmed ${FREEZE_GROUP} still leads; cleaning checkpoints before final"
    /root/miniconda3/envs/fql/bin/python scripts/cleanup_checkpoints.py --root offline_o2o/exp/fql --execute >>"$LOG" 2>&1
    log "generating task3 final 16-seed queues"
    /root/miniconda3/envs/fql/bin/python scripts/generate_antmaze_final_16seed_queues.py --task 3 --tag "$FINAL_TAG" --config "$FINAL_CONFIG" >>"$LOG" 2>&1
    log "launching task3 final 16-seed session"
    bash scripts/launch_antmaze_final_16seed_tmux.sh "configs/antmaze_large_multitask/queue_task3_${FINAL_TAG}_16seed" "$FINAL_SESSION" >>"$LOG" 2>&1
    log "starting watcher to launch task4 after task3 final completes"
    tmux new-session -d -s opdrift_auto_t4_after_t3 \
      "cd '$ROOT' && FINAL_GROUP=ANTL_T3_FINAL_D8_BD010_1P5M FINAL_SESSION='$FINAL_SESSION' NEXT_LAUNCH_SCRIPT=scripts/launch_antmaze_task4_seed0_sweep_tmux.sh NEXT_SESSION=opdrift_t4_seed0_sweep LOG=run_logs/queues/launchers/watch_task3_final_then_launch_task4.log SUMMARY_LOG=run_logs/queues/launchers/task3_final_d8_16seed_summary.log bash scripts/watch_final_then_launch_seed0_sweep.sh" >>"$LOG" 2>&1
    log "task3 final launch command finished"
    exit 0
  fi

  if ! tmux has-session -t "$TASK3_SESSION" 2>/dev/null; then
    log "task3 tmux session ended but expected sweep groups are incomplete; not launching final"
    exit 1
  fi

  sleep "$INTERVAL"
done
