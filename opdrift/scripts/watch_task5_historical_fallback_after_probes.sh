#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

WAIT_SESSIONS_RAW="${WAIT_SESSIONS_RAW:-puzzle4x4_t5_probe_20260705_gpu0_3 puzzle4x4_t5_probe2_20260705_gpu0_3_second_slot p4s_t5_probe_decide_expand}"
OFFICIAL_EXPAND_SESSION="${OFFICIAL_EXPAND_SESSION:-puzzle4x4_t5_bestprobe_expand_12seed_gpu0_3}"
FALLBACK_SESSION="${FALLBACK_SESSION:-puzzle4x4_t5_histbest_expand_seed1_11_gpu0_3}"
QUEUE_GLOB="${QUEUE_GLOB:-configs/puzzle_4x4_100m_sparse_singletask/queue_task5_histbest_seed1_11_after_probe_dual_gpu*.yaml}"
RUN_GROUP="${RUN_GROUP:-P4S_T5_WIDE_BEHAVIOR_TARGET_Q0015_1M}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
SEEDS="${SEEDS:-1-11}"
FINAL_STEP="${FINAL_STEP:-1000000}"
INTERVAL="${INTERVAL:-120}"
LOG="${LOG:-run_logs/queues/launchers/p4s_t5_historical_fallback_after_probes.log}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

parse_sessions() {
  local raw="$1"
  read -r -a _sessions <<< "$raw"
}

any_session_active() {
  local raw="$1"
  if [ -z "$raw" ]; then
    return 1
  fi
  local _sessions=()
  parse_sessions "$raw"
  local session_name
  for session_name in "${_sessions[@]}"; do
    if tmux has-session -t "=${session_name}" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

seeds_complete() {
  "$PYTHON_BIN" - "$EXP_ROOT" "$RUN_GROUP" "$SEEDS" "$FINAL_STEP" <<'PY'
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
    if not run_dirs or not (run_dirs[-1] / f"params_{final_step}.pkl").exists():
        missing.append(seed)

if missing:
    print("missing=" + ",".join(str(seed) for seed in missing))
    raise SystemExit(1)
print("complete=1")
PY
}

log "watch started wait_sessions=${WAIT_SESSIONS_RAW} official=${OFFICIAL_EXPAND_SESSION} fallback=${FALLBACK_SESSION} queue_glob=${QUEUE_GLOB}"

while any_session_active "$WAIT_SESSIONS_RAW"; do
  log "waiting for task5 probes/decision: ${WAIT_SESSIONS_RAW}"
  sleep "$INTERVAL"
done

if tmux has-session -t "=${OFFICIAL_EXPAND_SESSION}" 2>/dev/null; then
  log "official task5 best-probe expansion exists; waiting for it and skipping historical fallback"
  while tmux has-session -t "=${OFFICIAL_EXPAND_SESSION}" 2>/dev/null; do
    sleep "$INTERVAL"
  done
  log "official expansion finished; fallback skipped"
  exit 0
fi

if seeds_complete >>"$LOG" 2>&1; then
  log "fallback seeds already complete; no launch needed"
  exit 0
fi

if tmux has-session -t "=${FALLBACK_SESSION}" 2>/dev/null; then
  log "fallback session already exists: ${FALLBACK_SESSION}"
  exit 0
fi

log "launching historical task5 fallback seeds=${SEEDS} run_group=${RUN_GROUP}"
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_antmaze_queue_glob_tmux.sh \
  "$QUEUE_GLOB" "$FALLBACK_SESSION" | tee -a "$LOG"
log "fallback launch completed"
