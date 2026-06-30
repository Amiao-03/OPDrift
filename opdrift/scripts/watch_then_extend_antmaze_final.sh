#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

GROUP="${GROUP:?GROUP is required}"
WAIT_SEEDS="${WAIT_SEEDS:?WAIT_SEEDS is required}"
FROM_STEP="${FROM_STEP:-1000000}"
TO_STEP="${TO_STEP:-1200000}"
SOURCE_CONFIG="${SOURCE_CONFIG:?SOURCE_CONFIG is required}"
OUT_DIR="${OUT_DIR:-configs/antmaze_giant_singletask}"
QUEUE_PREFIX="${QUEUE_PREFIX:?QUEUE_PREFIX is required}"
LAUNCH_SESSION="${LAUNCH_SESSION:?LAUNCH_SESSION is required}"
LAUNCH_GPUS="${LAUNCH_GPUS:?LAUNCH_GPUS is required}"
INTERVAL="${INTERVAL:-300}"
LOG="${LOG:-run_logs/queues/launchers/watch_extend_${LAUNCH_SESSION}.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

ready() {
  /root/miniconda3/envs/fql/bin/python - "$GROUP" "$WAIT_SEEDS" "$FROM_STEP" <<'PY'
import sys
from pathlib import Path

group = sys.argv[1]
raw_seeds = sys.argv[2]
step = int(sys.argv[3])

def parse(raw):
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            a, b = item.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(item))
    return sorted(set(out))

base = Path("offline_o2o/exp/fql") / group
missing = []
for seed in parse(raw_seeds):
    dirs = sorted(base.glob(f"sd{seed:03d}_*"))
    if not any((run_dir / f"params_{step}.pkl").exists() for run_dir in dirs):
        missing.append(seed)
print(f"ready={len(parse(raw_seeds)) - len(missing)}/{len(parse(raw_seeds))} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

log "extend watcher started group=${GROUP} seeds=${WAIT_SEEDS} from=${FROM_STEP} to=${TO_STEP} launch=${LAUNCH_SESSION}"
while true; do
  if tmux has-session -t "$LAUNCH_SESSION" 2>/dev/null; then
    log "extension session already exists: ${LAUNCH_SESSION}; exiting"
    exit 0
  fi
  if ready >>"$LOG" 2>&1; then
    log "condition met; generating extension queues"
    /root/miniconda3/envs/fql/bin/python scripts/generate_antmaze_final_extension_queues.py \
      --group "$GROUP" \
      --source-config "$SOURCE_CONFIG" \
      --out-dir "$OUT_DIR" \
      --seeds "$WAIT_SEEDS" \
      --from-step "$FROM_STEP" \
      --to-step "$TO_STEP" \
      --queue-prefix "$(basename "$QUEUE_PREFIX")" \
      --gpus "$LAUNCH_GPUS" >>"$LOG" 2>&1
    log "launching extension session=${LAUNCH_SESSION}"
    ANTMAZE_FINAL_GPUS="$LAUNCH_GPUS" bash scripts/launch_antmaze_final_16seed_tmux.sh "$QUEUE_PREFIX" "$LAUNCH_SESSION" >>"$LOG" 2>&1
    log "extension launch completed ${LAUNCH_SESSION}"
    exit 0
  fi
  sleep "$INTERVAL"
done
