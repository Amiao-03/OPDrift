#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

GROUP="${GROUP:?GROUP is required}"
SESSION="${SESSION:-}"
FINAL_STEP="${FINAL_STEP:-1000000}"
BEST_SEEDS="${BEST_SEEDS:-8}"
SEEDS="${SEEDS:-0-11}"
INTERVAL="${INTERVAL:-300}"
LOG="${LOG:-run_logs/queues/launchers/watch_${GROUP}_final_best8.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/${GROUP}_final_best8_summary.log}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*" | tee -a "$LOG"
}

complete() {
  /root/miniconda3/envs/fql/bin/python - "$GROUP" "$FINAL_STEP" "$SEEDS" <<'PY'
import sys
from pathlib import Path

group = sys.argv[1]
final_step = int(sys.argv[2])
seed_spec = sys.argv[3]

def parse_seeds(raw):
    seeds = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            seeds.extend(range(int(start), int(end) + 1))
        else:
            seeds.append(int(item))
    return sorted(set(seeds))

base = Path("offline_o2o/exp/fql") / group
missing = []
for seed in parse_seeds(seed_spec):
    dirs = sorted(base.glob(f"sd{seed:03d}_*"))
    if not any((run_dir / f"params_{final_step}.pkl").exists() for run_dir in dirs):
        missing.append(seed)

print(f"complete={len(parse_seeds(seed_spec)) - len(missing)}/{len(parse_seeds(seed_spec))} missing={missing}")
raise SystemExit(0 if not missing else 1)
PY
}

log "final summary watcher started group=${GROUP} session=${SESSION:-NA} seeds=${SEEDS}"
session_seen=0

while true; do
  if [ -n "$SESSION" ] && tmux has-session -t "$SESSION" 2>/dev/null; then
    session_seen=1
  fi

  if complete >>"$LOG" 2>&1; then
    log "final seeds complete; writing best-${BEST_SEEDS} summary"
    /root/miniconda3/envs/fql/bin/python scripts/summarize_antmaze_final_best8.py \
      "$GROUP" \
      --final-step "$FINAL_STEP" \
      --best-seeds "$BEST_SEEDS" >"$SUMMARY_LOG"
    cat "$SUMMARY_LOG" >>"$LOG"
    log "final summary watcher completed"
    exit 0
  fi

  if [ -n "$SESSION" ] && [ "$session_seen" -eq 1 ] && ! tmux has-session -t "$SESSION" 2>/dev/null; then
    log "session ended before all final checkpoints appeared"
    exit 1
  fi

  sleep "$INTERVAL"
done
