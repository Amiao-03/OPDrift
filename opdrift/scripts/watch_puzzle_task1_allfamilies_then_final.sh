#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

TASK_ID="${TASK_ID:-1}"
CONFIG_DIR="${CONFIG_DIR:-configs/puzzle_4x4_100m_sparse_singletask}"
EXP_ROOT="${EXP_ROOT:-offline_o2o/exp/fql}"
FINAL_STEP="${FINAL_STEP:-1000000}"
INTERVAL="${INTERVAL:-300}"
WAIT_QUEUE_GLOBS_RAW="${WAIT_QUEUE_GLOBS_RAW:-queue_task1_seed0_joint_gpu*.yaml queue_task1_seed0_surge_gpu*.yaml}"
SESSION="${SESSION:-puzzle4x4_t1_seed0_surge}"
PATTERNS_RAW="${PATTERNS_RAW:-P4S_T1_*}"
QUEUE_GLOB="${QUEUE_GLOB:-queue_task1_seed0_allfamilies_gpu*.yaml}"
FINAL_TAG="${FINAL_TAG:-all_peak}"
FINAL_QUEUE_SUFFIX="${FINAL_QUEUE_SUFFIX:-12seed}"
FINAL_SEEDS="${FINAL_SEEDS:-0-11}"
FINAL_GPUS="${FINAL_GPUS:-0,1,2,3}"
FINAL_SESSION="${FINAL_SESSION:-puzzle4x4_t1_${FINAL_TAG}_${FINAL_QUEUE_SUFFIX}}"
EXTEND_TOP_N="${EXTEND_TOP_N:-2}"
FOLLOWUP_DONE="${FOLLOWUP_DONE:-1}"
WIDE_DONE="${WIDE_DONE:-1}"
WIDE2_DONE="${WIDE2_DONE:-1}"
LOG="${LOG:-run_logs/queues/launchers/p4s_t1_allfamilies_then_final.log}"
SUMMARY_LOG="${SUMMARY_LOG:-run_logs/queues/launchers/p4s_t1_allfamilies_summary.log}"
DECISION_LOG="${DECISION_LOG:-run_logs/queues/launchers/p4s_t1_allfamilies_extend_decision.log}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/opdrift/bin/python}"

mkdir -p "$(dirname "$LOG")"
mkdir -p "$(dirname "$SUMMARY_LOG")"

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"
}

queue_complete() {
  local queue_glob="$1"
  "$PYTHON_BIN" - "$CONFIG_DIR" "$queue_glob" "$EXP_ROOT" "$FINAL_STEP" <<'PY'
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


issues = []
queue_paths = sorted(config_dir.glob(queue_glob))
if not queue_paths:
    issues.append(f"no queue files matched {queue_glob}")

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
        run_dir = run_dirs[-1]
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

all_required_complete() {
  local queue_globs=()
  read -r -a queue_globs <<< "$WAIT_QUEUE_GLOBS_RAW"
  local queue_glob
  for queue_glob in "${queue_globs[@]}"; do
    if ! queue_complete "$queue_glob" >>"$LOG" 2>&1; then
      return 1
    fi
  done
  return 0
}

log "waiting for task${TASK_ID} late seed0 families to complete"
log "wait_queue_globs=${WAIT_QUEUE_GLOBS_RAW}"

while ! all_required_complete; do
  sleep "$INTERVAL"
done

log "all required task${TASK_ID} seed0 families reached target checkpoints; launching final-selection watcher"
exec bash scripts/watch_puzzle_seed0_then_launch_final.sh
