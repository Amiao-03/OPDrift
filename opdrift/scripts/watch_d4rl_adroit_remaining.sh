#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
SESSION="${D4RL_ADROIT_REMAINING_SESSION:-d4rl_adroit_remaining_seed0}"
LOG="run_logs/queues/launchers/d4rl_adroit_remaining_finalize.log"
mkdir -p "$(dirname "$LOG")"
exec >"$LOG" 2>&1

echo "started=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
while tmux has-session -t "=${SESSION}" 2>/dev/null; do
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${SESSION}"
  sleep 300
done

EXTRA_SESSION="${D4RL_ADROIT_REMAINING_EXTRA_SESSION:-d4rl_adroit_remaining_seed0_gpu3}"
while tmux has-session -t "=${EXTRA_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${EXTRA_SESSION}"
  sleep 300
done

python3 scripts/summarize_d4rl_adroit_remaining_seed0_tuning.py
TARGET_RESCUE_SESSION="${D4RL_ADROIT_REMAINING_TARGET_RESCUE_SESSION:-d4rl_adroit_remaining_target_rescue}"
python3 scripts/generate_d4rl_adroit_remaining_target_rescue.py
TARGET_RESCUE_COUNT=$(python3 - <<'PY'
from pathlib import Path
count = 0
for path in Path("configs/d4rl_adroit_remaining").glob("queue_target_rescue_gpu[0-9].yaml"):
    count += sum(line.lstrip().startswith("- label:") for line in path.read_text().splitlines())
print(count)
PY
)
if [ "$TARGET_RESCUE_COUNT" -gt 0 ]; then
  if tmux has-session -t "=${TARGET_RESCUE_SESSION}" 2>/dev/null; then
    echo "target rescue session already exists: ${TARGET_RESCUE_SESSION}" >&2
    exit 1
  fi
  OPDRIFT_CONDA_ENV=opdrift OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0 \
    bash scripts/launch_antmaze_queue_glob_tmux.sh \
    'configs/d4rl_adroit_remaining/queue_target_rescue_gpu[0-9].yaml' "${TARGET_RESCUE_SESSION}"
  while tmux has-session -t "=${TARGET_RESCUE_SESSION}" 2>/dev/null; do
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${TARGET_RESCUE_SESSION}"
    sleep 300
  done
  python3 scripts/summarize_d4rl_adroit_remaining_seed0_tuning.py
fi
python3 scripts/prepare_d4rl_adroit_remaining_refine1m.py

REFINE_SESSION="${D4RL_ADROIT_REMAINING_REFINE_SESSION:-d4rl_adroit_remaining_refine1m}"
REFINE_COUNT=$(python3 - <<'PY'
import json
from pathlib import Path
print(len(json.loads(Path("configs/d4rl_adroit_remaining/refine1m_manifest.json").read_text())))
PY
)
if [ "$REFINE_COUNT" -gt 0 ]; then
  if tmux has-session -t "=${REFINE_SESSION}" 2>/dev/null; then
    echo "refine session already exists: ${REFINE_SESSION}" >&2
    exit 1
  fi
  OPDRIFT_CONDA_ENV=opdrift OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0 \
    bash scripts/launch_antmaze_queue_glob_tmux.sh \
    'configs/d4rl_adroit_remaining/queue_refine1m_gpu*.yaml' "${REFINE_SESSION}"
  while tmux has-session -t "=${REFINE_SESSION}" 2>/dev/null; do
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${REFINE_SESSION}"
    sleep 300
  done
  python3 scripts/summarize_d4rl_adroit_remaining_refine1m.py
else
  echo "no remaining-Adroit candidate improved by at least 3.0 from 400K to 500K; skipping 1M refinement"
fi
python3 scripts/prepare_d4rl_adroit_remaining_final12.py

FINAL_SESSION="${D4RL_ADROIT_REMAINING_FINAL_SESSION:-d4rl_adroit_remaining_final12}"
if tmux has-session -t "=${FINAL_SESSION}" 2>/dev/null; then
  echo "final session already exists: ${FINAL_SESSION}" >&2
  exit 1
fi
OPDRIFT_CONDA_ENV=opdrift OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN=0 \
  bash scripts/launch_antmaze_queue_glob_tmux.sh \
  'configs/d4rl_adroit_remaining/queue_final12_gpu*.yaml' "${FINAL_SESSION}"
while tmux has-session -t "=${FINAL_SESSION}" 2>/dev/null; do
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') waiting for ${FINAL_SESSION}"
  sleep 300
done

python3 scripts/summarize_d4rl_adroit_remaining_top8of12.py
echo "finished=$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
