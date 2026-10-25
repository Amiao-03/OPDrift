#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CAMPAIGN="$ROOT/offline_o2o/o2o_20260722"
LOG="$ROOT/run_logs/queues/launchers/d4rl_o2o_2m_finalize_20260722.log"
TRAIN_PATTERN='[m]ain.py.*OPDRIFT_D4RL_O2O_2M_20260722'
QUEUE_PATTERN='[l]aunch_antmaze_yaml_queue.py .*o2o_20260722'

campaign_running() {
  pgrep -f "$TRAIN_PATTERN" >/dev/null || pgrep -f "$QUEUE_PATTERN" >/dev/null
}

summarize() {
  "$HOME/miniconda3/envs/fql/bin/python" "$CAMPAIGN/summarize.py" >>"$LOG" 2>&1
}

mkdir -p "$(dirname "$LOG")"
while campaign_running; do
  summarize
  sleep 600
done

summarize
RETRY_OUTPUT=$("$HOME/miniconda3/envs/fql/bin/python" "$CAMPAIGN/recover_missing.py")
printf '%s\n' "$RETRY_OUTPUT" >>"$LOG"
MISSING=$(printf '%s\n' "$RETRY_OUTPUT" | sed -n 's/.*for \([0-9][0-9]*\) missing.*/\1/p')

if [ "${MISSING:-0}" = "0" ]; then
  echo "all final evaluations present; no retry needed" >>"$LOG"
  exit 0
fi

SESSION="d4rl_o2o_2m_retry_20260722"
if tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "retry session already exists: $SESSION" >>"$LOG"
  exit 0
fi

FIRST=1
for GPU in 0 1 2 3 5 7; do
  QUEUE="$CAMPAIGN/retry_queues/queue_gpu${GPU}.yaml"
  if ! rg -q '^  - label:' "$QUEUE"; then
    continue
  fi
  COMMAND="cd $ROOT && exec bash scripts/run_antmaze_queue_tmux_worker.sh $GPU $QUEUE run_logs/queues/launchers/d4rl_o2o_2m_retry_gpu${GPU}_20260722.log"
  if [ "$FIRST" = 1 ]; then
    tmux new-session -d -s "$SESSION" -n "gpu${GPU}" "$COMMAND"
    FIRST=0
  else
    tmux new-window -t "$SESSION" -n "gpu${GPU}" "$COMMAND"
  fi
done
echo "launched retry session $SESSION for $MISSING missing final evaluations" >>"$LOG"
sleep 2

while campaign_running; do
  summarize
  sleep 600
done

summarize
FINAL_AUDIT=$("$HOME/miniconda3/envs/fql/bin/python" "$CAMPAIGN/recover_missing.py")
printf '%s\n' "$FINAL_AUDIT" >>"$LOG"
