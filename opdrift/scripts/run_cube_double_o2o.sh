#!/bin/bash
# FQL-protocol Offline-to-Online runs on OGBench cube-double-play-singletask-v0.
# Usage: bash scripts/run_cube_double_o2o.sh {smoke|fql|opdrift-dbp} [seed] [extra flags...]
set -euo pipefail

MODE=${1:-opdrift-dbp}
SEED=${2:-0}
EXTRA=("${@:3}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)

COMMON=(
  --offline_task=ogbench-cube-double-play-task2
  --seed="$SEED"
  --offline_steps=1000000
  --online_steps=1000000
  --eval_interval=100000
  --eval_episodes=50
  --log_interval=5000
  --save_interval=100000
)

cd "$ROOT/offline_o2o"

case "$MODE" in
  smoke)
    python main.py \
      --offline_task=ogbench-cube-double-play-task2 \
      --seed="$SEED" \
      --agent=agents/opdrift.py \
      --agent.num_student=1 \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --agent.opd_neg_weight=0.01 \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.drift_coef=0.05 \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=300.0 \
      --agent.behavior_drift_coef=0.10 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --offline_steps=2 \
      --online_steps=2 \
      --eval_interval=1 \
      --eval_episodes=1 \
      --log_interval=1 \
      --save_interval=1000000 \
      --run_group=smoke_cube_double_o2o_opdrift_dbp \
      "${EXTRA[@]}"
    ;;
  fql)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/fql.py \
      --run_group=fql_cube_double_o2o \
      "${EXTRA[@]}"
    ;;
  opdrift-dbp)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_student=1 \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --agent.opd_neg_weight=0.01 \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.drift_coef=0.05 \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=300.0 \
      --agent.behavior_drift_coef=0.10 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=OPDRIFT_DBP_CUBE_DOUBLE_O2O_D300 \
      "${EXTRA[@]}"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac
