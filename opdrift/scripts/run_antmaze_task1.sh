#!/bin/bash
# Target offline task runner.
# Usage: bash scripts/run_antmaze_task1.sh {smoke|fql|opdrift-l0|opdrift-l1|opdrift-l2|opdrift-bc|opdrift-q|opdrift-bcq|opdrift-warmbc|opdrift-flowbc|opdrift-flowbc-select|opdrift-flowbc-wide|opdrift-flowbc-mean|opdrift-flowbc-wide-reg|opdrift-flowbc-strong|opdrift-fqlstyle|opdrift-hybrid|opdrift-dfpstyle|opdrift-hybrid-driftbc|opdrift-hybrid-driftbc-n01-d10|opdrift-driftbc-opd|opdrift-hybrid-dfpbc} [seed]
set -euo pipefail

MODE=${1:-opdrift-l2}
SEED=${2:-0}
EXTRA=("${@:3}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)

OFFLINE_TASK=${OPDRIFT_OFFLINE_TASK:-ogbench-antmaze-large-navigate-task1}
FILTERED_EXTRA=()
IDX=0
while [ "$IDX" -lt "${#EXTRA[@]}" ]; do
  ARG="${EXTRA[$IDX]}"
  case "$ARG" in
    --offline_task=*)
      OFFLINE_TASK="${ARG#--offline_task=}"
      ;;
    --offline_task)
      IDX=$((IDX + 1))
      if [ "$IDX" -ge "${#EXTRA[@]}" ]; then
        echo "--offline_task requires a value" >&2
        exit 2
      fi
      OFFLINE_TASK="${EXTRA[$IDX]}"
      ;;
    *)
      FILTERED_EXTRA+=("$ARG")
      ;;
  esac
  IDX=$((IDX + 1))
done
EXTRA=("${FILTERED_EXTRA[@]}")

cd "$ROOT/offline_o2o"

COMMON=(
  --offline_task="$OFFLINE_TASK"
  --seed="$SEED"
)

case "$MODE" in
  smoke)
    WANDB_MODE=${WANDB_MODE:-disabled} python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --offline_steps=1 \
      --eval_interval=0 \
      --log_interval=1 \
      --save_interval=1000000 \
      --run_group=smoke_opdrift_task1 \
      "${EXTRA[@]}"
    ;;
  fql)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/fql.py \
      --run_group=fql_antmaze_large_task1 \
      "${EXTRA[@]}"
    ;;
  opdrift-l0)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=False \
      --agent.enable_guidance=False \
      --run_group=opdrift_antmaze_large_task1_L0 \
      "${EXTRA[@]}"
    ;;
  opdrift-l1)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --run_group=opdrift_antmaze_large_task1_L1 \
      "${EXTRA[@]}"
    ;;
  opdrift-l2)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --run_group=opdrift_antmaze_large_task1_L2 \
      "${EXTRA[@]}"
    ;;
  opdrift-bc)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.bc_coef=1.0 \
      --agent.eval_num_samples=8 \
      --run_group=opdrift_antmaze_large_task1_BC \
      "${EXTRA[@]}"
    ;;
  opdrift-q)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=2.0 \
      --agent.q_coef=1.0 \
      --agent.eval_num_samples=8 \
      --run_group=opdrift_antmaze_large_task1_Q \
      "${EXTRA[@]}"
    ;;
  opdrift-bcq)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.bc_coef=1.0 \
      --agent.q_coef=1.0 \
      --agent.eval_num_samples=8 \
      --run_group=opdrift_antmaze_large_task1_BCQ \
      "${EXTRA[@]}"
    ;;
  opdrift-warmbc)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.bc_warmup_steps=100000 \
      --agent.bc_warmup_coef=10.0 \
      --agent.bc_coef=1.0 \
      --agent.drift_start_steps=25000 \
      --agent.q_start_steps=100000 \
      --agent.refine_start_steps=100000 \
      --agent.guidance_start_steps=100000 \
      --agent.q_coef=1.0 \
      --agent.eval_num_samples=32 \
      --run_group=opdrift_antmaze_large_task1_WARMBC \
      "${EXTRA[@]}"
    ;;
  opdrift-flowbc)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.drift_start_steps=50000 \
      --agent.q_start_steps=150000 \
      --agent.refine_start_steps=150000 \
      --agent.guidance_start_steps=150000 \
      --agent.q_coef=0.1 \
      --agent.eval_num_samples=32 \
      --run_group=opdrift_antmaze_large_task1_FLOWBC \
      "${EXTRA[@]}"
    ;;
  opdrift-flowbc-select)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.drift_start_steps=50000 \
      --agent.q_start_steps=150000 \
      --agent.refine_start_steps=150000 \
      --agent.guidance_start_steps=150000 \
      --agent.q_coef=0.1 \
      --agent.target_action_source=behavior \
      --agent.target_num_samples=4 \
      --agent.eval_action_source=behavior \
      --agent.eval_num_samples=16 \
      --run_group=opdrift_antmaze_large_task1_FLOWBC_SELECT \
      "${EXTRA[@]}"
    ;;
  opdrift-flowbc-wide)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.drift_start_steps=50000 \
      --agent.q_start_steps=150000 \
      --agent.refine_start_steps=150000 \
      --agent.guidance_start_steps=150000 \
      --agent.q_coef=0.1 \
      --agent.target_action_source=behavior \
      --agent.target_num_samples=8 \
      --agent.eval_action_source=behavior \
      --agent.eval_num_samples=32 \
      --run_group=opdrift_antmaze_large_task1_FLOWBC_WIDE \
      "${EXTRA[@]}"
    ;;
  opdrift-flowbc-mean)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.drift_start_steps=50000 \
      --agent.q_start_steps=150000 \
      --agent.refine_start_steps=150000 \
      --agent.guidance_start_steps=150000 \
      --agent.q_coef=0.1 \
      --agent.target_action_source=behavior \
      --agent.target_num_samples=8 \
      --agent.eval_action_source=behavior \
      --agent.eval_num_samples=32 \
      --agent.selection_q_agg=mean \
      --run_group=opdrift_antmaze_large_task1_FLOWBC_MEAN \
      "${EXTRA[@]}"
    ;;
  opdrift-flowbc-wide-reg)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.drift_start_steps=50000 \
      --agent.q_start_steps=150000 \
      --agent.refine_start_steps=150000 \
      --agent.guidance_start_steps=150000 \
      --agent.q_coef=0.1 \
      --agent.target_action_source=behavior \
      --agent.target_num_samples=8 \
      --agent.eval_action_source=behavior \
      --agent.eval_num_samples=32 \
      --agent.critic_action_reg_coef=0.01 \
      --run_group=opdrift_antmaze_large_task1_FLOWBC_WIDE_REG \
      "${EXTRA[@]}"
    ;;
  opdrift-flowbc-strong)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.enable_refine=True \
      --agent.enable_guidance=True \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=30.0 \
      --agent.bc_coef=1.0 \
      --agent.drift_start_steps=50000 \
      --agent.q_start_steps=250000 \
      --agent.refine_start_steps=250000 \
      --agent.guidance_start_steps=250000 \
      --agent.q_coef=0.05 \
      --agent.target_action_source=behavior \
      --agent.target_num_samples=8 \
      --agent.eval_action_source=behavior \
      --agent.eval_num_samples=32 \
      --agent.critic_action_reg_coef=0.01 \
      --run_group=opdrift_antmaze_large_task1_FLOWBC_STRONG \
      "${EXTRA[@]}"
    ;;
  opdrift-fqlstyle)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_student=1 \
      --agent.enable_refine=False \
      --agent.enable_guidance=False \
      --agent.teacher_candidate_source=behavior \
      --agent.drift_coef=0.0 \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=opdrift_antmaze_large_task1_FQLSTYLE \
      "${EXTRA[@]}"
    ;;
  opdrift-hybrid)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_student=1 \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.drift_coef=0.05 \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=opdrift_antmaze_large_task1_HYBRID \
      "${EXTRA[@]}"
    ;;
  opdrift-dfpstyle)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_candidates=16 \
      --agent.num_positives=4 \
      --agent.num_student=8 \
      --agent.enable_refine=False \
      --agent.enable_guidance=False \
      --agent.teacher_include_anchor=False \
      --agent.anchor_pos_weight=1.0 \
      --agent.teacher_candidate_source=actor \
      --agent.drift_coef=0.5 \
      --agent.behavior_flow_coef=0.0 \
      --agent.behavior_distill_coef=0.0 \
      --agent.behavior_drift_coef=1.0 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=0.0 \
      --agent.q_agg=mean \
      --agent.selection_q_agg=mean \
      --agent.target_action_source=actor \
      --agent.target_num_samples=16 \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=16 \
      --run_group=opdrift_antmaze_large_task1_DFPSTYLE \
      "${EXTRA[@]}"
    ;;
  opdrift-hybrid-driftbc)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_student=1 \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --agent.opd_neg_weight=0.02 \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.drift_coef=0.05 \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=8.0 \
      --agent.behavior_drift_coef=0.15 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=opdrift_antmaze_large_task1_HYBRID_DRIFTBC \
      "${EXTRA[@]}"
    ;;
  opdrift-hybrid-driftbc-n01-d10)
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
      --agent.behavior_distill_coef=10.0 \
      --agent.behavior_drift_coef=0.15 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=opdrift_antmaze_large_task1_DRIFTBC_N01_D10 \
      "${EXTRA[@]}"
    ;;
  opdrift-driftbc-opd)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_candidates=16 \
      --agent.num_positives=4 \
      --agent.num_student=8 \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --agent.opd_neg_weight=0.25 \
      --agent.teacher_include_anchor=False \
      --agent.anchor_pos_weight=1.0 \
      --agent.teacher_candidate_source=actor \
      --agent.drift_coef=0.25 \
      --agent.behavior_flow_coef=0.0 \
      --agent.behavior_distill_coef=0.0 \
      --agent.behavior_drift_coef=1.0 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.q_agg=mean \
      --agent.selection_q_agg=mean \
      --agent.target_action_source=actor \
      --agent.target_num_samples=4 \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=opdrift_antmaze_large_task1_DRIFTBC_OPD \
      "${EXTRA[@]}"
    ;;
  opdrift-hybrid-dfpbc)
    python main.py \
      "${COMMON[@]}" \
      --agent=agents/opdrift.py \
      --agent.num_student=1 \
      --agent.enable_refine=True \
      --agent.enable_guidance=False \
      --agent.anchor_pos_weight=4.0 \
      --agent.teacher_candidate_source=behavior \
      --agent.drift_coef=0.05 \
      --agent.behavior_flow_coef=1.0 \
      --agent.behavior_distill_coef=10.0 \
      --agent.behavior_drift_coef=0.1 \
      --agent.bc_coef=0.0 \
      --agent.q_coef=1.0 \
      --agent.actor_q_agg=mean \
      --agent.normalize_q_loss=False \
      --agent.target_action_source=actor \
      --agent.eval_action_source=actor \
      --agent.eval_num_samples=1 \
      --run_group=opdrift_antmaze_large_task1_HYBRID_DFPBC \
      "${EXTRA[@]}"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac
