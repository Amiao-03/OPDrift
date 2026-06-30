#!/bin/bash
# OPDrift v1.1 pilot experiments (L0 -> L1 -> L2 staging; see EXPERIMENT_REPORT.md).
# Usage: bash run_pilot.sh {offline|o2o|online} {L0|L1|L2} [seed]
# Levels: L0 = core (S1 off, S2 off); L1 = +refine; L2 = +guidance (publication config).
set -e
SETTING=${1:-offline}; LEVEL=${2:-L0}; SEED=${3:-0}
case $LEVEL in
  L0) SW="--agent.enable_refine=False --agent.enable_guidance=False";;
  L1) SW="--agent.enable_refine=True  --agent.enable_guidance=False";;
  L2) SW="--agent.enable_refine=True  --agent.enable_guidance=True";;
esac
ROOT=$(cd "$(dirname "$0")/.." && pwd)

case $SETTING in
  offline)
    # Pilot task: OGBench antmaze-large-navigate-singletask (FQL protocol).
    # q_agg follows FQL's per-benchmark default for this task family: min.
    cd $ROOT/offline_o2o && python main.py \
      --offline_task=ogbench-antmaze-large-navigate-task1 \
      --agent=agents/opdrift.py $SW \
      --offline_steps=1000000 --seed=$SEED \
      --run_group=opdrift_pilot_${LEVEL} ;;
  o2o)
    # FQL O2O protocol: 1M offline + 1M online, transitions appended to the
    # dataset (balanced_sampling=0 by default), same objective throughout.
    cd $ROOT/offline_o2o && python main.py \
      --offline_task=ogbench-antmaze-large-navigate-task1 \
      --agent=agents/opdrift.py $SW \
      --offline_steps=1000000 --online_steps=1000000 --seed=$SEED \
      --run_group=opdrift_pilot_o2o_${LEVEL} ;;
  online)
    # FlowRL protocol: DMC walker-run, 1M env steps, warmup 5k random steps.
    cd $ROOT/online && python main.py \
      --domain walker --task run --algo opdrift --seed $SEED \
      --tag opdrift_pilot_${LEVEL} \
      $( [ $LEVEL = L0 ] && echo "--enable_refine False --enable_guidance False" ) \
      $( [ $LEVEL = L1 ] && echo "--enable_refine True --enable_guidance False" ) ;;
esac
