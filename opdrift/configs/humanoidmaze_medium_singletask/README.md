Scope: `humanoidmaze-medium-navigate-singletask-task1-v0` through `task5-v0`.

Protocol:
- Use `offline_task: ogbench-humanoidmaze-medium-navigate-task{1..5}`.
- FQL reference command uses `discount=0.995` and `alpha=30` for this task family.
- Default train length is 1M; extend only if the best candidate is still rising near 1M.
- Selection uses the best peak checkpoint, then the best 8 seeds out of 12 for final reporting.

Initial task1 sweep:
- Generate with `python scripts/generate_humanoidmaze_medium_task1_sweep.py`.
- Launch with `env ANTMAZE_FINAL_GPUS=0,1,2,3,4,5,6,7 bash scripts/launch_antmaze_final_16seed_tmux.sh configs/humanoidmaze_medium_singletask/queue_task1_sweep1_seed0_1 humanoidmaze_medium_t1_sweep1`.
