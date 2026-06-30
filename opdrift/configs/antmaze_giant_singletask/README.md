# AntMaze Giant Singletask Sweep

Scope: `antmaze-giant-navigate-singletask-task1-v0` through `task5-v0`.

FQL protocol from `/root/yyy/zym/FQL/fql/README.md`:
`--agent.discount=0.995 --agent.q_agg=min --agent.alpha=10` for all five
antmaze-giant navigate tasks.

FQL paper Table 3 baselines for these exact tasks are recorded in
`fql_table3_baselines.csv`. The strongest mean baselines are:

| Task | Strongest Table 3 baseline | Mean | 95% tie threshold |
| --- | --- | ---: | ---: |
| task1 | ReBRAC | 27 | 25.65 |
| task2 | ReBRAC | 16 | 15.20 |
| task3 | ReBRAC | 34 | 32.30 |
| task4 | FQL | 14 | 13.30 |
| task5 | ReBRAC | 49 | 46.55 |

Protocol for this series:
- Tune task1 first; later tasks borrow/micro-adjust from task1.
- Start seed0 sweeps at 1M. Extend to 1.5M only when late checkpoints still improve.
- If the 1M curve already has a best contiguous 3-checkpoint window that exceeds the task's
  strongest Table 3 baseline, or at least clears the 95% tie threshold, and the best/last
  windows do not sit on a rising final edge, stop at 1M instead of extending to 1.5M.
- If the 1M curve is still below the Table 3 target but the late 800k-1M region is improving,
  extend only the competitive candidates to 1.5M.
- If the first 1M is below target and the late curve is flat/no-takeoff, switch parameters
  instead of extending. Prepared fallback queue: `queue_task1_phase2_seed0_gpu*.yaml`.
- Prefer configurations that substantially exceed the strongest Table 3 baseline. A mere
  tie/near-tie is acceptable only after bounded extra tuning fails to find additional upside.
- Rank hyperparameters by best contiguous 3-checkpoint window across the full curve, not only final or last-3.
- Final runs use 12 seeds (`0-11`) and report the jointly best 8 seeds plus best contiguous 3-checkpoint window.
- Tuning and final configs evaluate/save every 100k. Clean checkpoints only after the run finishes and the best window center has been selected.

Useful commands:
- Seed0 tuning summary:
  `python scripts/summarize_antmaze_seed0_windows.py --config-dir configs/antmaze_giant_singletask --queue-task 1 --queue-glob 'queue_task1_seed0_sweep_gpu*.yaml' --final-step 1000000 'ANTG_T1*'`
- 1M extension decision:
  `python scripts/decide_antmaze_extend_sweep.py --task 1 --config-dir configs/antmaze_giant_singletask --queue-glob 'queue_task1_seed0_sweep_gpu*.yaml' --final-step 1000000 --max-step 1500000`
- Freeze final config:
  `python scripts/freeze_antmaze_seed0_winner.py --task 1 --config-dir configs/antmaze_giant_singletask --queue-glob 'queue_task1_seed0_sweep_gpu*.yaml' --final-step 1000000 --group-prefix ANTG`
- Final best-8/window-3 summary:
  `python scripts/summarize_antmaze_final_best8.py ANTG_T1_FINAL_<TAG>_1M --final-step 1000000 --best-seeds 8`
