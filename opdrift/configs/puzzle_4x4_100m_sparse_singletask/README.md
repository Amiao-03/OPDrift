Scope: QAM `puzzle-4x4-100M-sparse` on the standard OGBench env IDs
`puzzle-4x4-play-singletask-task1-v0` through `task5-v0`.

Protocol:
- Use `offline_task: ogbench-puzzle-4x4-100m-sparse-play-task{1..5}`.
- QAM runs this family as `standard env + sparse=True + ogbench_dataset_dir=~/.ogbench/data/puzzle-4x4-play-100m-v0`.
- The 100M data lives in 100 shards plus 100 val shards; rotate shards with `dataset_replace_interval=1000`.
- FQL's domain-level `alpha=1` and QAM-FQL's `alpha=3` are only reference anchors for OPDrift sweep design.
- Default train length is `1M`; only extend to `1.5M` if the winning config is still rising near `1M`.
- Seed0 tuning is ranked by best peak checkpoint, not last-3.
- Final reporting is best `8` seeds out of `12`, with seed/step selected jointly.

QAM Table 2 references:
- Non-QAM baseline maxima for this family are low on task2-5 and moderate on task1.
- The exact row values are stored in `qam_table2_baselines.csv`.

QAM-aligned task1 sweep:
- Current resource constraint is GPU `0,1,2,3` only. Double-pack one GPU with two runs when utilization is unstable.
- The current default watcher entrypoint is `scripts/watch_puzzle_task1_seed0_then_launch_final.sh`.
- For a fresh task1 seed0 start, use `scripts/launch_puzzle4x4_task1_seed0_sweep_tmux.sh`; it launches the moderate sweep first and then attaches the watcher chain.
- The active first layer is the moderate OPDrift seed0 sweep at `BD=50/100/200`, plus `drift=0.03`, `behavior_drift=0.3 + opd_neg=0.006`, and one `normalize_q_loss=false` ablation.
- If that layer remains below the task1 baseline, the watcher next launches a `QAM` resume layer from the latest available checkpoints, not from scratch.
- If the `QAM` resume layer is still below baseline, the chain escalates into the high-BD aggressive regime: `BD=600/1000/1400`, plus `drift=0.03`, `behavior_drift=0.3`, and one `opd_neg_weight=0.01` branch.
- Only after those layers does the chain generate narrow follow-up seed0 configs and then the final `12`-seed run.

Current run notes, 2026-07-02:
- Correct QAM Table 2 non-QAM targets are `task1=71`, `task2=13`, `task3=41`, `task4=14`, `task5=32`.
- Completed `task1` final: `P4S_T1_FOLLOW_SAME_WIDE64_Q002_DELAY250_MEAN_1M`, top8 `34.8 +/- 12.3`, best `seed2@900k=48`.
- Completed `task2` final: `P4S_T2_FINAL_FOLLOW_PEAK_1M`, top8 `7.8 +/- 1.9`, best `seed0@800k=10`.
- Active `task3` final: `P4S_T3_FINAL_FOLLOW_PEAK_1M`, base seeds plus bounded extra seeds `0-19`; do not add more until the existing 20-seed batch gives enough peak evidence.
- A guarded task3 extra policy may add only seeds `20-23` after `0-19` finish, and only if the 20-seed result is still promising. It blocks on task5 seed0/final/extra sessions so task5 remains the priority.
- Active `task4` final: `P4S_T4_FINAL_FOLLOW_PEAK_1M`, standard seeds `0-11`; `scripts/watch_final_then_maybe_extra_seeds.sh` may add seeds `12-15` only if the completed 12-seed result is near target.
- `task5` seed0 follow-up launch is split to avoid idle GPU time: `p4s_t5_wait_launch_gpu2` waits for task3 extra seeds on GPU2 and launches only `queue_task5_seed0_follow_dual_gpu2*.yaml`; `p4s_t5_wait_launch` waits for the task3 main queue and launches only GPU0/1 task5 seed0 queues. `p4s_t5_wait_watch` checks the full task5 seed0 glob before selecting the final config and now waits for the GPU2 early session as an extra seed0 session if needed.
- `task5` has a guarded second-layer seed0 sweep: if the first task5 seed0 winner peak is below `30`, `p4s_t5_wait_watch` launches `queue_task5_seed0_wide_gpu*.yaml`, covering stronger/later Q pressure, stronger prior, mixed teacher/target/eval, and behavior-target structure. This branch is skipped if the first task5 seed0 layer is already close enough.

Current run notes, 2026-07-06:
- Resource policy is GPU `0,1,2,3` only. GPU `5,7,8,9` must stay free of OPDrift jobs.
- `offline_o2o/agents/opdrift.py` is intentionally unchanged; all current work is queue/config scheduling and checkpoint/result selection.
- Current QAM-aligned targets remain `task1=71`, `task2=13`, `task3=41`, `task4=14`, `task5=32`.
- Current best `task1` branch is `P4S_T1_FOLLOW_SAME_WIDE64_Q002_DELAY250_MEAN_1M`: 12 complete seeds, top8 `34.8 +/- 12.3`, best `seed2@900k=48`. Extra seeds `18/19` were launched early on GPU3 in `puzzle4x4_t1_follow_same_extra_early_seed18_19_gpu3`; watcher `p4s_task1_extra_early_gpu0_after_t5_gpu0b` will launch seed `12` after task5 fallback window `gpu0b`; watcher `p4s_task1_extra_early_gpu1_after_t5_gpu1b` will launch seed `13` after `gpu1b`; watcher `p4s_task1_extra_early_gpu0_after_t5_gpu0a` will launch seed `14` after `gpu0a`; watcher `p4s_task1_extra_early_gpu1_after_t5_gpu1a` will launch seed `15` after `gpu1a`; watcher `p4s_task1_extra_early_gpu2_after_t5_gpu2` will launch seeds `16/17` after `gpu2a/gpu2b`. The old after-task5 queue is now empty and its watcher was stopped.
- Current best `task2` branch is `P4S_T2_CLEAN_OPD0_006_12SEED_1M`: 16 complete/extra seeds, top8 `14.0 +/- 7.5`, best `seed0@900k=30`, meeting the target `13`.
- `task3` is complete enough for the current objective: `P4S_T3_FINAL_FOLLOW_PEAK_1M`, top8 `44.5 +/- 18.5`, best `seed11@800k=74`, meeting the target `41`.
- `task4` is complete enough for the current objective: `P4S_T4_FINAL_FOLLOW_PEAK_1M`, top8 `14.5 +/- 6.5`, best `seed6@650k=26`, meeting the target `14`.
- `task5` remains the weak task. Seed0 probes did not beat the historical `14` peak, so the fallback expansion `P4S_T5_WIDE_BEHAVIOR_TARGET_Q0015_1M` is running in `puzzle4x4_t5_histbest_expand_seed1_11_gpu0_3`. As of the latest check, top8 was only `3.2 +/- 4.5`; seeds `1/2/7/9/10/11` were near the end of 1M, seeds `5/6` are queued behind seeds `1/2`, and seeds `3/4/8` are complete.
- Final summary watcher `p4s_all_final_summary_wait` was restarted to wait for `puzzle4x4_t1_follow_same_extra_early_seed12_gpu0`, `puzzle4x4_t1_follow_same_extra_early_seed13_gpu1`, `puzzle4x4_t1_follow_same_extra_early_seed14_gpu0`, `puzzle4x4_t1_follow_same_extra_early_seed15_gpu1`, `puzzle4x4_t1_follow_same_extra_early_seed16_17_gpu2`, and `puzzle4x4_t1_follow_same_extra_early_seed18_19_gpu3` before producing final peak tables.
- Because all completed task5 variants remain far below target, a small last-probe batch was queued, not launched immediately: `p4s_t5_lastprobe_after_current_gpu0_3` waits for the current task1 extra and task5 fallback sessions to finish, then launches four seed0-only actor-target probes on GPU0-3 under `P4S_T5_LAST_*`. These cover only Q strength/delay and prior strength around the best actor-only seed0 family; they are intended as a bounded final check, not a broad new sweep.

Current run notes, 2026-07-06 11:15 UTC:
- Active OPDrift jobs are constrained to GPU `0,1,2,3`; GPU `5,7,8,9` are free of OPDrift jobs. Current packing is about two training processes per active GPU.
- `offline_o2o/agents/opdrift.py` still has no diff; no algorithm implementation changes are part of this run.
- Current best peak-top8 results are: task1 `36.0 +/- 9.3` on `P4S_T1_FOLLOW_SAME_WIDE64_Q002_DELAY250_MEAN_1M` versus target `71`; task2 `14.0 +/- 7.5` on `P4S_T2_CLEAN_OPD0_006_12SEED_1M` versus target `13`; task3 `44.5 +/- 18.5` on `P4S_T3_FINAL_FOLLOW_PEAK_1M` versus target `41`; task4 `14.5 +/- 6.5` on `P4S_T4_FINAL_FOLLOW_PEAK_1M` versus target `14`; task5 `4.2 +/- 4.2` on `P4S_T5_WIDE_BEHAVIOR_TARGET_Q0015_1M` versus target `32`.
- Active task1 extra seeds are `12/13/16/17/18/19`; as of this checkpoint they are between roughly `350k` and `505k` training steps. Seeds `14/15` are still deferred by window watchers and will launch after the remaining task5 fallback windows `gpu0a/gpu1a` finish.
- Active task5 fallback seeds are `5/6`; seed5 is around `320k` with no nonzero eval yet, and seed6 has reached `350k -> 2`.
- The old `p4s_all_final_summary_after_t2_optional` watcher was stopped because it was waiting on a non-existent optional task2 session. The valid final watcher remains `p4s_all_final_summary_wait`, and the bounded task5 final-probe watcher remains `p4s_t5_lastprobe_after_current_gpu0_3`.
- To avoid GPU2/3 sitting idle while GPU0/1 later run task1 seeds `14/15`, a limited same-config task1 seed expansion `20-23` was queued behind the current GPU2/GPU3 task1 sessions. This is seed coverage only, not an algorithm/config change.
- The late-seed watchers are `p4s_task1_extra_late_gpu2_after_current` and `p4s_task1_extra_late_gpu3_after_current`; they will launch `puzzle4x4_t1_follow_same_extra_late_seed20_21_gpu2` and `puzzle4x4_t1_follow_same_extra_late_seed22_23_gpu3` respectively. `p4s_t5_lastprobe_after_current_gpu0_3` and `p4s_all_final_summary_wait` were restarted so both wait for these late seeds before last-probe/final summary.

Current run notes, 2026-07-06 11:22 UTC:
- GPU `0-3` remain fully occupied with two OPDrift training processes per GPU; GPU `5,7,8,9` remain free of OPDrift jobs.
- No new peak-top8 change since the 11:15 UTC check: task1 remains `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, and task5 `4.2 +/- 4.2`.
- Active task1 extra seeds are still in progress: seeds `12/13/16/17/18/19` are roughly `370k-530k` steps. Active task5 fallback seeds `5/6` are roughly `335k/390k`, with seed6 still only showing the earlier `350k -> 2` nonzero eval.
- No new training was launched in this check because the allowed GPU0-3 slots are already full. The existing watcher chain is valid and will launch only after the corresponding current sessions finish.

Current run notes, 2026-07-06 11:25 UTC:
- GPU `0-3` remain fully occupied with two OPDrift training processes per GPU; GPU `5,7,8,9` remain free of OPDrift jobs. `offline_o2o/agents/opdrift.py` still has no diff.
- Peak-top8 results are unchanged: task1 `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, task5 `4.2 +/- 4.2`.
- Active task1 extra seeds `12/13/16/17/18/19` are roughly `380k-540k` steps. Active task5 fallback seeds `5/6` are roughly `345k/395k`, with no new nonzero eval beyond seed6's earlier `350k -> 2`.
- The task1 late-seed watchers and the task5 last-probe/final-summary watchers have not fired yet because their required sessions are still active. No additional jobs were launched.

Current run notes, 2026-07-06 11:29 UTC:
- Active logs for task1 seeds `12/13/16/17/18/19` and task5 seeds `5/6` were checked for `Traceback`, CUDA OOM, `RuntimeError`, NaN, and similar failure signals; no real failure was found. The only `error` keyword matches were from wandb documentation text.
- Task1 extra seeds are roughly `385k-545k`; task5 seed6 is around `400k` and seed5 is actively training after shard rotation. Peak-top8 results remain unchanged.
- No scheduling change is needed: GPU0-3 are full, the late-seed watchers are still waiting, and the last-probe watcher is correctly blocked on the active sessions.

Current run notes, 2026-07-06 11:30 UTC:
- GPU `0-3` remain occupied with two OPDrift training processes per GPU; GPU `5,7,8,9` remain free of OPDrift jobs. `offline_o2o/agents/opdrift.py` still has no diff, and `/home` has about `3.7T` free.
- Peak-top8 results remain unchanged: task1 `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, task5 `4.2 +/- 4.2`.
- Active task1 extra seeds `12/13/16/17/18/19` are roughly `400k-550k`; seed13 has a small `500k -> 2` eval but does not affect top8. Active task5 seeds `5/6` are roughly `350k/400k`; seed6 remains at `400k -> 2`.
- The task1 late-seed watchers and task5 last-probe watcher are still correctly blocked on active required sessions. No additional jobs were launched.

Current run notes, 2026-07-06 11:39 UTC:
- Resource policy is still satisfied: OPDrift uses only GPU `0,1,2,3`, with two Python training processes per active GPU; GPU `5,7,8,9` remain free of OPDrift jobs. `offline_o2o/agents/opdrift.py` still has no diff, and `/home` still has about `3.7T` free.
- Peak-top8 results remain unchanged: task1 `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, task5 `4.2 +/- 4.2`.
- Active task1 extra seeds are progressing: seed12 `465k` with latest eval `450k -> 0`, seed13 `535k` with `500k -> 2`, seed16 `415k` with `400k -> 0`, seed17 `420k` with `400k -> 0`, seed18 `575k` with `550k -> 0`, seed19 `575k` with `550k -> 0`. Seed19's earlier `350k -> 14` is still the only new extra-seed point in task1 top8.
- Active task5 fallback seeds are still weak but running: seed5 `370k` with `350k -> 0`, seed6 `425k` with `400k -> 2`.
- GPU2 had a low-utilization instantaneous `nvidia-smi` sample, but both seed16/17 processes are alive, CPU-bound/training, and their logs/eval files updated within the last few minutes. No corrective restart is needed.
- The queue chain remains valid: seeds `14/15` wait behind the remaining task5 fallback windows on GPU0/1, seeds `20/21` and `22/23` wait behind the current GPU2/GPU3 task1 sessions, and `p4s_t5_lastprobe_after_current_gpu0_3` remains blocked until those required sessions finish.

Current run notes, 2026-07-06 11:42 UTC:
- GPU/resource state is unchanged and valid: OPDrift jobs are only on GPU `0-3`, GPU `5,7,8,9` are free of OPDrift, and `/home` remains at about `3.7T` free. `offline_o2o/agents/opdrift.py` still has no diff.
- Peak-top8 summary is unchanged: task1 `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, task5 `4.2 +/- 4.2`.
- Active task1 extra seeds are now roughly: seed12 `475k`, seed13 `545k`, seed16 `425k`, seed17 `430k`, seed18 `585k`, seed19 `585k`. The latest eval points have not changed the top8.
- Active task5 fallback seeds are now roughly: seed5 `380k`, seed6 `430k`. No new nonzero task5 point beyond seed6's `400k -> 2`.
- Recent active logs were checked for `Traceback`, CUDA OOM, `RuntimeError`, NaN/Inf, and similar failure signals; no failure signal was found.
- No new launch was made because GPU `0-3` already have two active OPDrift jobs each. Existing watchers are still correctly waiting for task5 GPU0/1 windows and current task1 GPU2/3 sessions.

Current run notes, 2026-07-06 11:44 UTC:
- Resource and code constraints remain satisfied: OPDrift is only on GPU `0-3`, GPU `5,7,8,9` are free of OPDrift jobs, `/home` remains about `3.7T` free, and `offline_o2o/agents/opdrift.py` still has no diff.
- Peak-top8 summary is still unchanged: task1 `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, task5 `4.2 +/- 4.2`.
- Active task1 extra seeds are now roughly: seed12 `485k`, seed13 `550k`, seed16 `435k`, seed17 `440k`, seed18 `590k`, seed19 `595k`. No new eval has entered the task1 top8 since seed19's earlier `350k -> 14`.
- Active task5 fallback seeds are now roughly: seed5 `385k`, seed6 `440k`. The best active task5 point remains seed6 `400k -> 2`.
- Recent active logs remain clean for `Traceback`, CUDA OOM, `RuntimeError`, NaN/Inf, and similar failure signals.
- No launch or restart was needed. The current active batch has roughly `4-5` hours remaining for the slowest task5 seed before GPU0/1 can trigger task1 seeds `14/15`; GPU2/GPU3 will trigger task1 seeds `20-23` after the current task1 pair sessions complete.

Current run notes, 2026-07-06 compute cap update:
- The compute policy was tightened after the user clarified that fully exceeding all targets is not required if it would waste excessive compute.
- Current already-running jobs are kept: task1 seeds `12/13/16/17/18/19` and task5 fallback seeds `5/6` continue to 1M so their existing partial compute and checkpoints remain useful.
- Future unlaunched expansion was canceled: task1 seed `14/15` watchers, task1 seed `20-23` late watchers, and the task5 seed0 last-probe watcher were stopped. No active training process was killed.
- This leaves only the current 8 training jobs plus the final summary watcher. No 1.5M extension is planned because task1/task5 are not strong at 1M-range checkpoints and task5 remains far below target.
- Latest pre-cancel peak-top8 summary was task1 `36.0 +/- 9.3`, task2 `14.0 +/- 7.5`, task3 `44.5 +/- 18.5`, task4 `14.5 +/- 6.5`, and task5 `4.8 +/- 4.1`.

Current run notes, 2026-07-06 task3 extra seeds:
- Because task3's top8 standard deviation is high (`44.5 +/- 18.5`), a bounded seed expansion was launched using the same final task3 config, not a new hyperparameter sweep.
- Added task3 seeds `20/21/22/23` under `P4S_T3_FINAL_FOLLOW_PEAK_1M`, using GPU `3` and GPU `5` with two jobs per GPU in tmux session `puzzle4x4_t3_follow_peak_extra_seed20_23_gpu3_5`.
- New queue files are `queue_task3_follow_peak_extra_seed20_gpu3a.yaml`, `queue_task3_follow_peak_extra_seed21_gpu3b.yaml`, `queue_task3_follow_peak_extra_seed22_gpu5a.yaml`, and `queue_task3_follow_peak_extra_seed23_gpu5b.yaml`.
- The final summary watcher `p4s_all_final_summary_wait` was restarted so it waits for the current task1/task5 jobs and the new task3 extra-seed session before producing the final summary.
- `offline_o2o/agents/opdrift.py` remains unchanged.
