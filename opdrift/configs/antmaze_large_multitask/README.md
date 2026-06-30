# AntMaze Large Multitask Sweep

Scope: `antmaze-large-navigate-singletask-task1-v0` through `task5-v0`.

FQL center from `/root/yyy/zym/FQL/fql/README.md`:
`--agent.q_agg=min --agent.alpha=10` for all five antmaze-large navigate tasks.
OPDrift-DBP maps that center to `behavior_distill_coef=10`, raw Q loss,
`q_coef` around 1, and the task1-proven DriftingModel/DBP + OPD backbone.

Seed0 tuning protocol:
- 1.5M offline updates.
- eval/save every 100k, 50 eval episodes.
- select by best intermediate checkpoint and best contiguous 3/5 checkpoint window for development.
- window labels use `start-end@center`; the center checkpoint is the adopted intermediate step.
- keep 1M last-3 separate for paper/FQL comparison.

First sweep logic:
- BD010/BD015/BD012/BD008 cover behavior drift prior strength.
- N008/N012 cover OPD negative weight around task1 best N01.
- D8/D12 cover FQL alpha=10 neighborhood in DBP distillation units.
- Q075 and DELAY100 are stability tests motivated by previous cube O2O tuning.
- REF015 tests a smaller OPD refinement radius for harder goals.

After seed0 per-task selection, freeze one config per task and run seeds 0-15.
Report all-16 and top8-of-16 separately. For top8, report at least:
`best8_by_final`, `best8_by_checkpoint`, `best8_by_window3`, and `best8_by_window5`;
the window-selected top8 is the protocol-aligned result when the adopted step is
chosen from the best intermediate window rather than fixed at 1.5M.
