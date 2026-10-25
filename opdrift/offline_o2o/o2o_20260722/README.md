# D4RL Offline-to-Online 2M 实验（2026-07-22）

## 固定协议

- 任务：六个 D4RL AntMaze 任务，以及 `pen-cloned-v1`、`door-cloned-v1`。
- 每个任务固定运行 8 个已有 Offline seed；不在运行前或运行中按 Offline 分数筛 seed。
- 总训练步数为 2,000,000：Offline 到 1,000,000 步、随后 Online 到 2,000,000 步。
- 历史 Offline checkpoint 存在时，从其 `restore_epoch` 接续：先补足到 1,000,000 Offline 步，再执行 1,000,000 Online 步。
- 每 100,000 个总训练步保存与评估一次；`per_run_trajectories.tsv` 保留每个 run 的完整指标轨迹。
- 最终比较仅使用总步数 2,000,000 的评估分数：在同一任务 8 个 seed 中选分数最高的 4 个，报告 `mean ± sample std` 及 10,000 次 percentile bootstrap 95% CI。
- Online 默认使用初始 Offline 数据加新增在线转换的 replay buffer（`balanced_sampling=0`），不改变既有算法参数。

## 已固定的 Offline 参数与恢复点

| Task | Offline source group | Seeds | Restore epoch |
|---|---|---|---:|
| `antmaze-umaze-v2` | `D4RL_AM_UMAZE_ALPHA5_VAL_S16_23` | 16–23 | 400,000 |
| `antmaze-umaze-diverse-v2` | `D4RL_AM_UMAZE_DIVERSE_ALPHA5_VAL_S16_23` | 16–23 | 200,000 |
| `antmaze-medium-play-v2` | `D4RL_AM_MEDIUM_PLAY_FINAL_8SEED_500K` | 0–7 | 500,000 |
| `antmaze-medium-diverse-v2` | `D4RL_AM_MEDIUM_DIVERSE_FINAL_8SEED_500K` | 0–7 | 500,000 |
| `antmaze-large-play-v2` | `D4RL_AM_LARGE_PLAY_TARGET1_VAL_S16_23` | 16–23 | 500,000 |
| `antmaze-large-diverse-v2` | `D4RL_AM_LARGE_DIVERSE_EARLYSTOP_VAL_S8_15` | 8–15 | 200,000 |
| `pen-cloned-v1` | `D4RL_ADROIT_PEN_CLONED_LOW_DISTILL_FINAL12_500K` | 1–8 | 500,000 |
| `door-cloned-v1` | `D4RL_ADROIT_DOOR_CLONED_LOW_DISTILL_FINAL12_500K` | 1–8 | 500,000 |

## 结果产物

- `results/per_run_trajectories.tsv`：每个 seed 在每个评估步的指标轨迹；恢复前是历史 Offline 轨迹，恢复后包含补足 Offline 与 Online 阶段。
- `results/top4_trajectory.tsv`：每个任务、每个共同评估步的 Top-4-of-8 汇总轨迹与 95% CI。
- `results/final_2m_top4.tsv`：只在 2M 总步的 Online 末尾进行 Top-4-of-8 选择的最终报告表。

生成与汇总：

```bash
cd /home/ynzhang/Miao_Model/OPDrift/opdrift
/home/ynzhang/miniconda3/envs/fql/bin/python offline_o2o/o2o_20260722/generate.py
/home/ynzhang/miniconda3/envs/fql/bin/python offline_o2o/o2o_20260722/summarize.py
```
