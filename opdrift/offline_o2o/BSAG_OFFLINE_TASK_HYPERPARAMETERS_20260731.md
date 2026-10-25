# BSAG Offline 重要参数与 Task 配置

## 1. 范围

本文档依据最终故事版本
[26211_Search_Then_Drift_Behavi.pdf](../../26211_Search_Then_Drift_Behavi.pdf)
整理 BSAG 的主要超参数，并列出当前服务器已经完成或已有配置记录的 Offline RL task。

当前服务器包含：

| Benchmark | Task 范围 | 数量 |
|---|---|---:|
| OGBench | AntMaze-Large task1-5、AntMaze-Giant task1-5、HumanoidMaze-Medium task1-5、Puzzle-4x4 task1-5 | 20 |
| D4RL | 6 个 AntMaze-v2、Pen 的 human/cloned/expert、Door 的 human/cloned/expert | 12 |
| 合计 |  | 32 |

## 2. 核心参数

| 符号 | 含义 | 取值 |
|---|---|---:|
| \(N/K/K_{\mathrm{ctr}}\) | Search 候选池、正集合与 Contrast 集合大小 | 16/4/4 |
| \(\beta_{\mathrm{ref}}\) | 候选 refinement 相对移动预算 | 0.2 |
| \(\lambda_{\mathrm{ctr}}\) | Low-score contrast 权重 | 逐 task 设置，见下表 |
| \(\mathcal T\) | Drift kernel 温度集合 | \(\{0.02,0.05,0.2\}\) |
| \(\gamma\) | RL discount | 0.99 或 0.995 |
| Peak checkpoint | 最终结果采用的共同峰值训练步数 | 逐 task 设置，见下表 |

Search 使用行为 proposal，并始终保留数据集动作作为锚点。候选由双 critic 的逐点最小值排序，部署阶段只保留一步 actor。

## 3. OGBench 逐 Task 参数

表中只保留六项核心配置。Peak checkpoint 按同一评估步上的 top-8 seed
均值选择；不足 8 个 seed 的 task 使用全部已有 seed，并列时取更晚的步数。

| Task | \(N/K/K_{\mathrm{ctr}}\) | \(\beta_{\mathrm{ref}}\) | \(\lambda_{\mathrm{ctr}}\) | \(\mathcal T\) | Discount \(\gamma\) | Peak checkpoint |
|---|---:|---:|---:|---|---:|---:|
| antmaze-large task1 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 1.4M |
| antmaze-large task2 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 1.5M |
| antmaze-large task3 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 800k |
| antmaze-large task4 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 1.5M |
| antmaze-large task5 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 1.5M |
| antmaze-giant task1 | 16/4/4 | 0.2 | 0.009 | {0.02, 0.05, 0.2} | 0.995 | 1.5M |
| antmaze-giant task2 | 16/4/4 | 0.2 | 0.008 | {0.02, 0.05, 0.2} | 0.995 | 1.4M |
| antmaze-giant task3 | 16/4/4 | 0.2 | 0.009 | {0.02, 0.05, 0.2} | 0.995 | 1.0M |
| antmaze-giant task4 | 16/4/4 | 0.2 | 0.009 | {0.02, 0.05, 0.2} | 0.995 | 800k |
| antmaze-giant task5 | 16/4/4 | 0.2 | 0.008 | {0.02, 0.05, 0.2} | 0.995 | 800k |
| humanoidmaze-medium task1 | 16/4/4 | 0.2 | 0.009 | {0.02, 0.05, 0.2} | 0.995 | 1.5M |
| humanoidmaze-medium task2 | 16/4/4 | 0.2 | 0.006 | {0.02, 0.05, 0.2} | 0.995 | 700k |
| humanoidmaze-medium task3 | 16/4/4 | 0.2 | 0.006 | {0.02, 0.05, 0.2} | 0.995 | 900k |
| humanoidmaze-medium task4 | 16/4/4 | 0.2 | 0.006 | {0.02, 0.05, 0.2} | 0.995 | 200k |
| humanoidmaze-medium task5 | 16/4/4 | 0.2 | 0.006 | {0.02, 0.05, 0.2} | 0.995 | 900k |
| puzzle-4x4 task1 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 1.0M |
| puzzle-4x4 task2 | 16/4/4 | 0.2 | 0.006 | {0.02, 0.05, 0.2} | 0.99 | 950k |
| puzzle-4x4 task3 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 1.0M |
| puzzle-4x4 task4 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 700k |
| puzzle-4x4 task5 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 750k |

## 4. D4RL 逐 Task 参数

表中采用与 OGBench 相同的关键参数口径。

| Task | \(N/K/K_{\mathrm{ctr}}\) | \(\beta_{\mathrm{ref}}\) | \(\lambda_{\mathrm{ctr}}\) | \(\mathcal T\) | Discount \(\gamma\) | Peak checkpoint |
|---|---:|---:|---:|---|---:|---:|
| antmaze-umaze-v2 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 400k |
| antmaze-umaze-diverse-v2 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 200k |
| antmaze-medium-play-v2 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 500k |
| antmaze-medium-diverse-v2 | 16/4/4 | 0.2 | 0.030 | {0.02, 0.05, 0.2} | 0.99 | 500k |
| antmaze-large-play-v2 | 16/4/4 | 0.2 | 0.030 | {0.02, 0.05, 0.2} | 0.99 | 400k |
| antmaze-large-diverse-v2 | 16/4/4 | 0.2 | 0 | {0.02, 0.05, 0.2} | 0.99 | 200k |
| pen-human-v1 | 16/4/4 | 0.2 | 0.020 | {0.02, 0.05, 0.2} | 0.99 | 200k |
| pen-cloned-v1 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 100k |
| pen-expert-v1 | 16/4/4 | 0.2 | 0.020 | {0.02, 0.05, 0.2} | 0.99 | 500k |
| door-human-v1 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 200k |
| door-cloned-v1 | 16/4/4 | 0.2 | 0.010 | {0.02, 0.05, 0.2} | 0.99 | 100k |
| door-expert-v1 | 16/4/4 | 0.2 | 0.040 | {0.02, 0.05, 0.2} | 0.99 | 400k |

## 5. 其他服务器待补 Task

当前服务器没有以下最终 task 配置，后续可从其他服务器按相同表格格式补入：

| Benchmark | 待补范围 | 数量 |
|---|---|---:|
| OGBench | 另一组 HumanoidMaze task | 5 |
| OGBench | Scene | 5 |
| OGBench | 另一组 Puzzle task | 5 |
| OGBench | Cube | 15 |
| D4RL Adroit | Hammer human/cloned/expert | 3 |
| D4RL Adroit | Relocate human/cloned/expert | 3 |
| 合计 |  | 36 |

## 6. 数据来源

- 最终论文：[26211_Search_Then_Drift_Behavi.pdf](../../26211_Search_Then_Drift_Behavi.pdf)
- OGBench 运行记录：<code>exp/fql/ANTL_*</code>、<code>exp/fql/ANTG_*</code>、
  <code>exp/fql/HMM_*</code>、<code>exp/fql/P4S_*</code>
- D4RL 运行记录：<code>exp/fql/D4RL_AM_*_FINAL_*</code>、
  <code>exp/fql/D4RL_ADROIT_*_FINAL*</code>
