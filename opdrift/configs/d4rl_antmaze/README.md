# D4RL AntMaze OPDrift experiments

This directory contains the FQL-aligned OPDrift pipeline for:

- `antmaze-umaze-v2`
- `antmaze-umaze-diverse-v2`
- `antmaze-medium-play-v2`
- `antmaze-medium-diverse-v2`
- `antmaze-large-play-v2`
- `antmaze-large-diverse-v2`

Protocol:

- 500K offline gradient steps.
- 50 evaluation episodes every 100K steps.
- Hyperparameters are selected using the final 500K epoch, not an intermediate peak.
- Four seed-0 variants are evaluated per environment: FQL-style, the proven OPDrift hybrid, stronger delayed behavior support, and normalized-Q guidance.
- If the best initial seed-0 score is below 95% of the strongest published baseline, three additional refinement variants are launched automatically.
- The best seed-0 variant for each environment is automatically expanded to seeds 0-7.
- GPU workers use physical GPUs 0, 1, 2, 3, and 5, with two queue workers per GPU.

Published comparison targets from FQL Table 3:

| Environment | Best reported | FQL |
|---|---:|---:|
| antmaze-umaze-v2 | 98 | 96 |
| antmaze-umaze-diverse-v2 | 89 | 89 |
| antmaze-medium-play-v2 | 90 | 78 |
| antmaze-medium-diverse-v2 | 85 | 71 |
| antmaze-large-play-v2 | 84 | 84 |
| antmaze-large-diverse-v2 | 83 | 83 |

Launch the complete tuning and final-seed pipeline with:

```bash
OPDRIFT_CONDA_ENV=opdrift bash scripts/launch_d4rl_antmaze_pipeline.sh
```

The tuning session is `d4rl_antmaze_seed0_tune`. The watcher session is
`d4rl_antmaze_pipeline_watch`; after tuning, it creates `winner_manifest.json`,
launches `d4rl_antmaze_final_8seed`, and writes the final summary to
`run_logs/queues/launchers/d4rl_antmaze_pipeline.log`.
