#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'd4rl_antmaze'
GPU_SLOTS = ('0a', '1a', '2a', '3a', '5a', '0b', '1b', '2b')
SEEDS = range(16, 24)


def main() -> None:
    config_name = 'medium_play_target1_validation.yaml'
    config = '''name: d4rl_medium_play_target1_validation
mode: opdrift-hybrid-driftbc-n01-d10
offline_task: d4rl-antmaze-medium-play-v2
default_seed: 16
run_group: D4RL_AM_MEDIUM_PLAY_TARGET1_VAL_S16_23
offline_steps: 500000
eval_interval: 100000
eval_episodes: 50
log_interval: 5000
save_interval: 100000
selection_metric: evaluation/episode.normalized_return
selection_policy: independent_eight_seed_fixed_epoch_validation_n32_deployment
agent_overrides:
  agent.q_agg: mean
  agent.actor_q_agg: mean
  agent.target_action_source: actor
  agent.target_num_samples: 1
  agent.eval_action_source: actor
  agent.eval_num_samples: 1
  agent.selection_q_agg: mean
  agent.opd_neg_weight: 0.01
  agent.behavior_distill_coef: 10.0
  agent.behavior_drift_coef: 0.1
  agent.drift_coef: 0.05
  agent.q_coef: 1.0
  agent.q_start_steps: 50000
  agent.refine_start_steps: 50000
  agent.normalize_q_loss: false
'''
    (CONFIG_DIR / config_name).write_text(config)

    for index, seed in enumerate(SEEDS):
        slot = GPU_SLOTS[index]
        queue = f'''name: d4rl_medium_play_target1_val_gpu{slot}
runs:
  - label: medium_play_target1_s{seed}
    config: {config_name}
    seed: {seed}
'''
        (CONFIG_DIR / f'queue_medium_play_target1_val_gpu{slot}.yaml').write_text(queue)


if __name__ == '__main__':
    main()
