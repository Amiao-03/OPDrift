#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'd4rl_antmaze'
SLOTS = ('0a', '1a', '2a', '3a', '5a', '0b')
VARIANTS = (
    ('alpha5', 5.0, 1.0),
    ('alpha10', 10.0, 1.0),
    ('qhalf', 3.0, 0.5),
)


def main() -> None:
    queues = {slot: [] for slot in SLOTS}
    for index, (variant, alpha, q_coef) in enumerate(VARIANTS):
        config_name = f'large_play_target1_{variant}_sweep.yaml'
        group = f'D4RL_AM_LARGE_PLAY_TARGET1_{variant.upper()}_S0_1'
        config = f'''name: d4rl_large_play_target1_{variant}_sweep
mode: opdrift-fqlstyle
offline_task: d4rl-antmaze-large-play-v2
default_seed: 0
run_group: {group}
offline_steps: 400000
eval_interval: 100000
eval_episodes: 50
log_interval: 5000
save_interval: 100000
selection_metric: evaluation/episode.normalized_return
selection_policy: two_seed_target1_hyperparameter_sweep
agent_overrides:
  agent.q_agg: mean
  agent.actor_q_agg: mean
  agent.target_action_source: actor
  agent.target_num_samples: 1
  agent.eval_action_source: actor
  agent.eval_num_samples: 1
  agent.selection_q_agg: mean
  agent.behavior_distill_coef: {alpha}
  agent.q_coef: {q_coef}
  agent.q_start_steps: 0
  agent.normalize_q_loss: false
'''
        (CONFIG_DIR / config_name).write_text(config)
        for seed in (0, 1):
            slot = SLOTS[index * 2 + seed]
            queues[slot].append((f'{variant}_s{seed}', config_name, seed))

    for slot, runs in queues.items():
        queue = [f'name: d4rl_large_play_target1_alpha_sweep_gpu{slot}', 'runs:']
        for label, config_name, seed in runs:
            queue.extend((f'  - label: {label}', f'    config: {config_name}', f'    seed: {seed}'))
        (CONFIG_DIR / f'queue_large_play_target1_alpha_sweep_gpu{slot}.yaml').write_text('\n'.join(queue) + '\n')


if __name__ == '__main__':
    main()
