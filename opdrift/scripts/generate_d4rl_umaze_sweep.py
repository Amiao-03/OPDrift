#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'd4rl_antmaze'
GPU_SLOTS = ('0a', '1a', '2a', '3a', '5a', '0b', '1b', '2b', '3b', '5b')
TASKS = (
    ('umaze', 'antmaze-umaze-v2', 400_000),
    ('umaze_diverse', 'antmaze-umaze-diverse-v2', 200_000),
)
VARIANTS = (
    ('target1', 10.0, 1.0, 0),
    ('alpha5', 5.0, 1.0, 0),
    ('alpha20', 20.0, 1.0, 0),
    ('qhalf', 10.0, 0.5, 0),
    ('qdelay50', 10.0, 1.0, 50_000),
)


def main() -> None:
    queues = {slot: [] for slot in GPU_SLOTS}
    run_index = 0
    for slug, env_name, steps in TASKS:
        for variant, alpha, q_coef, q_start in VARIANTS:
            run_group = f'D4RL_AM_{slug.upper()}_SWEEP_{variant.upper()}_S0_1'
            config_name = f'{slug}_sweep_{variant}.yaml'
            text = f'''name: d4rl_{slug}_sweep_{variant}
mode: opdrift-fqlstyle
offline_task: d4rl-{env_name}
default_seed: 0
run_group: {run_group}
offline_steps: {steps}
eval_interval: 100000
eval_episodes: 50
log_interval: 5000
save_interval: 100000
selection_metric: evaluation/episode.normalized_return
selection_policy: two_seed_final_epoch_sweep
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
  agent.q_start_steps: {q_start}
  agent.normalize_q_loss: false
'''
            (CONFIG_DIR / config_name).write_text(text)
            for seed in (0, 1):
                slot = GPU_SLOTS[run_index % len(GPU_SLOTS)]
                queues[slot].append((f'{slug}_{variant}_s{seed}', config_name, seed))
                run_index += 1

    for slot, runs in queues.items():
        lines = [f'name: d4rl_umaze_sweep_gpu{slot}', 'runs:']
        for label, config, seed in runs:
            lines.extend((f'  - label: {label}', f'    config: {config}', f'    seed: {seed}'))
        (CONFIG_DIR / f'queue_umaze_sweep_gpu{slot}.yaml').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
