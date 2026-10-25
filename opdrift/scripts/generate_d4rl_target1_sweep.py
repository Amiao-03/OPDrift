#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'd4rl_antmaze'
GPU_SLOTS = ('0a', '1a', '2a', '3a', '5a', '0b', '1b', '2b', '3b', '5b')
CANDIDATES = (
    ('medium_play_hybrid', 'medium_play_final_8seed_500k.yaml', 500_000),
    ('medium_diverse_opdstrong', 'medium_diverse_final_8seed_500k.yaml', 500_000),
    ('large_play_opdstrong', 'large_play_final_8seed_500k.yaml', 500_000),
    ('large_play_fqlstyle', 'large_play_fqlstyle_seed0_500k.yaml', 500_000),
    ('large_diverse_fqlstyle', 'large_diverse_final_8seed_500k.yaml', 500_000),
)


def main() -> None:
    queues = {slot: [] for slot in GPU_SLOTS}
    run_index = 0
    for label, source_name, steps in CANDIDATES:
        source = (CONFIG_DIR / source_name).read_text()
        run_group = f'D4RL_AM_TARGET1_{label.upper()}_S0_1'
        config_name = f'target1_{label}.yaml'
        lines = []
        inserted = False
        for line in source.splitlines():
            if line.startswith('name:'):
                line = f'name: d4rl_target1_{label}'
            elif line.startswith('run_group:'):
                line = f'run_group: {run_group}'
            elif line.startswith('offline_steps:'):
                line = f'offline_steps: {steps}'
            elif line.startswith('selection_policy:'):
                line = 'selection_policy: two_seed_target_num_samples_one_sweep'
            lines.append(line)
            if line.strip() == 'agent.target_action_source: actor':
                lines.append('  agent.target_num_samples: 1')
                inserted = True
        if not inserted:
            raise RuntimeError(f'No actor target source in {source_name}')
        (CONFIG_DIR / config_name).write_text('\n'.join(lines) + '\n')
        for seed in (0, 1):
            slot = GPU_SLOTS[run_index % len(GPU_SLOTS)]
            queues[slot].append((f'{label}_s{seed}', config_name, seed))
            run_index += 1

    for slot, runs in queues.items():
        lines = [f'name: d4rl_target1_sweep_gpu{slot}', 'runs:']
        for label, config, seed in runs:
            lines.extend((f'  - label: {label}', f'    config: {config}', f'    seed: {seed}'))
        (CONFIG_DIR / f'queue_target1_sweep_gpu{slot}.yaml').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
