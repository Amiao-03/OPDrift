#!/usr/bin/env python3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'd4rl_antmaze'
GPU_SLOTS = ('0a', '1a', '2a', '3a', '5a', '0b', '1b', '2b', '3b', '5b')
CANDIDATES = (
    ('fqlstyle200', 'large_play_fqlstyle_seed0_500k.yaml', 200_000),
    ('hybrid300', 'large_play_hybrid50_seed0_500k.yaml', 300_000),
    ('opdstrong400', 'large_play_refine_opdstrong100_seed0_500k.yaml', 400_000),
)


def main() -> None:
    queues = {slot: [] for slot in GPU_SLOTS}
    run_index = 0
    for label, source_name, steps in CANDIDATES:
        source = (CONFIG_DIR / source_name).read_text()
        run_group = f'D4RL_AM_LARGE_PLAY_{label.upper()}_VAL_S8_15'
        config_name = f'large_play_{label}_validation.yaml'
        lines = []
        for line in source.splitlines():
            if line.startswith('name:'):
                line = f'name: d4rl_large_play_{label}_validation'
            elif line.startswith('run_group:'):
                line = f'run_group: {run_group}'
            elif line.startswith('offline_steps:'):
                line = f'offline_steps: {steps}'
            elif line.startswith('selection_policy:'):
                line = 'selection_policy: independent_seed_candidate_final_epoch'
            lines.append(line)
        (CONFIG_DIR / config_name).write_text('\n'.join(lines) + '\n')
        for seed in range(8, 16):
            slot = GPU_SLOTS[run_index % len(GPU_SLOTS)]
            queues[slot].append((f'{label}_s{seed:02d}', config_name, seed))
            run_index += 1

    for slot, runs in queues.items():
        lines = [f'name: d4rl_large_play_val_gpu{slot}', 'runs:']
        for label, config, seed in runs:
            lines.extend((f'  - label: {label}', f'    config: {config}', f'    seed: {seed}'))
        (CONFIG_DIR / f'queue_large_play_val_gpu{slot}.yaml').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
