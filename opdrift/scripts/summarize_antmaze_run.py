#!/usr/bin/env python3
"""Summarize one offline_o2o AntMaze run directory.

Usage:
  python scripts/summarize_antmaze_run.py offline_o2o/exp/fql/run/sd000_...
"""

import argparse
import csv
from pathlib import Path


TRAIN_KEYS = (
    'training/actor/actor_loss',
    'training/actor/drift_actor_loss',
    'training/actor/behavior_flow_loss',
    'training/actor/behavior_distill_loss',
    'training/actor/bc_loss',
    'training/actor/q_loss',
    'training/actor/q',
    'training/actor/delta_t',
    'training/actor/student_spread',
    'training/actor/bc_mse',
    'training/actor/anchor_pos_weight',
    'training/actor/bc_coef',
    'training/actor/drift_coef',
    'training/actor/q_coef',
    'training/actor/guidance_enabled',
    'training/actor/teacher/refine_enabled',
    'training/actor/teacher/refine_accept_rate',
    'training/actor/teacher/pool_adv_anchor',
    'training/actor/teacher/pool_q_std',
    'training/critic/critic_loss',
    'training/critic/next_action_reg',
    'training/critic/q_mean',
    'training/critic/q_min',
    'training/critic/q_max',
)

EVAL_KEYS = (
    'step',
    'evaluation/success',
    'evaluation/episode.return',
    'evaluation/episode.length',
    'evaluation/xy',
)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def fmt(value):
    if value in (None, ''):
        return 'NA'
    try:
        x = float(value)
    except ValueError:
        return value
    if abs(x) >= 100:
        return f'{x:.1f}'
    return f'{x:.4g}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()

    run_dir = args.run_dir
    eval_rows = read_csv(run_dir / 'eval.csv')
    train_rows = read_csv(run_dir / 'train.csv')

    print(f'run_dir={run_dir}')
    print(f'eval_rows={len(eval_rows)} train_rows={len(train_rows)}')

    if eval_rows:
        print('eval:')
        print('  ' + '  '.join(EVAL_KEYS))
        for row in eval_rows:
            print('  ' + '  '.join(fmt(row.get(k)) for k in EVAL_KEYS))

        successes = [
            float(row['evaluation/success'])
            for row in eval_rows
            if row.get('evaluation/success') not in (None, '')
        ]
        if successes:
            last = successes[-1]
            peak = max(successes)
            last3 = successes[-3:]
            print('eval_summary:')
            print(f'  last_success={fmt(last)} ({fmt(100.0 * last)} pct)')
            print(f'  peak_success={fmt(peak)} ({fmt(100.0 * peak)} pct)')
            print(f'  last3_mean_success={fmt(sum(last3) / len(last3))} ({fmt(100.0 * sum(last3) / len(last3))} pct)')

    if train_rows:
        row = train_rows[-1]
        print('last_train:')
        print(f'  step={fmt(row.get("step"))}')
        for key in TRAIN_KEYS:
            if key in row:
                print(f'  {key}={fmt(row.get(key))}')

        bad = []
        for i, row in enumerate(train_rows, start=1):
            for key, value in row.items():
                if value.lower() in {'nan', 'inf', '-inf'}:
                    bad.append((i, key, value))
        print(f'nan_or_inf={bool(bad)}')
        if bad:
            for i, key, value in bad[:10]:
                print(f'  row={i} key={key} value={value}')


if __name__ == '__main__':
    main()
