#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_score(path: Path, epoch: int) -> float | None:
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open(newline='')))
    values = [
        float(row['evaluation/episode.normalized_return'])
        for row in rows
        if int(float(row['step'])) == epoch
    ]
    return values[-1] if values else None


def run_job(job: dict[str, object]) -> tuple[int, float]:
    out = Path(job['out'])
    existing = read_score(out, int(job['epoch']))
    if existing is not None:
        return int(job['seed']), existing
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix('.log').open('w') as stream:
        subprocess.run(
            [
                'bash', 'scripts/eval_d4rl_antmaze_checkpoint.sh',
                str(job['task']), str(job['seed']), str(job['restore_path']), str(out),
                str(job['samples']), str(job['episodes']), str(job['epoch']),
                str(job['agg']), str(job['source']),
            ],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    score = read_score(out, int(job['epoch']))
    if score is None:
        raise RuntimeError(f'Missing score in {out}')
    return int(job['seed']), score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--seed-start', type=int, default=8)
    parser.add_argument('--seed-end', type=int, default=15)
    parser.add_argument('--samples', type=int, default=1)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--agg', default='mean')
    parser.add_argument('--source', default='actor')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()

    group = ROOT / 'offline_o2o' / 'exp' / 'fql' / args.group
    jobs = []
    for seed in range(args.seed_start, args.seed_end + 1):
        checkpoints = sorted(group.glob(f'sd{seed:03d}_*/params_{args.epoch}.pkl'))
        if not checkpoints:
            raise FileNotFoundError(f'Missing {args.epoch} checkpoint for seed {seed}')
        jobs.append({
            'task': args.task,
            'seed': seed,
            'restore_path': checkpoints[-1].parent,
            'out': args.out_dir / f'{args.slug}_seed{seed}.csv',
            'samples': args.samples,
            'episodes': args.episodes,
            'epoch': args.epoch,
            'agg': args.agg,
            'source': args.source,
        })

    scores = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]
        for future in as_completed(futures):
            seed, score = future.result()
            scores[seed] = score
            print(f'seed={seed} score={score:.1f}', flush=True)
    values = [scores[seed] for seed in range(args.seed_start, args.seed_end + 1)]
    mean = sum(values) / len(values)
    std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
    summary = args.out_dir / 'summary.tsv'
    summary.write_text(f'{args.task}\t{len(values)}\t{mean:.3f}\t{std:.3f}\n')
    print(summary.read_text(), end='')


if __name__ == '__main__':
    main()
