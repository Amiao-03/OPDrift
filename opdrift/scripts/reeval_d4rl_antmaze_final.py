#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / 'offline_o2o' / 'exp' / 'fql'
WINNERS = ROOT / 'configs' / 'd4rl_antmaze' / 'winner_manifest.json'


def read_score(path: Path, epoch: int) -> float | None:
    if not path.exists():
        return None
    with path.open(newline='') as file:
        rows = list(csv.DictReader(file))
    values = [
        float(row['evaluation/episode.normalized_return'])
        for row in rows
        if int(float(row['step'])) == epoch
    ]
    return values[-1] if values else None


def run_job(job: dict[str, object]) -> tuple[str, int, float]:
    out = Path(job['out'])
    existing = read_score(out, int(job['epoch']))
    if existing is not None:
        return str(job['slug']), int(job['seed']), existing

    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix('.log')
    command = [
        'bash',
        'scripts/eval_d4rl_antmaze_checkpoint.sh',
        f"d4rl-{job['env_name']}",
        str(job['seed']),
        str(job['restore_path']),
        str(out),
        str(job['num_samples']),
        str(job['episodes']),
        str(job['epoch']),
    ]
    with log.open('w') as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    score = read_score(out, int(job['epoch']))
    if score is None:
        raise RuntimeError(f'Missing 500K score in {out}')
    return str(job['slug']), int(job['seed']), score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-samples', type=int, default=8)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--epoch', type=int, default=500_000)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'run_logs' / 'd4rl_antmaze_evaln8')
    parser.add_argument('--slugs', nargs='*')
    args = parser.parse_args()

    winners = json.loads(WINNERS.read_text())
    if args.slugs:
        selected = set(args.slugs)
        winners = [winner for winner in winners if winner['slug'] in selected]
        missing = selected - {winner['slug'] for winner in winners}
        if missing:
            raise ValueError(f'Unknown slugs: {sorted(missing)}')
    jobs = []
    for winner in winners:
        group = EXP_ROOT / winner['final_run_group']
        for seed in range(8):
            candidates = sorted(group.glob(f'sd{seed:03d}_*/params_{args.epoch}.pkl'))
            if not candidates:
                raise FileNotFoundError(
                    f'Missing checkpoint {args.epoch} for {winner["env_name"]} seed {seed}'
                )
            jobs.append({
                'slug': winner['slug'],
                'env_name': winner['env_name'],
                'seed': seed,
                'restore_path': candidates[-1].parent,
                'out': args.out_dir / f"{winner['slug']}_seed{seed}.csv",
                'num_samples': args.num_samples,
                'episodes': args.episodes,
                'epoch': args.epoch,
            })

    results: dict[str, dict[int, float]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]
        for future in as_completed(futures):
            slug, seed, score = future.result()
            results.setdefault(slug, {})[seed] = score
            print(f'{slug} seed={seed} score={score:.1f}', flush=True)

    summary_path = args.out_dir / 'summary.tsv'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open('w') as file:
        file.write('environment\tseeds\tmean\tstd\tbest_baseline\tfql\n')
        for winner in winners:
            scores = [results[winner['slug']][seed] for seed in range(8)]
            mean = sum(scores) / len(scores)
            variance = sum((score - mean) ** 2 for score in scores) / len(scores)
            line = (
                f"{winner['env_name']}\t8/8\t{mean:.3f}\t{variance ** 0.5:.3f}\t"
                f"{winner['best_reported_baseline']:.1f}\t{winner['fql_score']:.1f}"
            )
            print(line)
            file.write(line + '\n')


if __name__ == '__main__':
    main()
