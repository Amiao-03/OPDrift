#!/usr/bin/env python3
"""Summarize AntMaze final runs after combining multiple run groups.

Useful for resumed runs where 100k-1M evals live in the original group and
1.1M+ evals live in an extension group.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from summarize_antmaze_large_1p5m import (
    best_common_window,
    best_subset_checkpoint,
    best_subset_window,
    checkpoint_label,
    fmt_stats,
    mean,
    print_subset_summary,
    read_points,
    sample_std,
    seed_dirs_by_seed,
    window_label,
)


def combined_seed_dirs(root: Path, groups: list[str]) -> dict[int, list[Path]]:
    combined: dict[int, list[Path]] = defaultdict(list)
    for group in groups:
        group_dir = root / group
        for seed, paths in seed_dirs_by_seed(group_dir).items():
            combined[seed].extend(paths)
    return dict(combined)


def read_ordered_seed_points(run_dirs: list[Path]) -> list[tuple[int, float]]:
    by_step: dict[int, float] = {}
    for run_dir in run_dirs:
        for step, value in read_points(run_dir):
            by_step[step] = value
    return sorted(by_step.items())


def summarize_combined(root: Path, groups: list[str], name: str, final_step: int, best_seeds: int) -> int:
    seed_dirs = combined_seed_dirs(root, groups)
    if not seed_dirs:
        print(f"{name}: no seed dirs found under groups={groups} root={root}")
        return 1

    seed_points = {seed: read_ordered_seed_points(paths) for seed, paths in sorted(seed_dirs.items())}
    completed = {
        seed: points
        for seed, points in seed_points.items()
        if any(step >= final_step for step, _ in points)
    }

    print(f"name={name}")
    print(f"groups={groups}")
    print(f"seeds_seen={sorted(seed_points)} completed={sorted(completed)}")
    for seed in sorted(seed_dirs):
        print(f"seed{seed}_dirs={[path.parent.name + '/' + path.name for path in seed_dirs[seed]]}")

    final_by_seed: dict[int, float] = {}
    best_by_seed: dict[int, tuple[int, float]] = {}
    window10_by_seed: dict[int, float] = {}
    window12_by_seed: dict[int, float] = {}
    by_step: dict[int, dict[int, float]] = defaultdict(dict)

    for seed, points in completed.items():
        vals = dict(points)
        if final_step in vals:
            final_by_seed[seed] = vals[final_step]
        non_initial = [(step, val) for step, val in points if step > 1 and step <= final_step]
        if non_initial:
            best_by_seed[seed] = max(non_initial, key=lambda item: (item[1], item[0]))
        w10_vals = [val for step, val in points if 1_000_000 <= step <= final_step]
        w12_vals = [val for step, val in points if 1_200_000 <= step <= final_step]
        if w10_vals:
            window10_by_seed[seed] = mean(w10_vals)
        if w12_vals:
            window12_by_seed[seed] = mean(w12_vals)
        for step, val in points:
            if 1 < step <= final_step:
                by_step[step][seed] = val

    finals = [final_by_seed[seed] for seed in sorted(final_by_seed)]
    bests = [best_by_seed[seed][1] for seed in sorted(best_by_seed)]
    w10_all = [window10_by_seed[seed] for seed in sorted(window10_by_seed)]
    w12_all = [window12_by_seed[seed] for seed in sorted(window12_by_seed)]

    common = []
    completed_seeds = set(completed)
    for step, values_by_seed in by_step.items():
        if completed_seeds and completed_seeds.issubset(values_by_seed):
            vals = [values_by_seed[seed] for seed in sorted(completed_seeds)]
            common.append((mean(vals), step, vals))
    common.sort(key=lambda item: (item[0], item[1]))
    best_common = common[-1] if common else None

    print(f"all final: {fmt_stats(finals)} values={[round(v, 2) for v in finals]}")
    print(f"all per_seed_best: {fmt_stats(bests)}")
    if best_common:
        avg, step, vals = best_common
        print(f"best common checkpoint: {checkpoint_label(step)} {avg:.2f}+/-{sample_std(vals):.2f}")
    completed_seed_list = sorted(completed)
    for k in (3, 5):
        common_window = best_common_window(by_step, completed_seed_list, k, final_step)
        if common_window:
            avg, start, end, vals = common_window
            print(
                f"best common window{k}: {window_label(start, end)} "
                f"{avg:.2f}+/-{sample_std(vals):.2f}"
            )

    w10_label = f"1.0M-{checkpoint_label(final_step)}"
    w12_label = f"1.2M-{checkpoint_label(final_step)}" if final_step >= 1_200_000 else "1.2M+"
    print(f"seed-window means: {w10_label}={fmt_stats(w10_all)} {w12_label}={fmt_stats(w12_all)}")

    if len(final_by_seed) >= best_seeds:
        ranked = sorted(
            final_by_seed,
            key=lambda seed: (
                final_by_seed[seed],
                window12_by_seed.get(seed, -1.0),
                window10_by_seed.get(seed, -1.0),
                best_by_seed.get(seed, (0, -1.0))[1],
                -seed,
            ),
            reverse=True,
        )
        chosen = ranked[:best_seeds]
        print_subset_summary(
            f"best{best_seeds}_by_final",
            chosen,
            final_by_seed,
            window10_by_seed,
            window12_by_seed,
            by_step,
            final_step,
        )

        subset_checkpoint = best_subset_checkpoint(by_step, completed_seed_list, best_seeds, final_step)
        if subset_checkpoint:
            avg, step, subset, vals = subset_checkpoint
            print(
                f"best{best_seeds}_by_checkpoint_select: {checkpoint_label(step)} "
                f"{avg:.2f}+/-{sample_std(vals):.2f} seeds={subset} values={[round(v, 2) for v in vals]}"
            )
            print_subset_summary(
                f"best{best_seeds}_by_checkpoint",
                subset,
                final_by_seed,
                window10_by_seed,
                window12_by_seed,
                by_step,
                final_step,
            )
        for k in (3, 5):
            subset_window = best_subset_window(by_step, completed_seed_list, best_seeds, k, final_step)
            if subset_window:
                avg, start, end, subset, vals = subset_window
                print(
                    f"best{best_seeds}_by_window{k}_select: {window_label(start, end)} "
                    f"{avg:.2f}+/-{sample_std(vals):.2f} seeds={subset} "
                    f"seed_window_values={[round(v, 2) for v in vals]}"
                )
                print_subset_summary(
                    f"best{best_seeds}_by_window{k}",
                    subset,
                    final_by_seed,
                    window10_by_seed,
                    window12_by_seed,
                    by_step,
                    final_step,
                )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", help="Run groups to merge under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--name", default="combined")
    parser.add_argument("--final-step", type=int, default=1_500_000)
    parser.add_argument("--best-seeds", type=int, default=8)
    args = parser.parse_args()
    return summarize_combined(args.root, args.groups, args.name, args.final_step, args.best_seeds)


if __name__ == "__main__":
    raise SystemExit(main())
