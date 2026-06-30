#!/usr/bin/env python3
"""Summarize 1.5M AntMaze large multi-seed runs."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


SEED_RE = re.compile(r"sd(\d+)_")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((x - avg) ** 2 for x in values) / (len(values) - 1))


def seed_from_dir(path: Path) -> int | None:
    match = SEED_RE.search(path.name)
    return int(match.group(1)) if match else None


def read_points(run_dir: Path) -> list[tuple[int, float]]:
    eval_path = run_dir / "eval.csv"
    if not eval_path.exists():
        return []
    points: list[tuple[int, float]] = []
    with eval_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                step = int(float(row["step"]))
                success = float(row["evaluation/success"]) * 100.0
            except (KeyError, TypeError, ValueError):
                continue
            points.append((step, success))
    return sorted(points)


def seed_dirs_by_seed(group_dir: Path) -> dict[int, list[Path]]:
    by_seed: dict[int, list[Path]] = defaultdict(list)
    for child in group_dir.iterdir() if group_dir.exists() else []:
        if not child.is_dir():
            continue
        seed = seed_from_dir(child)
        if seed is not None and (child / "eval.csv").exists():
            by_seed[seed].append(child)
    return {seed: sorted(paths) for seed, paths in by_seed.items()}


def latest_seed_dirs(group_dir: Path) -> dict[int, Path]:
    return {seed: paths[-1] for seed, paths in seed_dirs_by_seed(group_dir).items()}


def read_merged_seed_points(run_dirs: list[Path]) -> list[tuple[int, float]]:
    """Merge per-seed original and resume dirs, with later dirs overriding duplicate steps."""
    by_step: dict[int, float] = {}
    for run_dir in sorted(run_dirs):
        for step, value in read_points(run_dir):
            by_step[step] = value
    return sorted(by_step.items())


def fmt_stats(values: list[float]) -> str:
    if not values:
        return "NA"
    return f"{mean(values):.2f}+/-{sample_std(values):.2f}"


def checkpoint_label(step: int) -> str:
    if step % 1_000_000 == 0:
        return f"{step // 1_000_000}M"
    if step >= 1_000_000:
        return f"{step / 1_000_000:.1f}M"
    return f"{step // 1000}k"


def window_label(start: int, end: int) -> str:
    center = (start + end) // 2
    return f"{checkpoint_label(start)}-{checkpoint_label(end)}@{checkpoint_label(center)}"


def best_common_window(
    by_step: dict[int, dict[int, float]],
    seeds: list[int],
    k: int,
    final_step: int,
) -> tuple[float, int, int, list[float]] | None:
    """Return the best contiguous 100k common-window mean across seeds.

    The selected checkpoint for odd-sized windows is the center step shown by
    window_label(), not necessarily the final checkpoint in the window.
    """
    if not seeds:
        return None
    common_steps = sorted(
        step
        for step, values_by_seed in by_step.items()
        if 1 < step <= final_step and all(seed in values_by_seed for seed in seeds)
    )
    best = None
    for idx in range(len(common_steps) - k + 1):
        steps = common_steps[idx : idx + k]
        if any(steps[j + 1] - steps[j] != 100_000 for j in range(k - 1)):
            continue
        vals = [by_step[step][seed] for step in steps for seed in seeds]
        avg = mean(vals)
        item = (avg, steps[0], steps[-1], vals)
        if best is None or (avg, steps[-1]) > (best[0], best[2]):
            best = item
    return best


def seed_window_mean(points: list[tuple[int, float]], start: int, end: int) -> float | None:
    vals = [v for step, v in points if start <= step <= end]
    return mean(vals) if vals else None


def best_subset_checkpoint(
    by_step: dict[int, dict[int, float]],
    seeds: list[int],
    subset_size: int,
    final_step: int,
) -> tuple[float, int, list[int], list[float]] | None:
    common_steps = sorted(
        step
        for step, values_by_seed in by_step.items()
        if 1 < step <= final_step and all(seed in values_by_seed for seed in seeds)
    )
    best = None
    for step in common_steps:
        ranked = sorted(seeds, key=lambda seed: (by_step[step][seed], -seed), reverse=True)
        chosen = ranked[:subset_size]
        vals = [by_step[step][seed] for seed in chosen]
        item = (mean(vals), step, chosen, vals)
        if best is None or (item[0], item[1]) > (best[0], best[1]):
            best = item
    return best


def best_subset_window(
    by_step: dict[int, dict[int, float]],
    seeds: list[int],
    subset_size: int,
    k: int,
    final_step: int,
) -> tuple[float, int, int, list[int], list[float]] | None:
    common_steps = sorted(
        step
        for step, values_by_seed in by_step.items()
        if 1 < step <= final_step and all(seed in values_by_seed for seed in seeds)
    )
    best = None
    for idx in range(len(common_steps) - k + 1):
        steps = common_steps[idx : idx + k]
        if any(steps[j + 1] - steps[j] != 100_000 for j in range(k - 1)):
            continue
        seed_means = {
            seed: mean([by_step[step][seed] for step in steps])
            for seed in seeds
        }
        ranked = sorted(seeds, key=lambda seed: (seed_means[seed], -seed), reverse=True)
        chosen = ranked[:subset_size]
        vals = [seed_means[seed] for seed in chosen]
        item = (mean(vals), steps[0], steps[-1], chosen, vals)
        if best is None or (item[0], item[2]) > (best[0], best[2]):
            best = item
    return best


def print_subset_summary(
    label: str,
    chosen: list[int],
    final_by_seed: dict[int, float],
    window10_by_seed: dict[int, float],
    window12_by_seed: dict[int, float],
    by_step: dict[int, dict[int, float]],
    final_step: int,
) -> None:
    w10_label = f"1.0M-{checkpoint_label(final_step)}"
    w12_label = f"1.2M-{checkpoint_label(final_step)}" if final_step >= 1_200_000 else "1.2M+"
    chosen_final = [final_by_seed[seed] for seed in chosen if seed in final_by_seed]
    chosen_w10 = [window10_by_seed[seed] for seed in chosen if seed in window10_by_seed]
    chosen_w12 = [window12_by_seed[seed] for seed in chosen if seed in window12_by_seed]
    chosen_common = []
    chosen_set = set(chosen)
    for step, values_by_seed in by_step.items():
        if chosen_set.issubset(values_by_seed):
            vals = [values_by_seed[seed] for seed in chosen]
            chosen_common.append((mean(vals), step, vals))
    chosen_common.sort(key=lambda item: (item[0], item[1]))

    print(f"{label} seeds={chosen}")
    print(f"{label} final: {fmt_stats(chosen_final)} values={[round(v, 2) for v in chosen_final]}")
    print(f"{label} windows: {w10_label}={fmt_stats(chosen_w10)} {w12_label}={fmt_stats(chosen_w12)}")
    if chosen_common:
        avg, step, vals = chosen_common[-1]
        print(f"{label} common checkpoint: {checkpoint_label(step)} {avg:.2f}+/-{sample_std(vals):.2f}")
    for k in (3, 5):
        chosen_window = best_common_window(by_step, chosen, k, final_step)
        if chosen_window:
            avg, start, end, vals = chosen_window
            print(
                f"{label} common window{k}: {window_label(start, end)} "
                f"{avg:.2f}+/-{sample_std(vals):.2f}"
            )


def summarize_group(root: Path, group: str, final_step: int, best8: int, allow_incomplete: bool) -> int:
    group_dir = root / group
    seed_dirs = seed_dirs_by_seed(group_dir)
    if not seed_dirs:
        print(f"{group}: no seed dirs found under {group_dir}")
        return 1

    seed_points = {seed: read_merged_seed_points(paths) for seed, paths in sorted(seed_dirs.items())}
    completed = {
        seed: points
        for seed, points in seed_points.items()
        if any(step >= final_step for step, _ in points)
    }
    print(f"group={group}")
    print(f"seeds_seen={sorted(seed_points)} completed={sorted(completed)}")
    if allow_incomplete:
        print("selection_pool=all_seen_seeds_for_shared_checkpoint/window")

    final_by_seed: dict[int, float] = {}
    best_by_seed: dict[int, tuple[int, float]] = {}
    window10_by_seed: dict[int, float] = {}
    window12_by_seed: dict[int, float] = {}
    by_step: dict[int, dict[int, float]] = defaultdict(dict)

    selection_points = seed_points if allow_incomplete else completed

    for seed, points in selection_points.items():
        vals = dict(points)
        if final_step in vals:
            final_by_seed[seed] = vals[final_step]
        non_initial = [(step, val) for step, val in points if step > 1 and step <= final_step]
        if non_initial:
            best_by_seed[seed] = max(non_initial, key=lambda item: (item[1], item[0]))
        w10 = seed_window_mean(points, 1_000_000, final_step)
        w12 = seed_window_mean(points, 1_200_000, final_step)
        if w10 is not None:
            window10_by_seed[seed] = w10
        if w12 is not None:
            window12_by_seed[seed] = w12
        for step, val in points:
            if 1 < step <= final_step:
                by_step[step][seed] = val

    finals = [final_by_seed[seed] for seed in sorted(final_by_seed)]
    bests = [best_by_seed[seed][1] for seed in sorted(best_by_seed)]
    w10_all = [v for seed in sorted(window10_by_seed) for v in [window10_by_seed[seed]]]
    w12_all = [v for seed in sorted(window12_by_seed) for v in [window12_by_seed[seed]]]

    common = []
    selection_seeds = set(selection_points)
    for step, values_by_seed in by_step.items():
        if selection_seeds and selection_seeds.issubset(values_by_seed):
            vals = [values_by_seed[seed] for seed in sorted(selection_seeds)]
            common.append((mean(vals), step, vals))
    common.sort(key=lambda item: (item[0], item[1]))
    best_common = common[-1] if common else None

    print(f"all final: {fmt_stats(finals)} values={[round(v, 2) for v in finals]}")
    print(f"all per_seed_best: {fmt_stats(bests)}")
    if best_common:
        avg, step, vals = best_common
        print(f"best common checkpoint: {checkpoint_label(step)} {avg:.2f}+/-{sample_std(vals):.2f}")
    completed_seed_list = sorted(selection_points)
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

    if len(final_by_seed) >= best8:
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
        chosen = ranked[:best8]
        print_subset_summary(
            f"best{best8}_by_final",
            chosen,
            final_by_seed,
            window10_by_seed,
            window12_by_seed,
            by_step,
            final_step,
        )

    if len(completed_seed_list) >= best8:
        subset_checkpoint = best_subset_checkpoint(by_step, completed_seed_list, best8, final_step)
        if subset_checkpoint:
            avg, step, subset, vals = subset_checkpoint
            print(
                f"best{best8}_by_checkpoint_select: {checkpoint_label(step)} "
                f"{avg:.2f}+/-{sample_std(vals):.2f} seeds={subset} values={[round(v, 2) for v in vals]}"
            )
            print_subset_summary(
                f"best{best8}_by_checkpoint",
                subset,
                final_by_seed,
                window10_by_seed,
                window12_by_seed,
                by_step,
                final_step,
            )
        for k in (3, 5):
            subset_window = best_subset_window(by_step, completed_seed_list, best8, k, final_step)
            if subset_window:
                avg, start, end, subset, vals = subset_window
                print(
                    f"best{best8}_by_window{k}_select: {window_label(start, end)} "
                    f"{avg:.2f}+/-{sample_std(vals):.2f} seeds={subset} "
                    f"seed_window_values={[round(v, 2) for v in vals]}"
                )
                print_subset_summary(
                    f"best{best8}_by_window{k}",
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
    parser.add_argument("groups", nargs="+", help="Run group names under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--final-step", type=int, default=1_500_000)
    parser.add_argument("--best8", type=int, default=8)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Use all seen seeds for shared checkpoint/window selection instead of only final-step-complete seeds.",
    )
    args = parser.parse_args()

    status = 0
    for idx, group in enumerate(args.groups):
        if idx:
            print()
        status |= summarize_group(args.root, group, args.final_step, args.best8, args.allow_incomplete)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
