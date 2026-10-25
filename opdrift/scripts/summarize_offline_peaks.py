#!/usr/bin/env python3
"""Summarize offline RL runs by single-checkpoint peak metrics.

This script is intentionally generic enough for the current puzzle-4x4 QAM-
aligned workflow:

* seed0 tuning: rank variants by the best intermediate checkpoint peak.
* final 12-seed runs: choose the best K seed+checkpoint combinations and
  report their mean/std.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config


def label(step: int) -> str:
    if step >= 1_000_000:
        value = step / 1_000_000
        return f"{value:.1f}M" if step % 1_000_000 else f"{int(value)}M"
    if step >= 1_000:
        return f"{step // 1000}k"
    return str(step)


def parse_seed(run_dir: Path) -> int | None:
    name = run_dir.name
    if not name.startswith("sd"):
        return None
    digits = []
    for char in name[2:]:
        if char.isdigit():
            digits.append(char)
        else:
            break
    if not digits:
        return None
    return int("".join(digits))


def run_dirs_by_seed(group_dir: Path) -> dict[int, list[Path]]:
    grouped: dict[int, list[Path]] = {}
    for run_dir in sorted(group_dir.glob("sd*_*")):
        if not run_dir.is_dir():
            continue
        seed = parse_seed(run_dir)
        if seed is None:
            continue
        grouped.setdefault(seed, []).append(run_dir)
    return grouped


def latest_runs_by_seed(group_dir: Path) -> dict[int, Path]:
    return {seed: run_dirs[-1] for seed, run_dirs in run_dirs_by_seed(group_dir).items() if run_dirs}


def run_dir_with_checkpoint(run_dirs: Iterable[Path], step: int) -> Path | None:
    for run_dir in reversed(list(run_dirs)):
        if (run_dir / f"params_{step}.pkl").exists():
            return run_dir
    return None


def read_points(
    run_dir: Path | Iterable[Path],
    metric: str,
    scale: float,
    min_step: int,
    secondary_metric: str = "evaluation/episode.return",
    secondary_scale: float = 1.0,
) -> list[tuple[int, float, float]]:
    run_dirs = [run_dir] if isinstance(run_dir, Path) else list(run_dir)
    merged: dict[int, tuple[int, float, float]] = {}
    for one_run_dir in run_dirs:
        eval_path = one_run_dir / "eval.csv"
        if not eval_path.exists():
            continue
        with eval_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    step = int(float(row["step"]))
                    value = float(row[metric]) * scale
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    secondary_value = float(row[secondary_metric]) * secondary_scale
                except (KeyError, TypeError, ValueError):
                    secondary_value = float("-inf")
                if step >= min_step:
                    merged[step] = (step, value, secondary_value)
    return [merged[step] for step in sorted(merged)]


def peak_point(points: list[tuple[int, float, float]]) -> tuple[int, float, float] | None:
    if not points:
        return None
    return max(points, key=lambda item: (item[1], item[0], item[2]))


def final_point(points: list[tuple[int, float, float]], final_step: int) -> tuple[int, float, float] | None:
    if not points:
        return None
    exact = [item for item in points if item[0] == final_step]
    if exact:
        return exact[-1]
    return points[-1]


def mean_std(values: list[float]) -> tuple[float, float] | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(var)


def fmt_point(point: tuple[int, float, float] | None) -> str:
    if point is None:
        return "NA"
    step, value = point[0], point[1]
    return f"{label(step)}:{value:.1f}"


def fmt_stats(stats: tuple[float, float] | None) -> str:
    if stats is None:
        return "NA"
    mean, std = stats
    return f"{mean:.1f}+/-{std:.1f}"


def queue_group_names(config_dir: Path, queue_glob: str) -> set[str]:
    groups: set[str] = set()
    for queue_path in sorted(config_dir.glob(queue_glob)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            groups.add(str(cfg["run_group"]))
    return groups


def load_baseline(path: Path | None, task: int | None) -> dict | None:
    if path is None or task is None or not path.exists():
        return None
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                row_task = int(row["task"])
            except (KeyError, TypeError, ValueError):
                continue
            if row_task == task:
                return row
    return None


def score_from_summary(summary: dict, sort_key: str) -> tuple[float, int]:
    if sort_key == "topk_mean":
        stats = summary["topk_stats"]
        if stats is None:
            return (-1e18, -1, -1e18)
        peak = summary["peak"]
        peak_step = peak[0] if peak else -1
        peak_secondary = peak[2] if peak and len(peak) > 2 else -1e18
        return (stats[0], peak_step, peak_secondary)
    peak = summary["peak"]
    if peak is None:
        return (-1e18, -1, -1e18)
    peak_secondary = peak[2] if len(peak) > 2 else -1e18
    return (peak[1], peak[0], peak_secondary)


def summarize_group(
    group_dir: Path,
    metric: str,
    scale: float,
    min_step: int,
    final_step: int,
    top_k: int,
) -> dict | None:
    runs_by_seed = run_dirs_by_seed(group_dir)
    seed_rows = []
    for seed, run_dirs in sorted(runs_by_seed.items()):
        points = read_points(run_dirs, metric, scale, min_step)
        if not points:
            continue
        peak = peak_point(points)
        if peak is None:
            continue
        peak_run_dir = run_dir_with_checkpoint(run_dirs, peak[0]) or run_dirs[-1]
        seed_rows.append(
            {
                "seed": seed,
                "run_dir": run_dirs[-1],
                "run_dirs": run_dirs,
                "peak_run_dir": peak_run_dir,
                "peak": peak,
                "final": final_point(points, final_step),
                "last": points[-1],
                "num_points": len(points),
            }
        )
    if not seed_rows:
        return None

    seed_rows.sort(key=lambda row: (row["peak"][1], row["peak"][0], row["peak"][2], -row["seed"]), reverse=True)
    peak = seed_rows[0]["peak"]
    final_stats = mean_std([row["final"][1] for row in seed_rows if row["final"] is not None])
    peak_stats = mean_std([row["peak"][1] for row in seed_rows])
    top_rows = seed_rows[: min(top_k, len(seed_rows))]
    topk_stats = mean_std([row["peak"][1] for row in top_rows])

    return {
        "group": group_dir.name,
        "num_seeds": len(seed_rows),
        "peak": peak,
        "peak_seed": seed_rows[0]["seed"],
        "final_stats": final_stats,
        "peak_stats": peak_stats,
        "topk_stats": topk_stats,
        "top_rows": top_rows,
        "seed_rows": seed_rows,
        "latest_step": max(row["last"][0] for row in seed_rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+", help="Group names or glob patterns under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--queue-glob", default=None, help="Filter groups to the run_group values present in these queues.")
    parser.add_argument("--metric", default="evaluation/success")
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--min-step", type=int, default=2, help="Ignore points before this step.")
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--sort-key", choices=("peak", "topk_mean"), default="peak")
    parser.add_argument("--show-top", type=int, default=8, help="How many top seed+checkpoint combos to print.")
    parser.add_argument("--baseline-csv", type=Path, default=None)
    parser.add_argument("--baseline-task", type=int, choices=(1, 2, 3, 4, 5), default=None)
    args = parser.parse_args()

    allowed_groups: set[str] | None = None
    if args.config_dir is not None and args.queue_glob is not None:
        allowed_groups = queue_group_names(args.config_dir, args.queue_glob)

    baseline = load_baseline(args.baseline_csv, args.baseline_task)

    group_dirs: list[Path] = []
    for pattern in args.patterns:
        matches = sorted(args.root.glob(pattern))
        if not matches:
            candidate = args.root / pattern
            matches = [candidate] if candidate.exists() else []
        for match in matches:
            if match.is_dir():
                group_dirs.append(match)
    if allowed_groups is not None:
        group_dirs = [group_dir for group_dir in group_dirs if group_dir.name in allowed_groups]
    group_dirs = sorted(dict.fromkeys(group_dirs))

    summaries = []
    for group_dir in group_dirs:
        summary = summarize_group(
            group_dir,
            metric=args.metric,
            scale=args.scale,
            min_step=args.min_step,
            final_step=args.final_step,
            top_k=args.top_k,
        )
        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda row: score_from_summary(row, args.sort_key), reverse=True)

    if baseline is not None:
        try:
            print(
                "baseline="
                f"task{baseline['task']} {baseline['best_method']} "
                f"best={float(baseline['best_mean']):.1f}"
            )
        except (KeyError, TypeError, ValueError):
            pass

    print(
        f"{'rank':>4} {'variant':<42} {'seeds':>5} {'latest':>7} "
        f"{'peak':>12} {'topk':>14} {'all_peak':>14} {'all_final':>14} {'vs_best':>8}"
    )
    for idx, summary in enumerate(summaries, start=1):
        peak = summary["peak"]
        score = peak[1] if args.sort_key == "peak" and peak is not None else (
            summary["topk_stats"][0] if summary["topk_stats"] is not None else float("nan")
        )
        vs_best = "NA"
        if baseline is not None:
            try:
                best_mean = float(baseline["best_mean"])
                vs_best = f"{score - best_mean:+.1f}"
            except (KeyError, TypeError, ValueError):
                pass
        print(
            f"{idx:>4} {summary['group']:<42} {summary['num_seeds']:>5} "
            f"{label(summary['latest_step']):>7} "
            f"{('s%02d@%s:%0.1f' % (summary['peak_seed'], label(peak[0]), peak[1])) if peak else 'NA':>12} "
            f"{fmt_stats(summary['topk_stats']):>14} {fmt_stats(summary['peak_stats']):>14} "
            f"{fmt_stats(summary['final_stats']):>14} {vs_best:>8}"
        )
        top_rows = summary["top_rows"][: max(0, args.show_top)]
        if top_rows:
            members = ", ".join(
                f"s{row['seed']:02d}@{label(row['peak'][0])}:{row['peak'][1]:.1f}" for row in top_rows
            )
            print(f"     top{len(top_rows)} {members}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
