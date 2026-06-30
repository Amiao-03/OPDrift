#!/usr/bin/env python3
"""Summarize robust AntMaze tuning runs.

The default comparison metric is now the best single checkpoint. Window means
can still be shown as auxiliary diagnostics with --include-windows.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def parse_seeds(raw: str) -> list[int]:
    out: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            out.extend(range(int(start_s), int(end_s) + 1))
        else:
            out.append(int(item))
    return sorted(dict.fromkeys(out))


def read_points(run_dir: Path) -> dict[int, float]:
    eval_path = run_dir / "eval.csv"
    if not eval_path.exists():
        return {}
    points: dict[int, float] = {}
    with eval_path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                step = int(float(row["step"]))
                value = float(row["evaluation/success"]) * 100.0
            except (KeyError, TypeError, ValueError):
                continue
            if step > 1:
                points[step] = value
    return dict(sorted(points.items()))


def latest_seed_dir(group_dir: Path, seed: int) -> Path | None:
    dirs = sorted(group_dir.glob(f"sd{seed:03d}_*"))
    valid = [path for path in dirs if (path / "eval.csv").exists()]
    return valid[-1] if valid else None


def label(step: int) -> str:
    if step >= 1_000_000:
        return f"{step / 1_000_000:.1f}M"
    return f"{step // 1000}k"


def contiguous_windows(steps: list[int], width: int) -> list[list[int]]:
    windows = []
    for idx in range(len(steps) - width + 1):
        window = steps[idx : idx + width]
        if all(window[j + 1] - window[j] == 100_000 for j in range(width - 1)):
            windows.append(window)
    return windows


def best_seed_window(points: dict[int, float], width: int) -> tuple[float, list[int]] | None:
    best = None
    steps = sorted(points)
    for window in contiguous_windows(steps, width):
        avg = sum(points[step] for step in window) / width
        if best is None or (avg, window[-1]) > (best[0], best[1][-1]):
            best = (avg, window)
    return best


def best_seed_checkpoint(points: dict[int, float]) -> tuple[float, int] | None:
    candidates = [(step, value) for step, value in points.items() if step > 1]
    if not candidates:
        return None
    step, value = max(candidates, key=lambda item: (item[1], item[0]))
    return value, step


def best_shared_checkpoint(curves: dict[int, dict[int, float]]) -> tuple[float, int, list[float]] | None:
    if not curves or any(not points for points in curves.values()):
        return None
    common = sorted(set.intersection(*(set(points) for points in curves.values())))
    common = [step for step in common if step > 1]
    best = None
    for step in common:
        vals = [curves[seed][step] for seed in curves]
        avg = sum(vals) / len(vals)
        item = (avg, step, vals)
        if best is None or (avg, step) > (best[0], best[1]):
            best = item
    return best


def best_shared_window(curves: dict[int, dict[int, float]], width: int) -> tuple[float, list[int]] | None:
    if not curves or any(not points for points in curves.values()):
        return None
    common = sorted(set.intersection(*(set(points) for points in curves.values())))
    best = None
    for window in contiguous_windows(common, width):
        avg = sum(curves[seed][step] for seed in curves for step in window) / (len(curves) * width)
        if best is None or (avg, window[-1]) > (best[0], best[1][-1]):
            best = (avg, window)
    return best


def fmt_window(item: tuple[float, list[int]] | None) -> str:
    if item is None:
        return "NA"
    avg, window = item
    return f"{label(window[0])}-{label(window[-1])}:{avg:.1f}"


def fmt_checkpoint(item: tuple[float, int, list[float]] | tuple[float, int] | None) -> str:
    if item is None:
        return "NA"
    avg_or_value, step = item[0], item[1]
    return f"{label(step)}:{avg_or_value:.1f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--seeds", default="0-1")
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--show-curves", action="store_true")
    parser.add_argument("--include-windows", action="store_true")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    groups: list[Path] = []
    for pattern in args.patterns:
        matches = sorted(args.root.glob(pattern))
        if not matches:
            candidate = args.root / pattern
            matches = [candidate] if candidate.exists() else []
        groups.extend(path for path in matches if path.is_dir())
    groups = sorted(dict.fromkeys(groups))

    rows = []
    for group_dir in groups:
        curves: dict[int, dict[int, float]] = {}
        latest_steps = []
        finals = []
        seed_best_checkpoints = []
        seed_best_windows = []
        seed_dirs = {}
        for seed in seeds:
            run_dir = latest_seed_dir(group_dir, seed)
            seed_dirs[seed] = run_dir.name if run_dir else "NA"
            points = read_points(run_dir) if run_dir else {}
            curves[seed] = points
            if points:
                latest = max(points)
                latest_steps.append(latest)
                finals.append(points[latest])
                best_checkpoint = best_seed_checkpoint(points)
                if best_checkpoint is not None:
                    seed_best_checkpoints.append(best_checkpoint[0])
                best_window = best_seed_window(points, args.width)
                if best_window is not None:
                    seed_best_windows.append(best_window[0])

        shared_checkpoint = best_shared_checkpoint(curves)
        shared_window = best_shared_window(curves, args.width)
        per_seed_checkpoint_mean = statistics.mean(seed_best_checkpoints) if seed_best_checkpoints else None
        per_seed_window_mean = statistics.mean(seed_best_windows) if seed_best_windows else None
        latest_step = min(latest_steps) if latest_steps and len(latest_steps) == len(seeds) else None
        latest_mean = statistics.mean(finals) if finals and len(finals) == len(seeds) else None
        shared_score = shared_checkpoint[0] if shared_checkpoint else -1.0
        per_seed_score = per_seed_checkpoint_mean if per_seed_checkpoint_mean is not None else -1.0
        rows.append(
            (
                shared_score,
                per_seed_score,
                group_dir.name,
                latest_step,
                latest_mean,
                shared_checkpoint,
                per_seed_checkpoint_mean,
                shared_window,
                per_seed_window_mean,
                curves,
                seed_dirs,
            )
        )

    rows.sort(reverse=True)
    if args.include_windows:
        print(
            f"{'rank':>4} {'group':<44} {'common_last':>11} {'latest_mean':>11} "
            f"{'shared_best_ckpt':>20} {'per_seed_ckpt_mean':>20} "
            f"{'shared_window':>20} {'per_seed_window_mean':>22} {'seed_dirs'}"
        )
    else:
        print(
            f"{'rank':>4} {'group':<44} {'common_last':>11} {'latest_mean':>11} "
            f"{'shared_best_ckpt':>20} {'per_seed_ckpt_mean':>20} {'seed_dirs'}"
        )
    for idx, (
        _,
        _,
        group,
        latest_step,
        latest_mean,
        shared_checkpoint,
        per_seed_checkpoint_mean,
        shared_window,
        per_seed_window_mean,
        curves,
        seed_dirs,
    ) in enumerate(rows, 1):
        base = (
            f"{idx:>4} {group:<44} "
            f"{label(latest_step) if latest_step is not None else 'NA':>11} "
            f"{latest_mean if latest_mean is not None else float('nan'):>11.1f} "
            f"{fmt_checkpoint(shared_checkpoint):>20} "
            f"{per_seed_checkpoint_mean if per_seed_checkpoint_mean is not None else float('nan'):>20.1f} "
        )
        if args.include_windows:
            base += (
                f"{fmt_window(shared_window):>20} "
                f"{per_seed_window_mean if per_seed_window_mean is not None else float('nan'):>22.1f} "
            )
        print(base + f"{','.join(f's{seed}:{seed_dirs[seed]}' for seed in seeds)}")
        if args.show_curves:
            steps = sorted(set().union(*(set(points) for points in curves.values())))
            for seed in seeds:
                curve = " ".join(
                    f"{label(step)}:{curves[seed][step]:.0f}" for step in steps if step in curves[seed]
                )
                print(f"      seed{seed}: {curve if curve else 'NA'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
