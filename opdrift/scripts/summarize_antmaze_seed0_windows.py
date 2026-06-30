#!/usr/bin/env python3
"""Rank seed0 AntMaze tuning runs by intermediate checkpoint windows."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config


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
                value = float(row["evaluation/success"]) * 100.0
            except (KeyError, TypeError, ValueError):
                continue
            if step > 1:
                points.append((step, value))
    return sorted(points)


def latest_seed0_dir(group_dir: Path) -> Path | None:
    dirs = sorted(group_dir.glob("sd000_*"))
    return dirs[-1] if dirs else None


def label(step: int) -> str:
    if step >= 1_000_000:
        return f"{step / 1_000_000:.1f}M"
    return f"{step // 1000}k"


def best_window(points: list[tuple[int, float]], width: int, min_step: int) -> tuple[float, int, int] | None:
    candidates = [(step, value) for step, value in points if step >= min_step]
    best = None
    for idx in range(len(candidates) - width + 1):
        window = candidates[idx : idx + width]
        if any(window[j + 1][0] - window[j][0] != 100_000 for j in range(width - 1)):
            continue
        avg = sum(value for _, value in window) / width
        item = (avg, window[0][0], window[-1][0])
        if best is None or (avg, window[-1][0]) > (best[0], best[2]):
            best = item
    return best


def last_window(points: list[tuple[int, float]], width: int) -> tuple[float, int, int] | None:
    if len(points) < width:
        return None
    window = points[-width:]
    if any(window[j + 1][0] - window[j][0] != 100_000 for j in range(width - 1)):
        return None
    avg = sum(value for _, value in window) / width
    return avg, window[0][0], window[-1][0]


def fmt_window(window: tuple[float, int, int] | None) -> str:
    if window is None:
        return "NA"
    avg, start, end = window
    center = (start + end) // 2
    return f"{label(start)}-{label(end)}@{label(center)}:{avg:.1f}"


def seed0_queue_group_names(task: int, config_dir: Path, queue_glob: str | None = None) -> set[str]:
    groups: set[str] = set()
    pattern = queue_glob or f"queue_task{task}_seed0_sweep_gpu*.yaml"
    for queue_path in sorted(config_dir.glob(pattern)):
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


def baseline_status(best3: tuple[float, int, int] | None, baseline: dict | None) -> tuple[str, str, str]:
    if best3 is None or baseline is None:
        return "NA", "NA", "NA"
    try:
        best_mean = float(baseline["best_mean"])
        tie_mean = float(baseline["tie_95_mean"])
    except (KeyError, TypeError, ValueError):
        return "NA", "NA", "NA"
    score = best3[0]
    if score > best_mean:
        status = "beats"
    elif score >= tie_mean:
        status = "ties95"
    else:
        status = "below"
    return status, f"{score - best_mean:+.1f}", f"{score - tie_mean:+.1f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+", help="Group names or glob patterns under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_large_multitask"))
    parser.add_argument("--queue-task", type=int, choices=(1, 2, 3, 4, 5), default=None)
    parser.add_argument(
        "--queue-glob",
        default=None,
        help="Queue filename glob under --config-dir when --queue-task filtering is enabled.",
    )
    parser.add_argument("--baseline-csv", type=Path, default=None)
    parser.add_argument("--baseline-task", type=int, choices=(1, 2, 3, 4, 5), default=None)
    parser.add_argument("--final-step", type=int, default=1_500_000)
    args = parser.parse_args()
    baseline_path = args.baseline_csv
    if baseline_path is None:
        candidate = args.config_dir / "fql_table3_baselines.csv"
        baseline_path = candidate if candidate.exists() else None
    baseline = load_baseline(baseline_path, args.baseline_task or args.queue_task)

    groups: list[Path] = []
    for pattern in args.patterns:
        matches = sorted(args.root.glob(pattern))
        if not matches:
            candidate = args.root / pattern
            matches = [candidate] if candidate.exists() else []
        groups.extend(path for path in matches if path.is_dir())
    groups = sorted(dict.fromkeys(groups))
    if args.queue_task is not None:
        allowed = seed0_queue_group_names(args.queue_task, args.config_dir, args.queue_glob)
        groups = [path for path in groups if path.name in allowed]

    rows = []
    for group_dir in groups:
        run_dir = latest_seed0_dir(group_dir)
        if run_dir is None:
            continue
        points = read_points(run_dir)
        if not points:
            continue
        final = next((value for step, value in points if step == args.final_step), points[-1][1])
        last_step = points[-1][0]
        best_step, best = max(points, key=lambda item: (item[1], item[0]))
        bw3 = best_window(points, 3, 0)
        bw3_post1m = best_window(points, 3, 1_000_000)
        lw3 = last_window(points, 3)
        bw5 = best_window(points, 5, 0)
        rows.append(
            (
                bw3[0] if bw3 else -1.0,
                bw3_post1m[0] if bw3_post1m else -1.0,
                final,
                best,
                group_dir.name,
                last_step,
                best_step,
                bw3,
                bw3_post1m,
                lw3,
                bw5,
            )
        )

    rows.sort(reverse=True)
    if baseline is not None:
        print(
            "baseline="
            f"task{baseline['task']} {baseline['best_method']} "
            f"best={float(baseline['best_mean']):.1f} "
            f"tie95={float(baseline['tie_95_mean']):.1f}"
        )
    print(
        f"{'rank':>4} {'variant':<42} {'last':>7} {'final':>6} {'best':>10} "
        f"{'best3':>24} {'vs_best':>7} {'vs_95':>7} {'status':>7} "
        f"{'best3>=1M':>24} {'last3':>24} {'best5':>24}"
    )
    for idx, (_, _, final, best, name, last_step, best_step, bw3, bw3_post1m, lw3, bw5) in enumerate(rows, 1):
        status, vs_best, vs_tie = baseline_status(bw3, baseline)
        print(
            f"{idx:>4} {name:<42} {label(last_step):>7} {final:>6.1f} "
            f"{label(best_step)+':'+format(best, '.1f'):>10} "
            f"{fmt_window(bw3):>24} {vs_best:>7} {vs_tie:>7} {status:>7} "
            f"{fmt_window(bw3_post1m):>24} "
            f"{fmt_window(lw3):>24} {fmt_window(bw5):>24}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
