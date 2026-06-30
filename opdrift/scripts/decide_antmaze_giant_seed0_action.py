#!/usr/bin/env python3
"""Choose the next action after a giant AntMaze seed0 sweep finishes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_seed0_windows import best_window, fmt_window, label, latest_seed0_dir, read_points


def load_baseline(path: Path, task: int) -> dict:
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["task"]) == task:
                return row
    raise RuntimeError(f"missing baseline row for task{task}: {path}")


def queue_groups(config_dir: Path, queue_glob: str) -> list[tuple[str, Path, int]]:
    groups: list[tuple[str, Path, int]] = []
    seen: set[str] = set()
    for queue_path in sorted(config_dir.glob(queue_glob)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            group = str(cfg["run_group"])
            if group in seen:
                continue
            seen.add(group)
            groups.append((group, config_path, int(cfg.get("offline_steps", 1_000_000))))
    return groups


def contiguous_mean(points: list[tuple[int, float]], start: int, end: int) -> float | None:
    values = dict(points)
    steps = list(range(start, end + 1, 100_000))
    if not all(step in values for step in steps):
        return None
    return sum(values[step] for step in steps) / len(steps)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--queue-glob", required=True)
    parser.add_argument("--baseline-csv", type=Path, default=None)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--max-step", type=int, default=1_500_000)
    parser.add_argument("--strong-margin", type=float, default=5.0)
    parser.add_argument("--near-best-margin", type=float, default=2.0)
    parser.add_argument("--min-rise", type=float, default=3.0)
    args = parser.parse_args()

    baseline_path = args.baseline_csv or args.config_dir / "fql_table3_baselines.csv"
    baseline = load_baseline(baseline_path, args.task)
    target = float(baseline["best_mean"])
    tie = float(baseline["tie_95_mean"])
    strong = target + args.strong_margin

    rows = []
    for group, config_path, steps in queue_groups(args.config_dir, args.queue_glob):
        run_dir = latest_seed0_dir(args.root / group)
        if run_dir is None:
            continue
        points = [(step, value) for step, value in read_points(run_dir) if step <= args.final_step]
        if not any(step == args.final_step for step, _ in points):
            continue
        bw3 = best_window(points, 3, 0)
        lw3 = best_window(points[-3:], 3, 0) if len(points) >= 3 else None
        if bw3 is None or lw3 is None:
            continue
        best_step, best_value = max(points, key=lambda item: (item[1], item[0]))
        prev3 = contiguous_mean(points, args.final_step - 300_000, args.final_step - 100_000)
        final_value = dict(points)[args.final_step]
        rows.append(
            {
                "group": group,
                "config": config_path,
                "steps": steps,
                "run_dir": run_dir,
                "points": points,
                "best3": bw3,
                "last3": lw3,
                "prev3": prev3,
                "best_step": best_step,
                "best_value": best_value,
                "final": final_value,
            }
        )

    if not rows:
        print("action=wait")
        print("reason=no_completed_rows")
        return 0

    rows.sort(
        key=lambda row: (
            row["best3"][0],
            row["final"],
            row["best_value"],
            row["group"],
        ),
        reverse=True,
    )
    top = rows[0]
    top_best3, top_start, top_end = top["best3"]
    last3 = top["last3"]
    prev3 = top["prev3"]
    late_edge = top_end == args.final_step or last3[2] == args.final_step
    rising = prev3 is not None and last3[0] >= prev3 + args.min_rise
    latest_near_best = top["final"] >= top["best_value"] - args.near_best_margin

    can_extend = args.final_step < args.max_step

    if top_best3 >= strong:
        action = "final"
        reason = "strongly_exceeds_table3"
    elif can_extend and top_best3 >= target and late_edge and rising and latest_near_best:
        action = "extend"
        reason = "exceeds_table3_but_late_curve_still_rising"
    elif top_best3 >= target:
        action = "final"
        reason = "exceeds_table3_without_clear_late_takeoff"
    elif can_extend and top_best3 >= tie and late_edge and rising and latest_near_best:
        action = "extend"
        reason = "near_table3_and_late_curve_still_rising"
    elif top_best3 >= tie and top["final"] >= target and not rising:
        action = "final"
        reason = "ties_or_exceeds_table3_and_late_flat"
    else:
        action = "phase2"
        if top_best3 >= tie and late_edge and rising:
            reason = "near_table3_but_still_rising_needs_more_tuning"
        elif top_best3 < tie and rising:
            reason = "below_table3_but_rising_needs_structure_or_steps"
        else:
            reason = "below_table3_or_not_strong_enough"

    print(f"action={action}")
    print(f"reason={reason}")
    print(f"task={args.task}")
    print(f"baseline_method={baseline['best_method']}")
    print(f"baseline_best={target:.1f}")
    print(f"baseline_tie95={tie:.1f}")
    print(f"strong_threshold={strong:.1f}")
    print(f"top_group={top['group']}")
    print(f"top_config={top['config']}")
    print(f"top_run_dir={top['run_dir']}")
    print(f"top_best3={fmt_window(top['best3'])}")
    print(f"top_best3_value={top_best3:.3f}")
    print(f"top_last3={fmt_window(top['last3'])}")
    print(f"top_prev3={'NA' if prev3 is None else f'{prev3:.3f}'}")
    print(f"top_final={top['final']:.3f}")
    print(f"top_best={label(top['best_step'])}:{top['best_value']:.3f}")
    print(f"late_edge={int(late_edge)}")
    print(f"rising={int(rising)}")
    print(f"latest_near_best={int(latest_near_best)}")
    for idx, row in enumerate(rows[:8], 1):
        print(
            f"rank{idx}={row['group']} "
            f"best3={fmt_window(row['best3'])} "
            f"final={row['final']:.1f} "
            f"best={label(row['best_step'])}:{row['best_value']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
