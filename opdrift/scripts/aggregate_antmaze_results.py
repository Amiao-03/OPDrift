#!/usr/bin/env python3
"""Aggregate AntMaze eval.csv files for tuning comparisons."""

from __future__ import annotations

import argparse
import csv
import glob
import math
import re
from pathlib import Path


FORMAL_STEPS = (800000, 900000, 1000000)


def read_eval(path: Path) -> list[dict]:
    eval_path = path / "eval.csv"
    if not eval_path.exists():
        return []
    with eval_path.open(newline="") as f:
        return list(csv.DictReader(f))


def pct(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * value:.2f}"


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    avg = sum(values) / len(values)
    return math.sqrt(sum((x - avg) ** 2 for x in values) / (len(values) - 1))


def seed_from_path(path: Path) -> str:
    match = re.search(r"sd(\d+)_", path.name)
    return match.group(1) if match else "NA"


def summarize_run(path: Path) -> dict:
    rows = read_eval(path)
    points: list[tuple[int, float]] = []
    for row in rows:
        try:
            step = int(float(row["step"]))
            success = float(row["evaluation/success"])
        except (KeyError, TypeError, ValueError):
            continue
        points.append((step, success))
    points.sort()

    by_step = {step: success for step, success in points}
    formal_values = [by_step[step] for step in FORMAL_STEPS if step in by_step]
    post_1m = [success for step, success in points if step > 1000000]
    non_initial = [(step, success) for step, success in points if step > 1]
    best_step = None
    best_success = None
    if non_initial:
        best_step, best_success = max(non_initial, key=lambda item: item[1])

    return {
        "path": str(path),
        "seed": seed_from_path(path),
        "eval_rows": len(rows),
        "last_step": points[-1][0] if points else None,
        "last": points[-1][1] if points else None,
        "reached_1m": bool(points and points[-1][0] >= 1000000),
        "formal_1m": mean(formal_values) if len(formal_values) == len(FORMAL_STEPS) else None,
        "formal_steps_seen": len(formal_values),
        "extra_last3": mean(post_1m[-3:]) if len(post_1m) >= 3 else None,
        "extra_points_seen": len(post_1m),
        "best_step": best_step,
        "best": best_success,
    }


def expand_inputs(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        matches = glob.glob(item)
        if not matches:
            matches = [item]
        for match in matches:
            path = Path(match)
            if path.is_dir():
                if (path / "eval.csv").exists():
                    paths.append(path)
                else:
                    paths.extend(sorted(child for child in path.iterdir() if child.is_dir() and (child / "eval.csv").exists()))
    return sorted(dict.fromkeys(paths))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Run dirs, parent dirs, or glob patterns.")
    args = parser.parse_args()

    summaries = [summarize_run(path) for path in expand_inputs(args.paths)]
    if not summaries:
        print("No eval.csv files found.")
        return 1

    print("seed status formal_1m extra_last3 best best_step last last_step eval_rows path")
    for row in summaries:
        status = ">=1M" if row["reached_1m"] else "<1M"
        print(
            f"{row['seed']} "
            f"{status} "
            f"{pct(row['formal_1m'])} "
            f"{pct(row['extra_last3'])} "
            f"{pct(row['best'])} "
            f"{row['best_step'] or 'NA'} "
            f"{pct(row['last'])} "
            f"{row['last_step'] or 'NA'} "
            f"{row['eval_rows']} "
            f"{row['path']}"
        )

    formal = [row["formal_1m"] for row in summaries if row["formal_1m"] is not None]
    extra = [row["extra_last3"] for row in summaries if row["extra_last3"] is not None]
    best = [row["best"] for row in summaries if row["best"] is not None and row["reached_1m"]]
    best_all = [row["best"] for row in summaries if row["best"] is not None]
    print("aggregate:")
    print(f"  formal_1m_mean={pct(mean(formal))} formal_1m_std={pct(sample_std(formal))} n={len(formal)}")
    print(f"  extra_last3_mean={pct(mean(extra))} extra_last3_std={pct(sample_std(extra))} n={len(extra)}")
    print(f"  best_ge1m_mean={pct(mean(best))} best_ge1m_std={pct(sample_std(best))} n={len(best)}")
    print(f"  best_all_current_mean={pct(mean(best_all))} best_all_current_std={pct(sample_std(best_all))} n={len(best_all)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
