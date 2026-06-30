#!/usr/bin/env python3
"""Decide whether an AntMaze first seed batch is strong enough to skip more seeds."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from generate_antmaze_final_16seed_queues import parse_seeds
from summarize_antmaze_large_1p5m import (
    best_common_window,
    checkpoint_label,
    latest_seed_dirs,
    mean,
    read_points,
    sample_std,
    window_label,
)


def fmt(values: list[float]) -> str:
    if not values:
        return "NA"
    return f"{mean(values):.2f}+/-{sample_std(values):.2f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--seeds", default="0-7")
    parser.add_argument("--final-step", type=int, default=1_500_000)
    parser.add_argument("--min-final", type=float, default=94.0)
    parser.add_argument("--min-window3", type=float, default=95.0)
    parser.add_argument("--min-checkpoint", type=float, default=96.0)
    parser.add_argument("--min-final-floor", type=float, default=90.0)
    args = parser.parse_args()

    expected = parse_seeds(args.seeds)
    seed_dirs = latest_seed_dirs(args.root / args.group)
    missing_dirs = [seed for seed in expected if seed not in seed_dirs]
    if missing_dirs:
        print(f"decision=supplement reason=missing_seed_dirs missing={missing_dirs}")
        return 1

    by_step: dict[int, dict[int, float]] = {}
    finals: list[float] = []
    missing_final: list[int] = []
    for seed in expected:
        points = read_points(seed_dirs[seed])
        vals = dict(points)
        if args.final_step not in vals:
            missing_final.append(seed)
            continue
        finals.append(vals[args.final_step])
        for step, value in points:
            if 1 < step <= args.final_step:
                by_step.setdefault(step, {})[seed] = value

    if missing_final:
        print(f"decision=supplement reason=missing_final_checkpoint missing={missing_final}")
        return 1

    common = []
    for step, values_by_seed in by_step.items():
        if all(seed in values_by_seed for seed in expected):
            vals = [values_by_seed[seed] for seed in expected]
            common.append((mean(vals), step, vals))
    common.sort(key=lambda item: (item[0], item[1]))
    best_checkpoint = common[-1] if common else None
    window3 = best_common_window(by_step, expected, 3, args.final_step)

    final_mean = mean(finals)
    checkpoint_mean = best_checkpoint[0] if best_checkpoint else -math.inf
    window3_mean = window3[0] if window3 else -math.inf

    print(f"group={args.group}")
    print(f"seeds={expected}")
    print(f"final={fmt(finals)} values={[round(value, 2) for value in finals]}")
    if best_checkpoint:
        avg, step, vals = best_checkpoint
        print(f"best_common_checkpoint={checkpoint_label(step)} {avg:.2f}+/-{sample_std(vals):.2f}")
    else:
        print("best_common_checkpoint=NA")
    if window3:
        avg, start, end, vals = window3
        print(f"best_common_window3={window_label(start, end)} {avg:.2f}+/-{sample_std(vals):.2f}")
    else:
        print("best_common_window3=NA")

    good = (
        final_mean >= args.min_final
        or (window3_mean >= args.min_window3 and final_mean >= args.min_final_floor)
        or (checkpoint_mean >= args.min_checkpoint and final_mean >= args.min_final_floor)
    )
    if good:
        print("decision=good")
        return 0
    print(
        "decision=supplement "
        f"thresholds=min_final:{args.min_final},min_window3:{args.min_window3},"
        f"min_checkpoint:{args.min_checkpoint},min_final_floor:{args.min_final_floor}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
