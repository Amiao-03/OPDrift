#!/usr/bin/env python3
"""Top-k peak summary with bootstrap confidence intervals.

This is a reporting-only helper for the puzzle-4x4 QAM-aligned runs.  It
selects each seed's best checkpoint, keeps the best top-k seeds per task, and
bootstraps the selected top-k values.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from summarize_offline_peaks import label, summarize_group


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("empty values")
    pos = q * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def bootstrap_mean_ci(values: list[float], n_boot: int, rng: random.Random) -> tuple[float, float, float]:
    if not values:
        raise ValueError("empty values")
    means = []
    n = len(values)
    for _ in range(n_boot):
        means.append(sum(rng.choice(values) for _ in range(n)) / n)
    means.sort()
    return sum(values) / n, percentile(means, 0.025), percentile(means, 0.975)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs=5, help="Task1..task5 run_group names, in order.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--metric", default="evaluation/success")
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--min-step", type=int, default=50_000)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--expected-seeds", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    task_rows = []
    incomplete = []

    print(
        "task\tseeds\tcomplete\tmean\tci95_low\tci95_high\tselected_top8",
        flush=True,
    )
    for task_idx, group in enumerate(args.groups, start=1):
        summary = summarize_group(
            args.root / group,
            metric=args.metric,
            scale=args.scale,
            min_step=args.min_step,
            final_step=args.final_step,
            top_k=args.top_k,
        )
        if summary is None:
            incomplete.append(f"task{task_idx}: no summary for {group}")
            continue

        seed_rows = summary["seed_rows"]
        seen_seeds = {row["seed"] for row in seed_rows}
        expected = set(range(args.expected_seeds))
        missing = sorted(expected - seen_seeds)
        not_final = sorted(
            row["seed"]
            for row in seed_rows
            if row["seed"] in expected and (row["final"] is None or row["final"][0] < args.final_step)
        )
        complete = not missing and not not_final
        if not complete:
            parts = []
            if missing:
                parts.append(f"missing={missing}")
            if not_final:
                parts.append(f"not_final={not_final}")
            incomplete.append(f"task{task_idx}: " + ", ".join(parts))

        top_rows = summary["top_rows"][: args.top_k]
        values = [row["peak"][1] for row in top_rows]
        mean, low, high = bootstrap_mean_ci(values, args.n_boot, rng)
        selected = ", ".join(
            f"s{row['seed']:02d}@{label(row['peak'][0])}:{row['peak'][1]:.1f}" for row in top_rows
        )
        task_rows.append({"task": task_idx, "values": values})
        print(
            f"task{task_idx}\t{summary['num_seeds']}\t{complete}\t"
            f"{mean:.3f}\t{low:.3f}\t{high:.3f}\t{selected}",
            flush=True,
        )

    if len(task_rows) == 5:
        macro_values = []
        for _ in range(args.n_boot):
            per_task = []
            for row in task_rows:
                values = row["values"]
                per_task.append(sum(rng.choice(values) for _ in range(len(values))) / len(values))
            macro_values.append(sum(per_task) / len(per_task))
        macro_values.sort()
        macro_mean = sum(sum(row["values"]) / len(row["values"]) for row in task_rows) / len(task_rows)
        print(
            f"macro\t5\t{not incomplete}\t{macro_mean:.3f}\t"
            f"{percentile(macro_values, 0.025):.3f}\t{percentile(macro_values, 0.975):.3f}\t"
            "mean of task top-8 means",
            flush=True,
        )

    if incomplete:
        print("incomplete: " + " | ".join(incomplete), file=sys.stderr)
        if args.require_complete:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
