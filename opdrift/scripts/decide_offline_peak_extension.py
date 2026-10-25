#!/usr/bin/env python3
"""Decide whether a peak-selected seed0 winner should be extended to 1.5M."""

from __future__ import annotations

import argparse
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from summarize_offline_peaks import (
    peak_point,
    queue_group_names,
    read_points,
    run_dirs_by_seed,
    score_from_summary,
    summarize_group,
)


def find_source_config(config_dir: Path, run_group: str) -> Path:
    for path in sorted(config_dir.glob("*.yaml")):
        cfg = load_simple_yaml(path)
        if str(cfg.get("run_group")) == run_group:
            return path
    raise FileNotFoundError(f"no config found for run_group={run_group} under {config_dir}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+", help="Group names or glob patterns under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--queue-glob", default=None)
    parser.add_argument("--metric", default="evaluation/success")
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--min-step", type=int, default=2)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--sort-key", choices=("peak", "topk_mean"), default="peak")
    parser.add_argument("--near-best-margin", type=float, default=1.0)
    parser.add_argument("--min-rise", type=float, default=1.0)
    parser.add_argument("--min-peak-value", type=float, default=None)
    parser.add_argument("--min-final-value", type=float, default=None)
    parser.add_argument("--require-monotone-tail", action="store_true")
    args = parser.parse_args()

    allowed_groups: set[str] | None = None
    if args.queue_glob is not None:
        allowed_groups = queue_group_names(args.config_dir, args.queue_glob)

    summaries = []
    group_dirs: list[Path] = []
    for pattern in args.patterns:
        matches = sorted(args.root.glob(pattern))
        if not matches:
            candidate = args.root / pattern
            matches = [candidate] if candidate.exists() else []
        for match in matches:
            if match.is_dir():
                group_dirs.append(match)
    group_dirs = sorted(dict.fromkeys(group_dirs))
    if allowed_groups is not None:
        group_dirs = [group_dir for group_dir in group_dirs if group_dir.name in allowed_groups]

    for group_dir in group_dirs:
        summary = summarize_group(
            group_dir,
            metric=args.metric,
            scale=args.scale,
            min_step=args.min_step,
            final_step=args.final_step,
            top_k=1,
        )
        if summary is not None:
            summaries.append(summary)

    if not summaries:
        raise RuntimeError("no completed groups with usable peaks were found")

    summaries.sort(key=lambda row: score_from_summary(row, args.sort_key), reverse=True)
    winner = summaries[0]
    run_dirs = run_dirs_by_seed(args.root / winner["group"]).get(winner["peak_seed"])
    if not run_dirs:
        raise RuntimeError(f"missing winner run dir for {winner['group']} seed{winner['peak_seed']}")

    points = read_points(run_dirs, args.metric, args.scale, args.min_step)
    point_map = {step: value for step, value, _ in points}
    peak = peak_point(points)
    if peak is None:
        raise RuntimeError(f"winner {winner['group']} has no points")
    final_value = point_map.get(args.final_step)
    prev_value = point_map.get(args.final_step - 100_000)
    prev2_value = point_map.get(args.final_step - 200_000)

    reasons: list[str] = []
    if final_value is not None:
        if peak[0] == args.final_step:
            reasons.append("peak_at_final_step")
        if prev_value is not None and final_value >= prev_value + args.min_rise:
            reasons.append("final_rises_vs_prev")
        if final_value >= peak[1] - args.near_best_margin:
            reasons.append("final_near_peak")
        if (
            args.require_monotone_tail
            and prev2_value is not None
            and prev_value is not None
            and final_value >= prev_value >= prev2_value
        ):
            reasons.append("monotone_tail")

    strong_enough = True
    if args.min_peak_value is not None and peak[1] < args.min_peak_value:
        strong_enough = False
        reasons.append("peak_below_threshold")
    if args.min_final_value is not None:
        if final_value is None or final_value < args.min_final_value:
            strong_enough = False
            reasons.append("final_below_threshold")

    tail_positive = bool({"peak_at_final_step", "final_rises_vs_prev"} & set(reasons))
    if not tail_positive and final_value is not None and prev_value is not None:
        if peak[0] >= args.final_step - 100_000 and final_value >= peak[1] - args.near_best_margin:
            tail_positive = True
            reasons.append("late_peak_near_final")

    if args.require_monotone_tail and "monotone_tail" not in reasons:
        tail_positive = False
        reasons.append("tail_not_monotone")

    decision = "extend" if strong_enough and tail_positive else "stop"

    source_config = find_source_config(args.config_dir, winner["group"])

    print(f"winner_group={winner['group']}")
    print(f"winner_config={source_config.name}")
    print(f"winner_config_path={source_config.resolve()}")
    print(f"winner_peak_step={peak[0]}")
    print(f"winner_peak_value={peak[1]:.6f}")
    print(f"winner_final_step={args.final_step}")
    print(f"winner_final_value={final_value if final_value is not None else 'NA'}")
    print(f"winner_prev_value={prev_value if prev_value is not None else 'NA'}")
    print(f"winner_prev2_value={prev2_value if prev2_value is not None else 'NA'}")
    print(f"decision={decision}")
    print("reason=" + (",".join(sorted(set(reasons))) if reasons else "no_late_rising_peak"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
