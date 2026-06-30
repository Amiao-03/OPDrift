#!/usr/bin/env python3
"""Decide whether a 1M seed0 sweep should be extended to 1.5M."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_seed0_windows import best_window, fmt_window, label, latest_seed0_dir, read_points


def queue_group_specs(task: int, config_dir: Path, queue_glob: str | None) -> list[tuple[str, int]]:
    pattern = queue_glob or f"queue_task{task}_seed0_sweep_gpu*.yaml"
    specs: list[tuple[str, int]] = []
    seen: set[str] = set()
    for queue_path in sorted(config_dir.glob(pattern)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            group = str(cfg["run_group"])
            if group in seen:
                continue
            seen.add(group)
            specs.append((group, int(cfg.get("offline_steps", 1_500_000))))
    if not specs:
        raise RuntimeError(f"no task{task} seed0 queue groups found under {config_dir} glob={pattern}")
    return specs


def contiguous_window_mean(points: list[tuple[int, float]], start_idx: int, end_idx: int) -> float | None:
    window = points[start_idx:end_idx]
    if len(window) != end_idx - start_idx:
        return None
    if any(window[j + 1][0] - window[j][0] != 100_000 for j in range(len(window) - 1)):
        return None
    return sum(value for _, value in window) / len(window)


def completed_rows(
    specs: list[tuple[str, int]],
    root: Path,
    final_step: int,
) -> list[dict]:
    rows: list[dict] = []
    for group, _ in specs:
        run_dir = latest_seed0_dir(root / group)
        if run_dir is None:
            continue
        points = [(step, value) for step, value in read_points(run_dir) if step <= final_step]
        if not points or not any(step == final_step for step, _ in points):
            continue
        non_initial = [(step, value) for step, value in points if step > 1]
        if len(non_initial) < 3:
            continue
        best_step, best_value = max(non_initial, key=lambda item: (item[1], item[0]))
        bw3 = best_window(non_initial, 3, 0)
        lw3 = best_window(non_initial[-3:], 3, 0) if len(non_initial) >= 3 else None
        prev_overlap = contiguous_window_mean(non_initial, len(non_initial) - 4, len(non_initial) - 1) if len(non_initial) >= 4 else None
        rows.append(
            {
                "group": group,
                "points": non_initial,
                "final": dict(non_initial)[final_step],
                "best_step": best_step,
                "best_value": best_value,
                "best3": bw3,
                "last3": lw3,
                "prev_overlap": prev_overlap,
            }
        )
    rows.sort(
        key=lambda row: (
            row["best3"][0] if row["best3"] else -1.0,
            row["final"],
            row["best_value"],
            row["group"],
        ),
        reverse=True,
    )
    return rows


def load_baseline(path: Path | None, task: int) -> dict | None:
    if path is None or not path.exists():
        return None
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                if int(row["task"]) == task:
                    return row
            except (KeyError, TypeError, ValueError):
                continue
    return None


def extension_reasons(row: dict, args: argparse.Namespace, top_best3: float, final_step: int) -> list[str]:
    reasons: list[str] = []
    bw3 = row["best3"]
    lw3 = row["last3"]
    if bw3 is None or lw3 is None:
        return reasons
    if bw3[0] < top_best3 - args.top_margin:
        return reasons
    target = args.target_mean
    tie = args.tie_mean
    strong = target + args.strong_margin
    competitive = bw3[0] >= tie - args.near_target_margin
    late_edge = lw3[2] == final_step
    if late_edge and competitive:
        if bw3[2] == final_step:
            reasons.append("best3_hits_final_edge")
        if lw3[0] >= bw3[0] - args.near_best_margin:
            reasons.append("last3_near_group_best")
        prev = row["prev_overlap"]
        if prev is not None and lw3[0] >= prev + args.min_slope:
            reasons.append("last3_rising")
        if bw3[0] < target:
            reasons.append("below_table3_target")
        elif bw3[0] < strong:
            reasons.append("near_target_seek_more_margin")
        else:
            reasons.append("strong_but_late_upside")
    if row["best_step"] >= final_step - 100_000 and row["final"] >= tie - args.near_target_margin:
        if row["final"] >= row["best_value"] - args.near_best_margin:
            reasons.append("final_near_latest_best")
            if row["final"] < strong:
                reasons.append("latest_not_strong_enough")
    return sorted(set(reasons))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_large_multitask"))
    parser.add_argument("--queue-glob", default=None)
    parser.add_argument("--final-step", type=int, default=None)
    parser.add_argument("--max-step", type=int, default=1_500_000)
    parser.add_argument("--baseline-csv", type=Path, default=None)
    parser.add_argument("--top-margin", type=float, default=2.0)
    parser.add_argument("--strong-margin", type=float, default=5.0)
    parser.add_argument("--near-target-margin", type=float, default=2.0)
    parser.add_argument("--near-best-margin", type=float, default=1.0)
    parser.add_argument("--min-slope", type=float, default=0.5)
    args = parser.parse_args()
    baseline_path = args.baseline_csv
    if baseline_path is None:
        candidate = args.config_dir / "fql_table3_baselines.csv"
        baseline_path = candidate if candidate.exists() else None
    baseline = load_baseline(baseline_path, args.task)
    if baseline is None:
        raise RuntimeError(f"missing Table 3 baseline for task{args.task}; pass --baseline-csv")
    args.target_mean = float(baseline["best_mean"])
    args.tie_mean = float(baseline["tie_95_mean"])

    specs = queue_group_specs(args.task, args.config_dir, args.queue_glob)
    final_step = args.final_step if args.final_step is not None else max(step for _, step in specs)
    print(f"task={args.task}")
    print(
        "baseline="
        f"{baseline['best_method']} best={args.target_mean:.1f} "
        f"tie95={args.tie_mean:.1f} strong={args.target_mean + args.strong_margin:.1f}"
    )
    print(f"queue_groups={len(specs)}")
    print(f"final_step={final_step}")
    print(f"max_step={args.max_step}")
    if final_step >= args.max_step:
        print("decision=stop")
        print("reason=already_at_or_above_max_step")
        return 0

    rows = completed_rows(specs, args.root, final_step)
    print(f"completed_groups={len(rows)}/{len(specs)}")
    if not rows:
        print("decision=stop")
        print("reason=no_completed_rows")
        return 0

    top_best3 = rows[0]["best3"][0] if rows[0]["best3"] else -1.0
    extend_hits: list[tuple[dict, list[str]]] = []
    for row in rows:
        reasons = extension_reasons(row, args, top_best3, final_step)
        if reasons:
            extend_hits.append((row, reasons))

    print(
        f"{'rank':>4} {'variant':<42} {'final':>6} {'best':>10} "
        f"{'best3':>24} {'vs_best':>7} {'last3':>24} {'prev3':>6} reasons"
    )
    for idx, row in enumerate(rows[:10], 1):
        reasons = extension_reasons(row, args, top_best3, final_step)
        prev = row["prev_overlap"]
        prev_text = "NA" if prev is None else f"{prev:.1f}"
        vs_best = row["best3"][0] - args.target_mean if row["best3"] else -999.0
        print(
            f"{idx:>4} {row['group']:<42} {row['final']:>6.1f} "
            f"{label(row['best_step'])+':'+format(row['best_value'], '.1f'):>10} "
            f"{fmt_window(row['best3']):>24} {vs_best:>+7.1f} "
            f"{fmt_window(row['last3']):>24} "
            f"{prev_text:>6} {','.join(reasons) if reasons else '-'}"
        )

    if extend_hits:
        print("decision=extend")
        print("reason=" + ";".join(f"{row['group']}:{','.join(reasons)}" for row, reasons in extend_hits))
    else:
        print("decision=stop")
        print("reason=no_competitive_late_rising_window")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
