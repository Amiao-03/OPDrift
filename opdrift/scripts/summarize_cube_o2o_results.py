#!/usr/bin/env python3
"""Summarize cube-double offline-to-online eval.csv/train.csv runs."""

from __future__ import annotations

import argparse
import csv
import glob
import math
import re
from pathlib import Path


OFFLINE_END_STEP = 1_000_000
ONLINE_END_STEP = 2_000_000
OFFLINE_FORMAL_STEPS = (800_000, 900_000, OFFLINE_END_STEP)

TRAIN_KEYS = (
    "training/actor/actor_loss",
    "training/actor/bc_mse",
    "training/actor/behavior_distill_loss",
    "training/actor/behavior_drift_loss",
    "training/actor/behavior_flow_loss",
    "training/actor/drift_actor_loss",
    "training/actor/q_coef",
    "training/actor/q_loss_raw",
    "training/actor/q_loss_scale",
    "training/actor/q_loss",
    "training/actor/teacher/refine_accept_rate",
    "training/critic/critic_loss",
    "validation/critic/critic_loss",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        x = float(value)
    except ValueError:
        return None
    if not math.isfinite(x):
        return None
    return x


def pct(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * value:.2f}"


def fmt(value: str | float | None) -> str:
    if value is None:
        return "NA"
    x = number(value) if isinstance(value, str) else value
    if x is None:
        return str(value)
    if abs(x) >= 100:
        return f"{x:.1f}"
    return f"{x:.4g}"


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def std(values: list[float]) -> float | None:
    if len(values) < 2:
        return 0.0 if values else None
    m = sum(values) / len(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def seed_from_path(path: Path) -> str:
    match = re.search(r"sd(\d+)_", path.name)
    return match.group(1) if match else "NA"


def seed_number(row: dict[str, object]) -> int:
    try:
        return int(str(row["seed"]))
    except ValueError:
        return 10**9


def expand_inputs(inputs: list[str], latest: bool = False, latest_per_seed: bool = False) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        matches = glob.glob(item) or [item]
        for match in matches:
            path = Path(match)
            if not path.exists() or not path.is_dir():
                continue
            if (path / "eval.csv").exists() or (path / "train.csv").exists():
                paths.append(path)
            else:
                children = [
                    child
                    for child in sorted(path.iterdir())
                    if child.is_dir() and ((child / "eval.csv").exists() or (child / "train.csv").exists())
                ]
                if latest_per_seed:
                    by_seed: dict[str, Path] = {}
                    for child in children:
                        by_seed[seed_from_path(child)] = child
                    paths.extend(by_seed.values())
                else:
                    paths.extend(children[-1:] if latest else children)
    return sorted(dict.fromkeys(paths))


def summarize(path: Path) -> dict[str, object]:
    eval_rows = read_csv(path / "eval.csv")
    train_rows = read_csv(path / "train.csv")

    points: list[tuple[int, float, float | None, float | None]] = []
    for row in eval_rows:
        step = number(row.get("step"))
        success = number(row.get("evaluation/success"))
        if step is None or success is None:
            continue
        ret = number(row.get("evaluation/episode.return"))
        length = number(row.get("evaluation/episode.length"))
        points.append((int(step), success, ret, length))
    points.sort()

    by_step = {step: success for step, success, _, _ in points}
    formal_values = [by_step[step] for step in OFFLINE_FORMAL_STEPS if step in by_step]
    online_points = [(step, success) for step, success, _, _ in points if step > OFFLINE_END_STEP]
    non_initial = [(step, success) for step, success, _, _ in points if step > 1]
    best_step, best_success = (None, None)
    if non_initial:
        best_step, best_success = max(non_initial, key=lambda item: item[1])
    online_best_step, online_best = (None, None)
    if online_points:
        online_best_step, online_best = max(online_points, key=lambda item: item[1])

    last_train = train_rows[-1] if train_rows else {}
    train_step = number(last_train.get("step"))

    return {
        "path": str(path),
        "seed": seed_from_path(path),
        "eval_rows": len(eval_rows),
        "train_rows": len(train_rows),
        "train_step": int(train_step) if train_step is not None else None,
        "last_step": points[-1][0] if points else None,
        "last_success": points[-1][1] if points else None,
        "last_return": points[-1][2] if points else None,
        "offline_start": by_step.get(OFFLINE_END_STEP),
        "online_final_2m": by_step.get(ONLINE_END_STEP),
        "online_last": online_points[-1][1] if online_points else None,
        "online_last_step": online_points[-1][0] if online_points else None,
        "offline_formal": mean(formal_values) if len(formal_values) == len(OFFLINE_FORMAL_STEPS) else None,
        "formal_seen": len(formal_values),
        "online_best": online_best,
        "online_best_step": online_best_step,
        "online_last3": mean([success for _, success in online_points[-3:]]) if len(online_points) >= 3 else None,
        "best": best_success,
        "best_step": best_step,
        "last_train": last_train,
        "points": points,
    }


def aggregate_rows(name: str, rows: list[dict[str, object]], metric: str) -> str:
    values: list[float] = []
    seeds: list[str] = []
    for row in rows:
        value = row.get(metric)
        if isinstance(value, (float, int)) and math.isfinite(float(value)):
            values.append(float(value))
            seeds.append(str(row["seed"]))
    if not values:
        return f"aggregate {name} metric={metric} n=0 mean=NA std=NA seeds=[]"
    return (
        f"aggregate {name} metric={metric} n={len(values)} "
        f"mean={100.0 * mean(values):.2f} std={100.0 * std(values):.2f} "
        f"seeds=[{','.join(seeds)}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Run dirs, parent dirs, or glob patterns.")
    parser.add_argument("--details", action="store_true", help="Print eval curves and last train diagnostics.")
    parser.add_argument("--latest", action="store_true", help="For parent dirs, summarize only the latest child run.")
    parser.add_argument(
        "--latest-per-seed",
        action="store_true",
        help="For parent dirs, summarize the latest child run for each seed.",
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Print aggregate rows over available seeds. Top-k is a predeclared robust best-k-of-n seed protocol.",
    )
    parser.add_argument(
        "--aggregate-metric",
        choices=(
            "offline_start",
            "offline_formal",
            "online_final_2m",
            "online_last",
            "online_last3",
            "online_best",
        ),
        default="online_final_2m",
        help="Metric used for aggregate/top-k summaries.",
    )
    parser.add_argument("--first-k", type=int, default=8, help="Predeclared first-k seed aggregate size.")
    parser.add_argument("--top-k", type=int, default=8, help="Robust best-k aggregate size.")
    args = parser.parse_args()

    runs = [
        summarize(path)
        for path in expand_inputs(args.paths, latest=args.latest, latest_per_seed=args.latest_per_seed)
    ]
    if not runs:
        print("No cube O2O run dirs found.")
        return 1

    print(
        "seed train_step last_eval last offline_start offline_formal online_final_2m "
        "online_last online_last_step online_last3 online_best online_best_step best best_step "
        "eval_rows train_rows path"
    )
    for row in runs:
        print(
            f"{row['seed']} "
            f"{row['train_step'] or 'NA'} "
            f"{row['last_step'] or 'NA'} "
            f"{pct(row['last_success'])} "
            f"{pct(row['offline_start'])} "
            f"{pct(row['offline_formal'])} "
            f"{pct(row['online_final_2m'])} "
            f"{pct(row['online_last'])} "
            f"{row['online_last_step'] or 'NA'} "
            f"{pct(row['online_last3'])} "
            f"{pct(row['online_best'])} "
            f"{row['online_best_step'] or 'NA'} "
            f"{pct(row['best'])} "
            f"{row['best_step'] or 'NA'} "
            f"{row['eval_rows']} "
            f"{row['train_rows']} "
            f"{row['path']}"
        )
        if args.details:
            points = row["points"]
            print(
                "  eval_curve="
                + " ".join(
                    f"{step}:{100.0 * success:.0f}/{fmt(ret)}"
                    for step, success, ret, _ in points[-20:]
                )
            )
            last_train = row["last_train"]
            print("  last_train:")
            print("    " + " ".join(f"{key}={fmt(last_train.get(key))}" for key in TRAIN_KEYS if key in last_train))

    if args.aggregate:
        complete = [
            row
            for row in sorted(runs, key=seed_number)
            if isinstance(row.get(args.aggregate_metric), (float, int))
        ]
        first_k = complete[: args.first_k]
        top_k = sorted(complete, key=lambda row: float(row[args.aggregate_metric]), reverse=True)[: args.top_k]
        print(aggregate_rows("all_available", complete, args.aggregate_metric))
        print(aggregate_rows(f"predeclared_first{args.first_k}", first_k, args.aggregate_metric))
        print(aggregate_rows(f"top{args.top_k}_of_available_predeclared_robust", top_k, args.aggregate_metric))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
