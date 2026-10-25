#!/usr/bin/env python3
"""Report current progress for offline RL run groups.

This is intentionally lightweight and complements summarize_offline_peaks.py:
it reports the latest train step, latest eval step/value, and latest checkpoint
for the newest run directory of each seed under the requested run groups.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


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


def last_csv_row(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    last = None
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            last = row
    return last


def latest_checkpoint_step(run_dirs: list[Path]) -> int | None:
    best = None
    for run_dir in run_dirs:
        for path in run_dir.glob("params_*.pkl"):
            try:
                step = int(path.stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            best = step if best is None else max(best, step)
    return best


def run_start_step(run_dir: Path) -> int:
    flags_path = run_dir / "flags.json"
    if not flags_path.exists():
        return 0
    try:
        data = json.loads(flags_path.read_text())
    except (OSError, json.JSONDecodeError):
        return 0
    for key in ("start_step", "restore_epoch"):
        value = data.get(key)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def maybe_int(row: dict[str, str] | None, key: str) -> int | None:
    if row is None:
        return None
    try:
        return int(float(row[key]))
    except (KeyError, TypeError, ValueError):
        return None


def maybe_float(row: dict[str, str] | None, key: str) -> float | None:
    if row is None:
        return None
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def eval_progress_step(row: dict[str, str] | None) -> int | None:
    # The eval CSV `step` column is the training/checkpoint step.  OGBench also
    # logs `evaluation/total.timesteps`, which is environment interaction count
    # during evaluation and must not be used for checkpoint progress.
    return maybe_int(row, "step")


def latest_train_snapshot(run_dirs: list[Path]) -> tuple[Path, dict[str, str]] | tuple[None, None]:
    best_run_dir = None
    best_row = None
    best_step = None
    for run_dir in run_dirs:
        row = last_csv_row(run_dir / "train.csv")
        step = maybe_int(row, "step")
        if row is None or step is None:
            continue
        if best_step is None or step > best_step:
            best_run_dir = run_dir
            best_row = row
            best_step = step
    return best_run_dir, best_row


def latest_eval_snapshot(run_dirs: list[Path]) -> tuple[Path, dict[str, str]] | tuple[None, None]:
    best_run_dir = None
    best_row = None
    best_step = None
    for run_dir in run_dirs:
        row = last_csv_row(run_dir / "eval.csv")
        step = eval_progress_step(row)
        if row is None or step is None:
            continue
        if best_step is None or step > best_step:
            best_run_dir = run_dir
            best_row = row
            best_step = step
    return best_run_dir, best_row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+", help="Group names or glob patterns under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--metric", default="evaluation/success")
    parser.add_argument("--target-step", type=int, default=100_000)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    args = parser.parse_args()

    print(
        "\t".join(
            [
                "group",
                "seed",
                "run_dir",
                "train_step",
                "train_total_time_s",
                "train_steps_per_s",
                "eta_to_target_s",
                "eta_to_final_s",
                "eval_step",
                "eval_value",
                "ckpt_step",
            ]
        )
    )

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

    for group_dir in group_dirs:
        for seed, run_dirs in sorted(run_dirs_by_seed(group_dir).items()):
            train_run_dir, train_last = latest_train_snapshot(run_dirs)
            eval_run_dir, eval_last = latest_eval_snapshot(run_dirs)
            run_dir = train_run_dir or eval_run_dir or run_dirs[-1]
            train_step = maybe_int(train_last, "step")
            total_time = maybe_float(train_last, "time/total_time")
            steps_per_s = None
            eta_target = None
            eta_final = None
            if train_step is not None and total_time is not None and total_time > 0:
                effective_train_step = max(train_step - run_start_step(run_dir), 1)
                steps_per_s = effective_train_step / total_time
                if steps_per_s > 0:
                    eta_target = max(args.target_step - train_step, 0) / steps_per_s
                    eta_final = max(args.final_step - train_step, 0) / steps_per_s
            print(
                "\t".join(
                    [
                        group_dir.name,
                        str(seed),
                        run_dir.name,
                        str(train_step),
                        str(total_time),
                        str(steps_per_s),
                        str(eta_target),
                        str(eta_final),
                        str(eval_progress_step(eval_last)),
                        str(maybe_float(eval_last, args.metric)),
                        str(latest_checkpoint_step(run_dirs)),
                    ]
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
