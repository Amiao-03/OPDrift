#!/usr/bin/env python3
"""Compact completed AntMaze checkpoints after results are frozen.

This is intentionally stricter than cleanup_checkpoints.py, but only for
archived groups. It does not touch active/future final groups that are not
listed in FROZEN_FINAL_KEEP_STEPS.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
from pathlib import Path


PARAM_RE = re.compile(r"params_(\d+)\.pkl$")
ARCHIVED_TUNING_RE = re.compile(r"ANTL_T[1-4]_.+_1P5M$")

FROZEN_FINAL_KEEP_STEPS: dict[str, set[int]] = {
    # Keep steps needed by all-16, best checkpoint, and best3/best5 center policy.
    "ANTL_T1_FINAL_DELAY100_BD010_1P5M": {1_000_000, 1_300_000, 1_400_000, 1_500_000},
    "ANTL_T2_FINAL_D8_BD010_1P5M": {1_000_000, 1_300_000, 1_400_000, 1_500_000},
    "ANTL_T3_FINAL_D8_BD010_1P5M": {800_000, 900_000, 1_000_000, 1_200_000, 1_500_000},
}


def checkpoint_step(path: Path) -> int | None:
    match = PARAM_RE.match(path.name)
    return int(match.group(1)) if match else None


def best_eval_step(eval_path: Path) -> int | None:
    if not eval_path.exists():
        return None
    best_step = None
    best_success = None
    with eval_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "step" not in (reader.fieldnames or []) or "evaluation/success" not in (reader.fieldnames or []):
            return None
        for row in reader:
            try:
                step = int(float(row["step"]))
                success = float(row["evaluation/success"])
            except (TypeError, ValueError):
                continue
            if best_success is None or success > best_success or (success == best_success and step > best_step):
                best_success = success
                best_step = step
    return best_step


def discover_run_dirs(root: Path) -> list[Path]:
    run_dirs = []
    for current, _, files in os.walk(root):
        names = set(files)
        if "flags.json" in names and any(PARAM_RE.match(name) for name in names):
            run_dirs.append(Path(current))
    return sorted(run_dirs)


def group_name(root: Path, run_dir: Path) -> str:
    return run_dir.relative_to(root).parts[0]


def keep_steps_for_run(root: Path, run_dir: Path, checkpoints: list[tuple[int, Path]]) -> set[int] | None:
    group = group_name(root, run_dir)
    steps = {step for step, _ in checkpoints}
    best_step = best_eval_step(run_dir / "eval.csv")

    if group in FROZEN_FINAL_KEEP_STEPS:
        keep_steps = set(FROZEN_FINAL_KEEP_STEPS[group])
        keep_steps.add(max(steps))
        if best_step in steps:
            keep_steps.add(best_step)
        return keep_steps

    if ARCHIVED_TUNING_RE.match(group) and "FINAL" not in group:
        keep_steps = {max(steps)}
        if 1_000_000 in steps:
            keep_steps.add(1_000_000)
        if best_step in steps:
            keep_steps.add(best_step)
        return keep_steps

    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("run_logs/checkpoint_cleanup"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest_dir / f"archive_manifest_{time.strftime('%Y%m%d_%H%M%S')}.tsv"

    rows = []
    delete_count = 0
    keep_count = 0
    skip_count = 0
    reclaim_bytes = 0

    for run_dir in discover_run_dirs(root):
        checkpoints = []
        for path in run_dir.glob("params_*.pkl"):
            step = checkpoint_step(path)
            if step is not None:
                checkpoints.append((step, path))
        if not checkpoints:
            continue

        keep_steps = keep_steps_for_run(root, run_dir, checkpoints)
        if keep_steps is None:
            for step, path in sorted(checkpoints):
                skip_count += 1
                rows.append(("SKIP", str(path.relative_to(root)), str(step), str(path.stat().st_size), "not-archived-scope"))
            continue

        for step, path in sorted(checkpoints):
            size = path.stat().st_size
            rel = path.relative_to(root)
            if step in keep_steps:
                keep_count += 1
                rows.append(("KEEP", str(rel), str(step), str(size), "archived-needed-step"))
            else:
                delete_count += 1
                reclaim_bytes += size
                rows.append(("DELETE", str(rel), str(step), str(size), "archived-redundant-checkpoint"))

    with manifest.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["action", "path", "step", "bytes", "reason"])
        writer.writerows(rows)

    if args.execute:
        for action, rel, _, _, _ in rows:
            if action == "DELETE":
                (root / rel).unlink()

    mode = "executed" if args.execute else "dry-run"
    print(
        f"{mode}: delete_count={delete_count} keep_count={keep_count} "
        f"skip_count={skip_count} reclaim={reclaim_bytes / 1024**3:.2f}GiB"
    )
    print(f"manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
