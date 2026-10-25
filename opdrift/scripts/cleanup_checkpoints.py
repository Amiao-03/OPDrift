#!/usr/bin/env python3
"""Prune redundant experiment checkpoints while preserving run metadata.

The script never removes flags.json, train.csv, eval.csv, logs, or YAML files.
For each run directory it keeps checkpoints at:
  - the best evaluation/success step, if available;
  - the final saved step;
  - the standard 1M step, if present.

For AntMaze 1.5M runs it also keeps late eval-step checkpoints from 1.0M
onward, because final selection may adopt the center of the best 3/5-checkpoint
window rather than the per-seed best or final checkpoint.

For cube-double offline-to-online runs it also keeps checkpoints matching all
evaluation steps in eval.csv, so learning-curve nodes can be re-evaluated or
used for policy snapshots later.

All deletion candidates are written to a TSV manifest before removal.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path


PARAM_RE = re.compile(r"params_(\d+)\.pkl$")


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
        if "step" not in reader.fieldnames or "evaluation/success" not in reader.fieldnames:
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


def eval_steps(eval_path: Path) -> set[int]:
    if not eval_path.exists():
        return set()
    steps = set()
    with eval_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "step" not in reader.fieldnames:
            return steps
        for row in reader:
            try:
                steps.add(int(float(row["step"])))
            except (TypeError, ValueError):
                continue
    return steps


def is_cube_o2o_run(run_dir: Path) -> bool:
    path_text = str(run_dir).upper()
    if "CUBE_O2O" in path_text or "CUBE_DOUBLE_O2O" in path_text:
        return True
    flags_path = run_dir / "flags.json"
    if not flags_path.exists():
        return False
    try:
        flags = json.loads(flags_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    text = json.dumps(flags)
    return "cube-double-play" in text or "ogbench-cube-double-play" in text


def is_antmaze_run(run_dir: Path) -> bool:
    path_text = str(run_dir).upper()
    if "ANTL_" in path_text or "ANTMAZE" in path_text:
        return True
    flags_path = run_dir / "flags.json"
    if not flags_path.exists():
        return False
    try:
        flags = json.loads(flags_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return "antmaze" in json.dumps(flags).lower()


def discover_run_dirs(root: Path) -> list[Path]:
    run_dirs = []
    for current, _, files in os.walk(root):
        names = set(files)
        if "flags.json" in names and any(PARAM_RE.match(name) for name in names):
            run_dirs.append(Path(current))
    return sorted(run_dirs)


def expected_final_step(run_dir: Path) -> int | None:
    flags_path = run_dir / "flags.json"
    if not flags_path.exists():
        return None
    try:
        flags = json.loads(flags_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    try:
        offline_steps = int(flags.get("offline_steps") or 0)
        online_steps = int(flags.get("online_steps") or 0)
    except (TypeError, ValueError):
        return None
    final_step = offline_steps + online_steps
    return final_step if final_step > 0 else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("run_logs/checkpoint_cleanup"))
    parser.add_argument(
        "--no-keep-o2o-eval-checkpoints",
        action="store_true",
        help="Do not protect all eval-step checkpoints for cube O2O runs.",
    )
    parser.add_argument(
        "--no-keep-antmaze-late-window-checkpoints",
        action="store_true",
        help="Do not protect AntMaze eval-step checkpoints from 1.0M onward.",
    )
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Also prune runs that have not reached offline_steps + online_steps.",
    )
    parser.add_argument("--execute", action="store_true")
    ns = parser.parse_args()

    root = ns.root.resolve()
    ns.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = ns.manifest_dir / f"cleanup_manifest_{time.strftime('%Y%m%d_%H%M%S')}.tsv"

    total_bytes = 0
    delete_count = 0
    keep_count = 0
    rows = []

    for run_dir in discover_run_dirs(root):
        checkpoints = []
        for path in run_dir.glob("params_*.pkl"):
            step = checkpoint_step(path)
            if step is not None:
                checkpoints.append((step, path))
        if not checkpoints:
            continue

        steps = {step for step, _ in checkpoints}
        final_step = expected_final_step(run_dir)
        if not ns.include_incomplete and final_step is not None and max(steps) < final_step:
            rows.append(
                (
                    "SKIP",
                    str(run_dir.relative_to(root)),
                    str(max(steps)),
                    "0",
                    f"incomplete-run-target-{final_step}",
                )
            )
            continue
        keep_steps = {max(steps)}
        if 1_000_000 in steps:
            keep_steps.add(1_000_000)
        best_step = best_eval_step(run_dir / "eval.csv")
        if best_step in steps:
            keep_steps.add(best_step)
        if not ns.no_keep_o2o_eval_checkpoints and is_cube_o2o_run(run_dir):
            keep_steps.update(step for step in eval_steps(run_dir / "eval.csv") if step in steps)
        if not ns.no_keep_antmaze_late_window_checkpoints and is_antmaze_run(run_dir):
            keep_steps.update(
                step
                for step in eval_steps(run_dir / "eval.csv")
                if step in steps and 1_000_000 <= step <= max(steps)
            )

        for step, path in sorted(checkpoints):
            size = path.stat().st_size
            rel = path.relative_to(root)
            if step in keep_steps:
                keep_count += 1
                rows.append(("KEEP", str(rel), str(step), str(size), "best/final/standard-1m/o2o-eval/antmaze-late-window"))
            else:
                delete_count += 1
                total_bytes += size
                rows.append(("DELETE", str(rel), str(step), str(size), "redundant-checkpoint"))

    with manifest.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["action", "path", "step", "bytes", "reason"])
        writer.writerows(rows)

    if ns.execute:
        for action, rel, _, _, _ in rows:
            if action == "DELETE":
                (root / rel).unlink()

    gib = total_bytes / 1024**3
    mode = "executed" if ns.execute else "dry-run"
    print(f"{mode}: delete_count={delete_count} keep_count={keep_count} reclaim={gib:.2f}GiB")
    print(f"manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
