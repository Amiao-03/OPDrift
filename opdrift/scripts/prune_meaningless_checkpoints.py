#!/usr/bin/env python3
"""Prune completed-run checkpoints that are no longer useful.

This is stricter than cleanup_checkpoints.py. It is intended for completed
experiments after eval.csv/train.csv/configs have been preserved. It keeps
checkpoints needed to reproduce meaningful policies:

- final checkpoint per run;
- 1M checkpoint when present;
- per-run best evaluation checkpoint;
- per-run best contiguous 3/5-eval-window center checkpoints;
- group-level best common checkpoint and best common 3/5-window centers;
- group-level best subset checkpoint/window centers.

Only params_*.pkl files are removed. Metadata, logs, eval.csv, train.csv, and
YAML configs are never touched.
"""

from __future__ import annotations

import argparse
import fnmatch
import csv
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path


PARAM_RE = re.compile(r"params_(\d+)\.pkl$")
SEED_RE = re.compile(r"sd(\d+)_")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def checkpoint_step(path: Path) -> int | None:
    match = PARAM_RE.match(path.name)
    return int(match.group(1)) if match else None


def seed_from_dir(path: Path) -> int | None:
    match = SEED_RE.search(path.name)
    return int(match.group(1)) if match else None


def read_points(run_dir: Path) -> list[tuple[int, float]]:
    eval_path = run_dir / "eval.csv"
    if not eval_path.exists():
        return []
    points: list[tuple[int, float]] = []
    with eval_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "step" not in (reader.fieldnames or []):
            return []
        metric = "evaluation/success"
        if metric not in (reader.fieldnames or []):
            return []
        for row in reader:
            try:
                step = int(float(row["step"]))
                value = float(row[metric])
            except (TypeError, ValueError):
                continue
            if step > 1:
                points.append((step, value))
    return sorted(points)


def discover_run_dirs(root: Path) -> list[Path]:
    run_dirs = []
    for current, _, files in os.walk(root):
        names = set(files)
        if any(PARAM_RE.match(name) for name in names):
            run_dirs.append(Path(current))
    return sorted(run_dirs)


def best_eval_step(points: list[tuple[int, float]], available: set[int]) -> int | None:
    candidates = [(step, value) for step, value in points if step in available]
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[1], item[0]))[0]


def best_window_center(points: list[tuple[int, float]], available: set[int], width: int) -> int | None:
    candidates = [(step, value) for step, value in points if step in available]
    best = None
    for idx in range(len(candidates) - width + 1):
        window = candidates[idx : idx + width]
        if any(window[j + 1][0] - window[j][0] != 100_000 for j in range(width - 1)):
            continue
        avg = mean([value for _, value in window])
        start = window[0][0]
        end = window[-1][0]
        center = (start + end) // 2
        item = (avg, end, center)
        if best is None or item[:2] > best[:2]:
            best = item
    return None if best is None else best[2]


def group_key(run_dir: Path, root: Path) -> Path:
    rel = run_dir.relative_to(root)
    return root / rel.parts[0]


def latest_seed_dirs(run_dirs: list[Path], root: Path) -> dict[Path, dict[int, Path]]:
    grouped: dict[Path, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for run_dir in run_dirs:
        seed = seed_from_dir(run_dir)
        if seed is None or not (run_dir / "eval.csv").exists():
            continue
        grouped[group_key(run_dir, root)][seed].append(run_dir)
    return {
        group: {seed: sorted(paths)[-1] for seed, paths in by_seed.items()}
        for group, by_seed in grouped.items()
    }


def add_group_keeps(
    group_dirs: dict[int, Path],
    checkpoints_by_dir: dict[Path, set[int]],
    points_by_dir: dict[Path, list[tuple[int, float]]],
    keep: dict[Path, set[int]],
    subset_size: int,
) -> None:
    seeds = sorted(group_dirs)
    if not seeds:
        return
    by_step: dict[int, dict[int, float]] = defaultdict(dict)
    for seed, run_dir in group_dirs.items():
        available = checkpoints_by_dir.get(run_dir, set())
        for step, value in points_by_dir.get(run_dir, []):
            if step in available:
                by_step[step][seed] = value

    common_steps = sorted(
        step for step, values in by_step.items()
        if all(seed in values for seed in seeds)
    )
    if not common_steps:
        return

    best_common_step = max(
        common_steps,
        key=lambda step: (mean([by_step[step][seed] for seed in seeds]), step),
    )
    for run_dir in group_dirs.values():
        keep[run_dir].add(best_common_step)

    for width in (3, 5):
        best = None
        for idx in range(len(common_steps) - width + 1):
            steps = common_steps[idx : idx + width]
            if any(steps[j + 1] - steps[j] != 100_000 for j in range(width - 1)):
                continue
            vals = [by_step[step][seed] for step in steps for seed in seeds]
            avg = mean(vals)
            center = (steps[0] + steps[-1]) // 2
            item = (avg, steps[-1], center, seeds)
            if best is None or item[:2] > best[:2]:
                best = item
        if best is not None:
            center = best[2]
            for run_dir in group_dirs.values():
                keep[run_dir].add(center)

    topk = min(subset_size, len(seeds))
    if topk <= 0:
        return

    best_subset_checkpoint = None
    for step in common_steps:
        ranked = sorted(seeds, key=lambda seed: (by_step[step][seed], -seed), reverse=True)
        chosen = ranked[:topk]
        vals = [by_step[step][seed] for seed in chosen]
        item = (mean(vals), step, chosen)
        if best_subset_checkpoint is None or item[:2] > best_subset_checkpoint[:2]:
            best_subset_checkpoint = item
    if best_subset_checkpoint is not None:
        _, step, chosen = best_subset_checkpoint
        for seed in chosen:
            keep[group_dirs[seed]].add(step)

    for width in (3, 5):
        best_subset_window = None
        for idx in range(len(common_steps) - width + 1):
            steps = common_steps[idx : idx + width]
            if any(steps[j + 1] - steps[j] != 100_000 for j in range(width - 1)):
                continue
            seed_means = {
                seed: mean([by_step[step][seed] for step in steps])
                for seed in seeds
            }
            ranked = sorted(seeds, key=lambda seed: (seed_means[seed], -seed), reverse=True)
            chosen = ranked[:topk]
            vals = [seed_means[seed] for seed in chosen]
            center = (steps[0] + steps[-1]) // 2
            item = (mean(vals), steps[-1], center, chosen)
            if best_subset_window is None or item[:2] > best_subset_window[:2]:
                best_subset_window = item
        if best_subset_window is not None:
            _, _, center, chosen = best_subset_window
            for seed in chosen:
                keep[group_dirs[seed]].add(center)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("run_logs/checkpoint_cleanup"))
    parser.add_argument("--subset-size", type=int, default=8)
    parser.add_argument(
        "--drop-unprotected-groups",
        action="store_true",
        help="Delete all params_*.pkl in groups that do not match --protected-group-pattern.",
    )
    parser.add_argument(
        "--protected-group-pattern",
        action="append",
        default=[],
        help="fnmatch pattern for groups whose meaningful checkpoints should be retained.",
    )
    parser.add_argument(
        "--no-per-run-window-centers",
        action="store_true",
        help="Do not keep each seed's individual best window centers; group-level centers are still kept.",
    )
    parser.add_argument("--execute", action="store_true")
    ns = parser.parse_args()

    root = ns.root.resolve()
    ns.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = ns.manifest_dir / f"meaningful_prune_manifest_{time.strftime('%Y%m%d_%H%M%S')}.tsv"

    run_dirs = discover_run_dirs(root)
    checkpoints_by_dir: dict[Path, set[int]] = {}
    points_by_dir: dict[Path, list[tuple[int, float]]] = {}
    keep: dict[Path, set[int]] = defaultdict(set)

    def protected(run_dir: Path) -> bool:
        if not ns.drop_unprotected_groups:
            return True
        group = group_key(run_dir, root).name
        return any(fnmatch.fnmatch(group, pattern) for pattern in ns.protected_group_pattern)

    for run_dir in run_dirs:
        checkpoint_steps = {
            step for path in run_dir.glob("params_*.pkl")
            if (step := checkpoint_step(path)) is not None
        }
        checkpoints_by_dir[run_dir] = checkpoint_steps
        points = read_points(run_dir)
        points_by_dir[run_dir] = points
        if not protected(run_dir):
            continue
        if checkpoint_steps:
            keep[run_dir].add(max(checkpoint_steps))
        if 1_000_000 in checkpoint_steps:
            keep[run_dir].add(1_000_000)
        if 1_500_000 in checkpoint_steps:
            keep[run_dir].add(1_500_000)
        if 2_000_000 in checkpoint_steps:
            keep[run_dir].add(2_000_000)
        best_step = best_eval_step(points, checkpoint_steps)
        if best_step is not None:
            keep[run_dir].add(best_step)
        if not ns.no_per_run_window_centers:
            for width in (3, 5):
                center = best_window_center(points, checkpoint_steps, width)
                if center is not None:
                    keep[run_dir].add(center)

    for group_dirs in latest_seed_dirs(run_dirs, root).values():
        if any(protected(run_dir) for run_dir in group_dirs.values()):
            protected_group_dirs = {
                seed: run_dir for seed, run_dir in group_dirs.items()
                if protected(run_dir)
            }
            add_group_keeps(protected_group_dirs, checkpoints_by_dir, points_by_dir, keep, ns.subset_size)

    rows = []
    delete_count = 0
    keep_count = 0
    delete_bytes = 0
    for run_dir in run_dirs:
        for path in sorted(run_dir.glob("params_*.pkl")):
            step = checkpoint_step(path)
            if step is None:
                continue
            size = path.stat().st_size
            rel = path.relative_to(root)
            if step in keep[run_dir]:
                keep_count += 1
                rows.append(("KEEP", str(rel), str(step), str(size), "meaningful-final-best-window"))
            else:
                delete_count += 1
                delete_bytes += size
                rows.append(("DELETE", str(rel), str(step), str(size), "redundant-intermediate-checkpoint"))

    with manifest.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["action", "path", "step", "bytes", "reason"])
        writer.writerows(rows)

    if ns.execute:
        for action, rel, _, _, _ in rows:
            if action == "DELETE":
                (root / rel).unlink()

    gib = delete_bytes / 1024**3
    mode = "executed" if ns.execute else "dry-run"
    print(f"{mode}: delete_count={delete_count} keep_count={keep_count} reclaim={gib:.2f}GiB")
    print(f"manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
