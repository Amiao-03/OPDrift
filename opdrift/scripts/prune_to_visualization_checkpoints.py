#!/usr/bin/env python3
"""Keep only visualization-oriented checkpoints for completed AntMaze finals.

This deletes params_*.pkl files only. It never deletes eval.csv, train.csv,
flags.json, logs, YAML configs, reports, or manifests.

For each configured final group, it keeps:
  - the center checkpoint of the best top-k contiguous 3-eval window;
  - the final checkpoint for those same top-k seeds.

Everything else under --root is considered disposable model state.
"""

from __future__ import annotations

import argparse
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


def seed_from_dir(path: Path) -> int | None:
    match = SEED_RE.search(path.name)
    return int(match.group(1)) if match else None


def checkpoint_step(path: Path) -> int | None:
    match = PARAM_RE.match(path.name)
    return int(match.group(1)) if match else None


def checkpoint_label(step: int) -> str:
    if step % 1_000_000 == 0:
        return f"{step // 1_000_000}M"
    if step >= 1_000_000:
        return f"{step / 1_000_000:.1f}M"
    return f"{step // 1000}k"


def read_points(run_dir: Path) -> list[tuple[int, float]]:
    eval_path = run_dir / "eval.csv"
    if not eval_path.exists():
        return []
    points: list[tuple[int, float]] = []
    with eval_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if "step" not in (reader.fieldnames or []) or "evaluation/success" not in (reader.fieldnames or []):
            return []
        for row in reader:
            try:
                step = int(float(row["step"]))
                value = float(row["evaluation/success"]) * 100.0
            except (TypeError, ValueError):
                continue
            if step > 1:
                points.append((step, value))
    return sorted(points)


def latest_seed_dirs(group_dir: Path) -> dict[int, Path]:
    by_seed: dict[int, list[Path]] = defaultdict(list)
    for child in group_dir.iterdir() if group_dir.exists() else []:
        if not child.is_dir():
            continue
        seed = seed_from_dir(child)
        if seed is not None and (child / "eval.csv").exists():
            by_seed[seed].append(child)
    return {seed: sorted(paths)[-1] for seed, paths in by_seed.items()}


def parse_group_spec(raw: str) -> tuple[str, int]:
    if ":" not in raw:
        return raw, 8
    group, topk_s = raw.rsplit(":", 1)
    return group, int(topk_s)


def best_topk_window3(group_dir: Path, topk: int) -> tuple[int, int, int, list[int], float] | None:
    seed_dirs = latest_seed_dirs(group_dir)
    if not seed_dirs:
        return None
    points_by_seed = {seed: read_points(run_dir) for seed, run_dir in seed_dirs.items()}
    by_step: dict[int, dict[int, float]] = defaultdict(dict)
    for seed, points in points_by_seed.items():
        available = {checkpoint_step(path) for path in seed_dirs[seed].glob("params_*.pkl")}
        for step, value in points:
            if step in available:
                by_step[step][seed] = value
    seeds = sorted(seed for seed, points in points_by_seed.items() if points)
    common_steps = sorted(by_step)
    best = None
    for idx in range(len(common_steps) - 2):
        steps = common_steps[idx : idx + 3]
        if steps[1] - steps[0] != 100_000 or steps[2] - steps[1] != 100_000:
            continue
        eligible = [
            seed for seed in seeds
            if all(seed in by_step[step] for step in steps)
        ]
        if len(eligible) < min(topk, len(seeds)):
            continue
        seed_means = {
            seed: mean([by_step[step][seed] for step in steps])
            for seed in eligible
        }
        chosen = sorted(eligible, key=lambda seed: (seed_means[seed], -seed), reverse=True)[: min(topk, len(eligible))]
        value = mean([seed_means[seed] for seed in chosen])
        item = (value, steps[-1], steps[0], steps[2], chosen)
        if best is None or item[:2] > best[:2]:
            best = item
    if best is None:
        return None
    value, _, start, end, chosen = best
    center = (start + end) // 2
    return start, center, end, chosen, value


def best_topk_final(group_dir: Path, topk: int) -> tuple[int, list[int], float] | None:
    seed_dirs = latest_seed_dirs(group_dir)
    finals = []
    for seed, run_dir in seed_dirs.items():
        steps = [
            step for step in (
                checkpoint_step(path) for path in run_dir.glob("params_*.pkl")
            )
            if step is not None
        ]
        if not steps:
            continue
        final_step = max(steps)
        values = dict(read_points(run_dir))
        value = values.get(final_step)
        if value is None:
            continue
        finals.append((value, seed, final_step))
    if not finals:
        return None
    final_step = max(step for _, _, step in finals)
    final_at_step = [(value, seed) for value, seed, step in finals if step == final_step]
    chosen_pairs = sorted(final_at_step, key=lambda item: (item[0], -item[1]), reverse=True)[: min(topk, len(final_at_step))]
    chosen = [seed for _, seed in chosen_pairs]
    return final_step, chosen, mean([value for value, _ in chosen_pairs])


def discover_param_files(root: Path) -> list[Path]:
    files = []
    for current, _, names in os.walk(root):
        for name in names:
            if PARAM_RE.match(name):
                files.append(Path(current) / name)
    return sorted(files)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("run_logs/checkpoint_cleanup"))
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help="Final group to protect, optionally GROUP:TOPK. Defaults protect completed AntMaze large finals.",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest_dir / f"visualization_prune_manifest_{time.strftime('%Y%m%d_%H%M%S')}.tsv"
    keep_plan = args.group or [
        "ANTL_T1_FINAL_DELAY100_BD010_1P5M:8",
        "ANTL_T2_FINAL_D8_BD010_1P5M:8",
        "ANTL_T3_FINAL_D8_BD010_1P5M:8",
        "ANTL_T4_FINAL_DRIFT004_BD010_1P5M:8",
        "ANTL_T5_FINAL_P2_D9_BD010_1P5M:4",
    ]

    keep_files: set[Path] = set()
    summaries = []
    for raw in keep_plan:
        group, topk = parse_group_spec(raw)
        group_dir = root / group
        selected = best_topk_window3(group_dir, topk)
        if selected is None:
            fallback = best_topk_final(group_dir, topk)
            if fallback is None:
                summaries.append(f"{group}: no protected window/final found")
                continue
            final_step, chosen, value = fallback
            seed_dirs = latest_seed_dirs(group_dir)
            for seed in chosen:
                final_path = seed_dirs[seed] / f"params_{final_step}.pkl"
                if final_path.exists():
                    keep_files.add(final_path.resolve())
            summaries.append(
                f"{group}: fallback keep top{topk} final seeds={chosen} "
                f"step={checkpoint_label(final_step)} mean={value:.2f}"
            )
            continue
        start, center, end, chosen, value = selected
        seed_dirs = latest_seed_dirs(group_dir)
        for seed in chosen:
            run_dir = seed_dirs[seed]
            center_path = run_dir / f"params_{center}.pkl"
            if center_path.exists():
                keep_files.add(center_path.resolve())
            steps = [
                step for step in (
                    checkpoint_step(path) for path in run_dir.glob("params_*.pkl")
                )
                if step is not None
            ]
            if steps:
                final_path = run_dir / f"params_{max(steps)}.pkl"
                if final_path.exists():
                    keep_files.add(final_path.resolve())
        summaries.append(
            f"{group}: keep top{topk} seeds={chosen} "
            f"window={checkpoint_label(start)}-{checkpoint_label(end)}@{checkpoint_label(center)} "
            f"mean={value:.2f}; plus same seeds final checkpoints"
        )

    rows = []
    delete_count = 0
    keep_count = 0
    delete_bytes = 0
    for path in discover_param_files(root):
        size = path.stat().st_size
        rel = path.relative_to(root)
        if path.resolve() in keep_files:
            keep_count += 1
            rows.append(("KEEP", str(rel), str(size), "visualization-selected-window-or-final"))
        else:
            delete_count += 1
            delete_bytes += size
            rows.append(("DELETE", str(rel), str(size), "not-in-visualization-keep-set"))

    with manifest.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["action", "path", "bytes", "reason"])
        writer.writerows(rows)

    if args.execute:
        for action, rel, _, _ in rows:
            if action == "DELETE":
                (root / rel).unlink()

    for summary in summaries:
        print(summary)
    mode = "executed" if args.execute else "dry-run"
    print(f"{mode}: delete_count={delete_count} keep_count={keep_count} reclaim={delete_bytes / 1024**3:.2f}GiB")
    print(f"manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
