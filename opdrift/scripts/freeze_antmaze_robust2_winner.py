#!/usr/bin/env python3
"""Freeze a two-seed robust AntMaze winner and generate final queues."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from generate_antmaze_final_16seed_queues import auto_queue_suffix, parse_gpus, parse_seeds, queue_text
from generate_antmaze_giant_extension_queues import write_config
from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_robust2 import best_seed_window, best_shared_window, latest_seed_dir, read_points


def group_config_map(config_dir: Path, queue_glob: str) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for queue_path in sorted(config_dir.glob(queue_glob)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            group = str(cfg["run_group"])
            mapping.setdefault(group, config_path)
    if not mapping:
        raise RuntimeError(f"no groups found for queue_glob={queue_glob}")
    return mapping


def middle_from_group(task: int, group: str, family: str) -> str:
    prefix = f"ANTG_T{task}_{family}_"
    suffix = "_1M"
    if not group.startswith(prefix) or not group.endswith(suffix):
        raise ValueError(f"group does not match {prefix}*{suffix}: {group}")
    return group[len(prefix) : -len(suffix)]


def rank_groups(root: Path, groups: dict[str, Path], seeds: list[int], final_step: int) -> list[tuple]:
    rows = []
    for group, config_path in groups.items():
        group_dir = root / group
        curves: dict[int, dict[int, float]] = {}
        seed_best = []
        finals = []
        complete = True
        seed_dirs = {}
        for seed in seeds:
            run_dir = latest_seed_dir(group_dir, seed)
            seed_dirs[seed] = run_dir.name if run_dir else "NA"
            points = read_points(run_dir) if run_dir else {}
            if final_step not in points:
                complete = False
            curves[seed] = points
            if points:
                latest = max(step for step in points if step <= final_step) if any(step <= final_step for step in points) else None
                if latest is not None:
                    finals.append(points[latest])
                best = best_seed_window({step: val for step, val in points.items() if step <= final_step}, 3)
                if best is not None:
                    seed_best.append(best[0])
        if not complete:
            continue
        shared = best_shared_window({seed: {s: v for s, v in points.items() if s <= final_step} for seed, points in curves.items()}, 3)
        if shared is None:
            continue
        shared_score, shared_window = shared
        per_seed_score = statistics.mean(seed_best) if seed_best else -1.0
        final_mean = statistics.mean(finals) if finals else -1.0
        rows.append(
            (
                shared_score,
                per_seed_score,
                final_mean,
                shared_window[-1],
                group,
                config_path,
                shared_window,
                seed_dirs,
            )
        )
    rows.sort(reverse=True)
    return rows


def write_final_queues(
    out_dir: Path,
    task: int,
    tag: str,
    config_name: str,
    seeds: list[int],
    gpus: list[int],
    dry_run: bool,
) -> list[Path]:
    queue_suffix = auto_queue_suffix(seeds)
    assignments = {gpu: [] for gpu in gpus}
    for idx, seed in enumerate(seeds):
        assignments[gpus[idx % len(gpus)]].append(seed)
    queue_paths = []
    prefix = f"queue_task{task}_{tag}_{queue_suffix}"
    for gpu in gpus:
        queue_path = out_dir / f"{prefix}_gpu{gpu}.yaml"
        text = queue_text(str(task), tag, queue_suffix, config_name, gpu, assignments[gpu])
        queue_paths.append(queue_path)
        if dry_run:
            print(f"--- {queue_path}")
            print(text, end="")
        else:
            queue_path.write_text(text)
    return queue_paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=1, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--family", default="ROB2", help="Run-group family after ANTG_T{task}_, e.g. ROB2 or BROAD2.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--queue-glob", default="queue_task1_rob2_seed0_1_gpu*.yaml")
    parser.add_argument("--tuning-seeds", default="0-1")
    parser.add_argument("--final-seeds", default="0-11")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tuning_seeds = parse_seeds(args.tuning_seeds)
    final_seeds = parse_seeds(args.final_seeds)
    gpus = parse_gpus(args.gpus)
    groups = group_config_map(args.config_dir, args.queue_glob)
    rows = rank_groups(args.root, groups, tuning_seeds, args.final_step)
    if not rows:
        raise RuntimeError("no completed robust candidates found")

    shared_score, per_seed_score, final_mean, _, top_group, source_config, shared_window, seed_dirs = rows[0]
    middle = middle_from_group(args.task, top_group, args.family)
    final_middle = f"{args.family}_{middle}"
    final_tag = "final_" + final_middle.lower()
    final_group = f"ANTG_T{args.task}_FINAL_{final_middle}_1M"
    final_config = f"task{args.task}_{final_tag}_1m.yaml"
    final_config_path = args.config_dir / final_config

    cfg = load_simple_yaml(source_config)
    cfg["name"] = f"task{args.task}_{final_tag}_1m"
    cfg["run_group"] = final_group
    cfg["default_seed"] = 0
    cfg["offline_steps"] = args.final_step
    cfg["selection_policy"] = "best8_shared_window3"
    cfg["notes"] = (
        f"Task{args.task} final frozen from {args.family} two-seed robust validation; "
        f"source={top_group}; tuning_seeds={tuning_seeds}; "
        f"shared_window={shared_window[0]}-{shared_window[-1]}; shared={shared_score:.2f}; "
        f"per_seed_best3_mean={per_seed_score:.2f}; final_mean={final_mean:.2f}."
    )

    print("ranking:")
    for idx, row in enumerate(rows, 1):
        score, per_seed, final, _, group, _, window, dirs = row
        print(
            f"{idx:>2} group={group} shared_window={window[0]}-{window[-1]} "
            f"shared={score:.2f} per_seed_best3={per_seed:.2f} final_mean={final:.2f} "
            f"dirs={dirs}"
        )
    print(f"top_group={top_group}")
    print(f"source_config={source_config}")
    print(f"final_group={final_group}")
    print(f"final_tag={final_tag}")
    print(f"final_config={final_config}")
    print(f"final_config_path={final_config_path}")

    if not args.dry_run:
        write_config(final_config_path, cfg)
    write_final_queues(args.config_dir, args.task, final_tag, final_config, final_seeds, gpus, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
