#!/usr/bin/env python3
"""Generate a non-launch queue file used to whitelist seed0 tuning configs.

This queue is not intended for execution. It exists so winner-selection and
extension scripts can use one queue glob that covers all *queued* seed0 tuning
families for a given puzzle task, without accidentally including final 12-seed
queues or stray YAMLs that were never part of a launched/planned seed0 wave.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue


def queue_text(task: int, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: puzzle4x4_task{task}_seed0_allfamilies_gpu0", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def matches_task(cfg: dict, task: int) -> bool:
    offline_task = str(cfg.get("offline_task", ""))
    return offline_task == f"ogbench-puzzle-4x4-100m-sparse-play-task{task}"


def usable_run_group(cfg: dict, task: int) -> bool:
    run_group = str(cfg.get("run_group", "")).strip()
    if not run_group.startswith(f"P4S_T{task}_"):
        return False
    if run_group.startswith(f"P4S_T{task}_FINAL_"):
        return False
    return True


def is_seed0_queue(queue: dict) -> bool:
    runs = queue.get("runs", [])
    if not runs:
        return False
    seeds = []
    for run in runs:
        try:
            seeds.append(int(run.get("seed", 0)))
        except (TypeError, ValueError):
            return False
    return all(seed == 0 for seed in seeds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--out-queue", type=Path, required=True)
    parser.add_argument(
        "--queue-glob",
        default=None,
        help="Optional queue glob. Defaults to queue_task<TASK>_*gpu*.yaml under --config-dir.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs: list[tuple[str, str]] = []
    seen_groups: set[str] = set()
    queue_glob = args.queue_glob or f"queue_task{args.task}_*gpu*.yaml"
    for queue_path in sorted(args.config_dir.glob(queue_glob)):
        if queue_path.resolve() == args.out_queue.resolve():
            continue
        if "allfamilies" in queue_path.stem:
            continue
        queue = load_queue(queue_path)
        if not is_seed0_queue(queue):
            continue
        for run in queue.get("runs", []):
            config_name = str(run["config"])
            config_path = (queue_path.parent / config_name).resolve()
            cfg = load_simple_yaml(config_path)
            if not matches_task(cfg, args.task):
                continue
            if not usable_run_group(cfg, args.task):
                continue
            run_group = str(cfg["run_group"])
            if run_group in seen_groups:
                continue
            seen_groups.add(run_group)
            runs.append((config_path.stem, config_path.name))

    if not runs:
        raise RuntimeError(f"no task{args.task} seed0 tuning configs found under {args.config_dir}")

    text = queue_text(args.task, runs)
    if args.dry_run:
        print(text, end="")
    else:
        args.out_queue.write_text(text)
        print(args.out_queue)
        print(f"run_count={len(runs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
