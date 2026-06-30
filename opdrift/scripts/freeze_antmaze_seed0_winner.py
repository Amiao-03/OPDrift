#!/usr/bin/env python3
"""Freeze the best seed0 AntMaze sweep config into a final-run config."""

from __future__ import annotations

import argparse
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_seed0_windows import best_window, latest_seed0_dir, read_points


def task_group_parts(task: int, group: str, group_prefix: str) -> tuple[str, str, str]:
    prefix = f"{group_prefix}_T{task}_"
    for suffix, config_suffix in (("_1P5M", "1p5m"), ("_1M", "1m")):
        if group.startswith(prefix) and group.endswith(suffix):
            middle = group[len(prefix) : -len(suffix)]
            if middle.startswith("FINAL_"):
                middle = middle[len("FINAL_") :]
            return middle, suffix, config_suffix
    raise ValueError(f"{group} is not a {group_prefix} task{task} 1M/1.5M group")


def task_middle(task: int, group: str, group_prefix: str) -> str:
    middle, _, _ = task_group_parts(task, group, group_prefix)
    if middle.startswith("FINAL_"):
        middle = middle[len("FINAL_") :]
    return middle


def seed0_queue_groups(task: int, config_dir: Path, queue_glob: str | None = None) -> list[str]:
    groups: list[str] = []
    pattern = queue_glob or f"queue_task{task}_seed0_sweep_gpu*.yaml"
    for queue_path in sorted(config_dir.glob(pattern)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            group = str(cfg["run_group"])
            if group not in groups:
                groups.append(group)
    if not groups:
        raise RuntimeError(f"no task{task} seed0 queue groups found under {config_dir}")
    return groups


def discover_top_group(
    task: int,
    root: Path,
    final_step: int,
    allowed_groups: list[str] | None,
    group_prefix: str,
) -> str:
    rows = []
    if allowed_groups is None:
        group_dirs = sorted(root.glob(f"{group_prefix}_T{task}*"))
    else:
        group_dirs = [root / group for group in allowed_groups]

    for group_dir in group_dirs:
        if "_FINAL_" in group_dir.name:
            continue
        run_dir = latest_seed0_dir(group_dir)
        if run_dir is None:
            continue
        points = read_points(run_dir)
        if not points or not any(step == final_step for step, _ in points):
            continue
        final = next(value for step, value in points if step == final_step)
        best_step, best = max(points, key=lambda item: (item[1], item[0]))
        bw3 = best_window(points, 3, 0)
        bw3_post1m = best_window(points, 3, 1_000_000)
        if bw3 is None:
            continue
        rows.append(
            (
                bw3[0],
                bw3_post1m[0] if bw3_post1m else -1.0,
                final,
                best,
                group_dir.name,
                best_step,
            )
        )
    if not rows:
        raise RuntimeError(f"no completed task{task} seed0 groups found under {root}")
    rows.sort(reverse=True)
    return rows[0][4]


def find_source_config(task: int, group: str, config_dir: Path) -> Path:
    matches = []
    for path in sorted(config_dir.glob(f"task{task}_*.yaml")):
        cfg = load_simple_yaml(path)
        if cfg.get("run_group") == group:
            matches.append(path)
    if not matches:
        raise FileNotFoundError(f"no task{task} config found for run_group={group}")
    return matches[0]


def scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text or any(char.isspace() for char in text) or ":" in text or "#" in text:
        return '"' + text.replace('"', '\\"') + '"'
    return text


def write_config(
    source: Path,
    dest: Path,
    task: int,
    final_tag: str,
    final_group: str,
    top_group: str,
    config_suffix: str,
) -> None:
    cfg = load_simple_yaml(source)
    cfg["name"] = f"task{task}_{final_tag}_{config_suffix}"
    cfg["run_group"] = final_group
    cfg["default_seed"] = 0
    cfg["selection_policy"] = "best_intermediate_checkpoint"
    cfg["notes"] = f"Task{task} frozen final config after seed0 full-window sweep; source={top_group}."

    top_keys = [
        "name",
        "mode",
        "offline_task",
        "default_seed",
        "run_group",
        "offline_steps",
        "eval_interval",
        "eval_episodes",
        "log_interval",
        "save_interval",
        "selection_metric",
        "selection_policy",
        "notes",
    ]
    lines: list[str] = []
    for key in top_keys:
        if key in cfg:
            lines.append(f"{key}: {scalar(cfg[key])}")
    if cfg.get("flags"):
        lines.append("flags:")
        for key, value in cfg["flags"].items():
            lines.append(f"  {key}: {scalar(value)}")
    lines.append("agent_overrides:")
    for key, value in cfg.get("agent_overrides", {}).items():
        lines.append(f"  {key}: {scalar(value)}")
    dest.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_large_multitask"))
    parser.add_argument("--final-step", type=int, default=1_500_000)
    parser.add_argument(
        "--group-prefix",
        default="ANTL",
        help="Run-group family prefix, e.g. ANTL for large or ANTG for giant.",
    )
    parser.add_argument(
        "--queue-glob",
        default=None,
        help="Queue filename glob under --config-dir for the current seed0 sweep.",
    )
    parser.add_argument(
        "--include-all-groups",
        action="store_true",
        help="Consider all historical ANTL_T{task} groups instead of only current seed0 queue groups.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    allowed_groups = None if args.include_all_groups else seed0_queue_groups(args.task, args.config_dir, args.queue_glob)
    top_group = discover_top_group(args.task, args.root, args.final_step, allowed_groups, args.group_prefix)
    middle, suffix, config_suffix = task_group_parts(args.task, top_group, args.group_prefix)
    final_tag = "final_" + middle.lower()
    final_group = f"{args.group_prefix}_T{args.task}_FINAL_{middle}{suffix}"
    final_config = f"task{args.task}_{final_tag}_{config_suffix}.yaml"
    source_config = find_source_config(args.task, top_group, args.config_dir)
    final_config_path = args.config_dir / final_config

    if not args.dry_run:
        write_config(source_config, final_config_path, args.task, final_tag, final_group, top_group, config_suffix)

    print(f"top_group={top_group}")
    print(f"source_config={source_config}")
    print(f"final_group={final_group}")
    print(f"final_tag={final_tag}")
    print(f"final_config={final_config}")
    print(f"final_config_path={final_config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
