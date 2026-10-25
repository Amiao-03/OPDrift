#!/usr/bin/env python3
"""Generate resume queues to extend top puzzle-4x4 seed0 configs to 1.5M."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from generate_antmaze_final_16seed_queues import parse_gpus
from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_offline_peaks import (
    peak_point,
    read_points,
    run_dir_with_checkpoint,
    run_dirs_by_seed,
    score_from_summary,
    summarize_group,
)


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


def write_config(path: Path, cfg: dict) -> None:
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
        "restore_path",
        "restore_epoch",
        "start_step",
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
    path.write_text("\n".join(lines) + "\n")


def queue_text(task: int, gpu: int, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: puzzle4x4_task{task}_extend_seed0_gpu{gpu}", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def sanitize_middle(task: int, group: str) -> str:
    prefix = f"P4S_T{task}_"
    middle = group[len(prefix) :] if group.startswith(prefix) else group
    middle = re.sub(r"_(1M|1P5M)$", "", middle)
    middle = re.sub(r"[^A-Za-z0-9_]+", "_", middle)
    return middle


def infer_step_suffix(step: int) -> tuple[str, str]:
    if step >= 1_500_000:
        return "1P5M", "1p5m"
    if step >= 1_000_000:
        return "1M", "1m"
    return str(step), str(step)


def clamp_peak_capture_interval(value, default: int = 50_000) -> int:
    try:
        interval = int(value)
    except (TypeError, ValueError):
        return default
    if interval <= 0:
        return default
    return min(interval, default)


def latest_checkpoint_step(run_dir: Path) -> int | None:
    steps: list[int] = []
    for path in run_dir.glob("params_*.pkl"):
        stem = path.stem
        try:
            steps.append(int(stem.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return max(steps) if steps else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--queue-glob", required=True)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--max-step", type=int, default=1_500_000)
    parser.add_argument("--top-n", type=int, default=2)
    parser.add_argument("--queue-prefix", default=None)
    parser.add_argument("--gpus", default="0,1,2,3,5,7,8,9")
    parser.add_argument("--metric", default="evaluation/success")
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--min-step", type=int, default=2)
    parser.add_argument("--sort-key", choices=("peak", "topk_mean"), default="peak")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = []
    seen: set[str] = set()
    for queue_path in sorted(args.config_dir.glob(args.queue_glob)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            group = str(cfg["run_group"])
            if group in seen:
                continue
            seen.add(group)
            summary = summarize_group(
                args.root / group,
                metric=args.metric,
                scale=args.scale,
                min_step=args.min_step,
                final_step=args.final_step,
                top_k=1,
            )
            if summary is None:
                continue
            run_dirs = run_dirs_by_seed(args.root / group).get(0)
            if not run_dirs:
                continue
            restore_step = args.final_step
            if restore_step <= 0:
                restore_step = max((latest_checkpoint_step(run_dir) or 0) for run_dir in run_dirs)
            run_dir = run_dir_with_checkpoint(run_dirs, restore_step)
            if restore_step <= 0 or run_dir is None:
                continue
            points = read_points(run_dirs, args.metric, args.scale, args.min_step)
            peak = peak_point(points)
            if peak is None:
                continue
            rows.append((score_from_summary(summary, args.sort_key), group, config_path, cfg, run_dir, peak, restore_step))

    rows.sort(reverse=True)
    selected = rows[: args.top_n]
    if not selected:
        raise RuntimeError("no completed configs found to extend")

    gpus = parse_gpus(args.gpus)
    assignments: dict[int, list[tuple[str, str]]] = {gpu: [] for gpu in gpus}
    queue_prefix = args.queue_prefix or f"queue_task{args.task}_extend_seed0"
    args.config_dir.mkdir(parents=True, exist_ok=True)

    for idx, (_, group, config_path, cfg, run_dir, peak, restore_step) in enumerate(selected):
        middle = sanitize_middle(args.task, group)
        step_label, suffix = infer_step_suffix(args.max_step)
        new_cfg = dict(cfg)
        new_cfg["name"] = f"task{args.task}_ext_{middle.lower()}_{suffix}"
        new_cfg["run_group"] = f"P4S_T{args.task}_EXT_{middle}_{step_label}"
        new_cfg["offline_steps"] = args.max_step
        new_cfg["default_seed"] = 0
        new_cfg["eval_interval"] = clamp_peak_capture_interval(new_cfg.get("eval_interval"))
        new_cfg["save_interval"] = clamp_peak_capture_interval(new_cfg.get("save_interval"))
        new_cfg["restore_path"] = str(run_dir)
        new_cfg["restore_epoch"] = restore_step
        new_cfg["start_step"] = restore_step
        new_cfg["selection_policy"] = "best_peak_checkpoint_after_resume"
        new_cfg["notes"] = (
            f"Resume seed0 extension from {group} at step {restore_step}; "
            f"source={config_path.name}; peak={peak[0]}:{peak[1]:.2f}."
        )

        config_name = f"task{args.task}_ext_{middle.lower()}_{suffix}.yaml"
        out_path = args.config_dir / config_name
        gpu = gpus[idx % len(gpus)]
        label = f"t{args.task}_ext_{middle.lower()}"
        assignments[gpu].append((label, config_name))
        print(
            f"selected group={group} source={config_path} "
            f"resume={run_dir} restore_step={restore_step} out={out_path}"
        )
        if not args.dry_run:
            write_config(out_path, new_cfg)

    for gpu in gpus:
        out_queue = args.config_dir / f"{queue_prefix}_gpu{gpu}.yaml"
        text = queue_text(args.task, gpu, assignments[gpu])
        if args.dry_run:
            print(f"--- {out_queue}")
            print(text, end="")
        else:
            out_queue.write_text(text)
            print(out_queue)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
