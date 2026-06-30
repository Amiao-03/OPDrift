#!/usr/bin/env python3
"""Generate resume queues to extend top giant AntMaze seed0 configs to 1.5M."""

from __future__ import annotations

import argparse
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from launch_antmaze_yaml_queue import load_queue, resolve_config
from summarize_antmaze_seed0_windows import best_window, latest_seed0_dir, read_points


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
    lines = [f"name: antmaze_giant_task{task}_extend_seed0_gpu{gpu}", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--queue-glob", required=True)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--max-step", type=int, default=1_500_000)
    parser.add_argument("--top-n", type=int, default=4)
    parser.add_argument("--queue-prefix", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = []
    for queue_path in sorted(args.config_dir.glob(args.queue_glob)):
        queue = load_queue(queue_path)
        for run in queue["runs"]:
            config_path = resolve_config(queue_path, str(run["config"]))
            cfg = load_simple_yaml(config_path)
            group = str(cfg["run_group"])
            run_dir = latest_seed0_dir(args.root / group)
            if run_dir is None or not (run_dir / f"params_{args.final_step}.pkl").exists():
                continue
            points = [(step, value) for step, value in read_points(run_dir) if step <= args.final_step]
            bw3 = best_window(points, 3, 0)
            if bw3 is None:
                continue
            final = dict(points).get(args.final_step, -1.0)
            best_step, best_value = max(points, key=lambda item: (item[1], item[0]))
            rows.append((bw3[0], final, best_value, group, config_path, cfg, run_dir, best_step))

    rows.sort(reverse=True)
    selected = rows[: args.top_n]
    if not selected:
        raise RuntimeError("no completed configs found to extend")

    queue_prefix = args.queue_prefix or f"queue_task{args.task}_extend_seed0"
    assignments: dict[int, list[tuple[str, str]]] = {gpu: [] for gpu in range(8)}
    for idx, (_, _, _, group, config_path, cfg, run_dir, _) in enumerate(selected):
        middle = group
        prefix = f"ANTG_T{args.task}_"
        if middle.startswith(prefix):
            middle = middle[len(prefix) :]
        if middle.endswith("_1M"):
            middle = middle[:-3]
        new_group = f"ANTG_T{args.task}_EXT_{middle}_1P5M"
        new_name = f"giant_task{args.task}_ext_{middle.lower()}_1p5m"
        config_name = f"task{args.task}_ext_{middle.lower()}_1p5m.yaml"
        new_cfg = dict(cfg)
        new_cfg["name"] = new_name
        new_cfg["run_group"] = new_group
        new_cfg["offline_steps"] = args.max_step
        new_cfg["save_interval"] = 100_000
        new_cfg["restore_path"] = str(run_dir)
        new_cfg["restore_epoch"] = args.final_step
        new_cfg["start_step"] = args.final_step
        new_cfg["selection_policy"] = "best_contiguous_window3_after_resume"
        new_cfg["notes"] = f"Resume extension from {group} at {args.final_step} to test 1.5M late trend."
        out_config = args.config_dir / config_name
        assignments[idx % 8].append((f"gt{args.task}_ext_{middle.lower()}_seed00", config_name))
        print(f"selected group={group} source={config_path} resume={run_dir} out={out_config}")
        if not args.dry_run:
            write_config(out_config, new_cfg)

    for gpu in range(8):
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
