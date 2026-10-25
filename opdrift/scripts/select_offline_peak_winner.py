#!/usr/bin/env python3
"""Select the best config by single-checkpoint peak metric."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from summarize_offline_peaks import queue_group_names, score_from_summary, summarize_group


def find_source_config(config_dir: Path, run_group: str) -> Path:
    matches = []
    for path in sorted(config_dir.glob("*.yaml")):
        cfg = load_simple_yaml(path)
        if str(cfg.get("run_group")) == run_group:
            matches.append(path)
    if not matches:
        raise FileNotFoundError(f"no config found for run_group={run_group} under {config_dir}")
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


def infer_step_suffix(offline_steps: int) -> tuple[str, str]:
    if offline_steps >= 1_500_000:
        return "1P5M", "1p5m"
    return "1M", "1m"


def clamp_peak_capture_interval(value, default: int = 50_000) -> int:
    try:
        interval = int(value)
    except (TypeError, ValueError):
        return default
    if interval <= 0:
        return default
    return min(interval, default)


def sanitize_final_config(
    source_cfg: dict,
    winner_group: str,
    task: int,
    final_tag: str,
) -> tuple[dict, str, str]:
    cfg = dict(source_cfg)
    cfg.pop("restore_path", None)
    cfg.pop("restore_epoch", None)
    cfg.pop("start_step", None)
    cfg["default_seed"] = 0
    cfg["selection_policy"] = "best_intermediate_peak_checkpoint"
    cfg["eval_interval"] = clamp_peak_capture_interval(cfg.get("eval_interval"))
    cfg["save_interval"] = clamp_peak_capture_interval(cfg.get("save_interval"))
    offline_steps = int(cfg.get("offline_steps", 1_000_000))
    step_suffix, config_suffix = infer_step_suffix(offline_steps)
    cfg["name"] = f"task{task}_final_{final_tag}_{config_suffix}"
    cfg["run_group"] = f"P4S_T{task}_FINAL_{final_tag.upper()}_{step_suffix}"
    cfg["notes"] = f"Peak-selected final config for task{task}; source={winner_group}."
    return cfg, step_suffix, config_suffix


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+", help="Group names or glob patterns under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--queue-glob", default=None)
    parser.add_argument("--metric", default="evaluation/success")
    parser.add_argument("--scale", type=float, default=100.0)
    parser.add_argument("--min-step", type=int, default=50_000)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--sort-key", choices=("peak", "topk_mean"), default="peak")
    parser.add_argument("--task", type=int, choices=(1, 2, 3, 4, 5), default=None)
    parser.add_argument("--write-final-config", action="store_true")
    parser.add_argument("--final-tag", default="peak")
    parser.add_argument("--final-config-name", default=None)
    args = parser.parse_args()

    allowed_groups: set[str] | None = None
    if args.queue_glob is not None:
        allowed_groups = queue_group_names(args.config_dir, args.queue_glob)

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
    if allowed_groups is not None:
        group_dirs = [group_dir for group_dir in group_dirs if group_dir.name in allowed_groups]

    winner = None
    for group_dir in group_dirs:
        summary = summarize_group(
            group_dir,
            metric=args.metric,
            scale=args.scale,
            min_step=args.min_step,
            final_step=args.final_step,
            top_k=args.top_k,
        )
        if summary is None:
            continue
        if winner is None or score_from_summary(summary, args.sort_key) > score_from_summary(winner, args.sort_key):
            winner = summary

    if winner is None:
        raise RuntimeError("no completed groups with usable peak checkpoints were found")

    config_path = find_source_config(args.config_dir, winner["group"])
    peak = winner["peak"]
    peak_step, peak_value = peak[0], peak[1]
    print(f"winner_group={winner['group']}")
    print(f"winner_config={config_path.name}")
    print(f"winner_config_path={config_path.resolve()}")
    print(f"winner_peak_step={peak_step}")
    print(f"winner_peak_value={peak_value:.6f}")
    if len(peak) > 2:
        print(f"winner_peak_secondary={peak[2]:.6f}")
    print(f"winner_peak_seed={winner['peak_seed']}")
    if winner["topk_stats"] is not None:
        mean, std = winner["topk_stats"]
        print(f"winner_topk_mean={mean:.6f}")
        print(f"winner_topk_std={std:.6f}")
    if args.write_final_config:
        if args.task is None:
            match = re.search(r"P4S_T(\d+)_", winner["group"])
            if not match:
                raise ValueError("--task is required when task id cannot be inferred from winner group")
            task = int(match.group(1))
        else:
            task = args.task
        source_cfg = load_simple_yaml(config_path)
        final_cfg, step_suffix, config_suffix = sanitize_final_config(source_cfg, winner["group"], task, args.final_tag)
        final_name = args.final_config_name or f"task{task}_final_{args.final_tag}_{config_suffix}.yaml"
        final_path = args.config_dir / final_name
        write_config(final_path, final_cfg)
        print(f"final_group={final_cfg['run_group']}")
        print(f"final_tag={args.final_tag}")
        print(f"final_config={final_name}")
        print(f"final_config_path={final_path.resolve()}")
        print(f"final_step_suffix={step_suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
