#!/usr/bin/env python3
"""Generate a narrow actor-only follow-up sweep around the current best task1 seed0 branch."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_final_16seed_queues import parse_gpus
from launch_antmaze_yaml import load_simple_yaml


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


def queue_text(gpu: int, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: puzzle4x4_task1_seed0_surge_gpu{gpu}", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def clamp_peak_capture_interval(value, default: int = 50_000) -> int:
    try:
        interval = int(value)
    except (TypeError, ValueError):
        return default
    if interval <= 0:
        return default
    return min(interval, default)


def base_cfg(source_cfg: dict, offline_steps: int) -> dict:
    cfg = dict(source_cfg)
    cfg.pop("restore_path", None)
    cfg.pop("restore_epoch", None)
    cfg.pop("start_step", None)
    cfg["default_seed"] = 0
    cfg["offline_task"] = "ogbench-puzzle-4x4-100m-sparse-play-task1"
    cfg["offline_steps"] = offline_steps
    cfg["eval_interval"] = clamp_peak_capture_interval(cfg.get("eval_interval"))
    cfg["save_interval"] = clamp_peak_capture_interval(cfg.get("save_interval"))
    cfg["selection_policy"] = "best_peak_checkpoint_task1_seed0_surge"
    return cfg


def make_variants(source_cfg: dict, offline_steps: int) -> list[tuple[str, dict]]:
    cfg = base_cfg(source_cfg, offline_steps)
    agent = dict(cfg.get("agent_overrides", {}))
    target_source = str(agent.get("agent.target_action_source", "actor"))
    eval_source = str(agent.get("agent.eval_action_source", target_source))

    def variant(
        tag: str,
        *,
        bd: float,
        q_coef: float,
        q_start_steps: int,
        target_num_samples: int,
        eval_num_samples: int,
        notes: str,
    ) -> tuple[str, dict]:
        new_cfg = dict(cfg)
        new_agent = dict(agent)
        new_agent.update(
            {
                "agent.normalize_q_loss": True,
                "agent.actor_q_agg": "mean",
                "agent.selection_q_agg": "mean",
                "agent.behavior_distill_coef": bd,
                "agent.q_coef": q_coef,
                "agent.q_start_steps": q_start_steps,
                "agent.target_action_source": target_source,
                "agent.eval_action_source": eval_source,
                "agent.target_num_samples": target_num_samples,
                "agent.eval_num_samples": eval_num_samples,
            }
        )
        new_cfg["agent_overrides"] = new_agent
        suffix = "1p5m" if offline_steps >= 1_500_000 else "1m"
        run_suffix = "1P5M" if offline_steps >= 1_500_000 else "1M"
        new_cfg["name"] = f"task1_surge_{tag}_{suffix}"
        new_cfg["run_group"] = f"P4S_T1_SURGE_{tag.upper()}_{run_suffix}"
        new_cfg["notes"] = notes
        return tag, new_cfg

    return [
        variant(
            "bd1500_q0010_delay300_t32_e64_mean",
            bd=1500.0,
            q_coef=0.01,
            q_start_steps=300_000,
            target_num_samples=32,
            eval_num_samples=64,
            notes="Slightly weaker prior than the current best branch, with the rest fixed.",
        ),
        variant(
            "bd1700_q0010_delay300_t32_e64_mean",
            bd=1700.0,
            q_coef=0.01,
            q_start_steps=300_000,
            target_num_samples=32,
            eval_num_samples=64,
            notes="Slightly stronger prior than the current best branch, with the rest fixed.",
        ),
        variant(
            "bd1600_q0008_delay300_t32_e64_mean",
            bd=1600.0,
            q_coef=0.008,
            q_start_steps=300_000,
            target_num_samples=32,
            eval_num_samples=64,
            notes="Soften Q pressure while preserving the current best branch structure.",
        ),
        variant(
            "bd1600_q0012_delay300_t32_e64_mean",
            bd=1600.0,
            q_coef=0.012,
            q_start_steps=300_000,
            target_num_samples=32,
            eval_num_samples=64,
            notes="Slightly strengthen Q pressure around the current best branch.",
        ),
        variant(
            "bd1600_q0010_delay250_t24_e64_mean",
            bd=1600.0,
            q_coef=0.01,
            q_start_steps=250_000,
            target_num_samples=24,
            eval_num_samples=64,
            notes="Move Q onset earlier toward the historical winner while reducing TD candidate width a bit.",
        ),
        variant(
            "bd1600_q0010_delay350_t40_e96_mean",
            bd=1600.0,
            q_coef=0.01,
            q_start_steps=350_000,
            target_num_samples=40,
            eval_num_samples=96,
            notes="Delay Q further and widen candidate search beyond the current best branch.",
        ),
        variant(
            "bd1800_q0008_delay300_t32_e64_mean",
            bd=1800.0,
            q_coef=0.008,
            q_start_steps=300_000,
            target_num_samples=32,
            eval_num_samples=64,
            notes="Pair stronger prior with softer Q pressure to test a more support-heavy actor-only pocket.",
        ),
        variant(
            "bd1400_q0012_delay300_t32_e64_mean",
            bd=1400.0,
            q_coef=0.012,
            q_start_steps=300_000,
            target_num_samples=32,
            eval_num_samples=64,
            notes="Pair weaker prior with slightly stronger Q pressure for the opposite trade-off.",
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--offline-steps", type=int, default=1_000_000)
    parser.add_argument("--gpus", default="0,1,2,3,5,7")
    parser.add_argument("--queue-prefix", default="queue_task1_seed0_surge")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_cfg = load_simple_yaml(args.source_config)
    variants = make_variants(source_cfg, args.offline_steps)
    gpus = parse_gpus(args.gpus)
    assignments: dict[int, list[tuple[str, str]]] = {gpu: [] for gpu in gpus}

    args.config_dir.mkdir(parents=True, exist_ok=True)
    for idx, (tag, cfg) in enumerate(variants):
        config_name = f"task1_surge_{tag}_{'1p5m' if args.offline_steps >= 1_500_000 else '1m'}.yaml"
        config_path = args.config_dir / config_name
        gpu = gpus[idx % len(gpus)]
        assignments[gpu].append((f"t1_{tag}", config_name))
        print(f"variant={tag} config={config_path} run_group={cfg['run_group']}")
        if not args.dry_run:
            write_config(config_path, cfg)

    for gpu in gpus:
        queue_path = args.config_dir / f"{args.queue_prefix}_gpu{gpu}.yaml"
        text = queue_text(gpu, assignments[gpu])
        if args.dry_run:
            print(f"--- {queue_path}")
            print(text, end="")
        else:
            queue_path.write_text(text)
            print(queue_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
