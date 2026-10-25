#!/usr/bin/env python3
"""Generate a focused task1 seed0 joint sweep for puzzle-4x4.

This wave stays in the same `opdrift-fqlstyle` pocket and only changes
the knobs that are active there:
  - behavior_distill_coef (prior strength)
  - q_coef / q_start_steps (Q pressure and onset)
  - target_action_source / eval_action_source
  - target_num_samples / eval_num_samples

It intentionally avoids spending sweep budget on `teacher_candidate_source`
because that knob does not affect gradients when drift/guidance are disabled
in this pocket.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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


def queue_text(slot: str, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: puzzle4x4_task1_seed0_joint_gpu{slot}", "runs:"]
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


def parse_slots(raw: str) -> list[str]:
    slots: list[str] = []
    for item in raw.split(","):
        slot = item.strip()
        if not slot:
            continue
        if slot in slots:
            raise ValueError(f"Duplicate queue slot: {slot}")
        if not slot[0].isdigit():
            raise ValueError(f"Queue slot must start with a GPU digit: {slot}")
        slots.append(slot)
    if not slots:
        raise ValueError("Queue slot list is empty")
    return slots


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
    cfg["selection_policy"] = "best_peak_checkpoint_task1_seed0_joint"
    return cfg


def make_variants(source_cfg: dict, offline_steps: int) -> list[tuple[str, dict]]:
    cfg = base_cfg(source_cfg, offline_steps)
    agent = dict(cfg.get("agent_overrides", {}))

    def variant(
        tag: str,
        *,
        bd: float,
        q_coef: float,
        q_start_steps: int,
        target_source: str,
        eval_source: str,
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
        new_cfg["name"] = f"task1_joint_{tag}_{suffix}"
        new_cfg["run_group"] = f"P4S_T1_JOINT_{tag.upper()}_{run_suffix}"
        new_cfg["notes"] = notes
        return tag, new_cfg

    return [
        variant(
            "aa_bd1300_q0015_delay300_t16_e64_mean",
            bd=1300.0,
            q_coef=0.015,
            q_start_steps=300_000,
            target_source="actor",
            eval_source="actor",
            target_num_samples=16,
            eval_num_samples=64,
            notes="Bridge branch between the historical winner and the later-Q positive actor branch.",
        ),
        variant(
            "mm_bd1300_q0015_delay300_t16_e64_mean",
            bd=1300.0,
            q_coef=0.015,
            q_start_steps=300_000,
            target_source="mixed",
            eval_source="mixed",
            target_num_samples=16,
            eval_num_samples=64,
            notes="Mirror the bridge branch but let both TD targets and evaluation mix behavior support with actor candidates.",
        ),
        variant(
            "aa_bd1300_q002_delay300_t32_e96_mean",
            bd=1300.0,
            q_coef=0.02,
            q_start_steps=300_000,
            target_source="actor",
            eval_source="actor",
            target_num_samples=32,
            eval_num_samples=96,
            notes="Keep the historical winner's stronger Q pressure, but delay it slightly and widen candidate search.",
        ),
        variant(
            "mm_bd1300_q001_delay350_t32_e96_mean",
            bd=1300.0,
            q_coef=0.01,
            q_start_steps=350_000,
            target_source="mixed",
            eval_source="mixed",
            target_num_samples=32,
            eval_num_samples=96,
            notes="Late-Q mixed branch aligned with the current positive actor timing but retaining behavior support in candidate selection.",
        ),
        variant(
            "aa_bd1600_q0015_delay350_t32_e96_mean",
            bd=1600.0,
            q_coef=0.015,
            q_start_steps=350_000,
            target_source="actor",
            eval_source="actor",
            target_num_samples=32,
            eval_num_samples=96,
            notes="Push prior strength above the historical winner while staying in the late-Q actor-only pocket.",
        ),
        variant(
            "ma_bd1300_q0015_delay300_t16_e64_mean",
            bd=1300.0,
            q_coef=0.015,
            q_start_steps=300_000,
            target_source="mixed",
            eval_source="actor",
            target_num_samples=16,
            eval_num_samples=64,
            notes="Use behavior support only for TD targets while keeping actor-only evaluation.",
        ),
        variant(
            "am_bd1300_q0015_delay300_t16_e64_mean",
            bd=1300.0,
            q_coef=0.015,
            q_start_steps=300_000,
            target_source="actor",
            eval_source="mixed",
            target_num_samples=16,
            eval_num_samples=64,
            notes="Keep TD targets actor-only but allow mixed candidate selection at evaluation.",
        ),
        variant(
            "bb_bd1600_q0015_delay300_t16_e64_mean",
            bd=1600.0,
            q_coef=0.015,
            q_start_steps=300_000,
            target_source="behavior",
            eval_source="behavior",
            target_num_samples=16,
            eval_num_samples=64,
            notes="A deliberately strong behavior-supported control to test whether a near-pure support policy is competitive here.",
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--offline-steps", type=int, default=1_000_000)
    parser.add_argument("--slots", default="8e,8f,9e,9f")
    parser.add_argument("--queue-prefix", default="queue_task1_seed0_joint")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_cfg = load_simple_yaml(args.source_config)
    variants = make_variants(source_cfg, args.offline_steps)
    slots = parse_slots(args.slots)
    assignments: dict[str, list[tuple[str, str]]] = {slot: [] for slot in slots}

    args.config_dir.mkdir(parents=True, exist_ok=True)
    for idx, (tag, cfg) in enumerate(variants):
        suffix = "1p5m" if args.offline_steps >= 1_500_000 else "1m"
        config_name = f"task1_joint_{tag}_{suffix}.yaml"
        config_path = args.config_dir / config_name
        slot = slots[idx % len(slots)]
        assignments[slot].append((f"t1_{tag}", config_name))
        print(f"variant={tag} config={config_path} run_group={cfg['run_group']} slot={slot}")
        if not args.dry_run:
            write_config(config_path, cfg)

    for slot in slots:
        queue_path = args.config_dir / f"{args.queue_prefix}_gpu{slot}.yaml"
        text = queue_text(slot, assignments[slot])
        if args.dry_run:
            print(f"--- {queue_path}")
            print(text, end="")
        else:
            queue_path.write_text(text)
            print(queue_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
