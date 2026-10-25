#!/usr/bin/env python3
"""Generate narrow follow-up seed0 sweeps for puzzle-4x4 tasks 1-5."""

from __future__ import annotations

import argparse
import re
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


def queue_text(task: int, gpu: int, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: puzzle4x4_task{task}_seed0_follow_gpu{gpu}", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def clip_round(value: float, lo: float, digits: int) -> float:
    return round(max(lo, value), digits)


def sanitize_token(text: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return token or "base"


def clamp_peak_capture_interval(value, default: int = 50_000) -> int:
    try:
        interval = int(value)
    except (TypeError, ValueError):
        return default
    if interval <= 0:
        return default
    return min(interval, default)


def base_cfg_for_task(source_cfg: dict, task: int, source_tag: str, offline_steps: int) -> dict:
    cfg = dict(source_cfg)
    cfg.pop("restore_path", None)
    cfg.pop("restore_epoch", None)
    cfg.pop("start_step", None)
    cfg["default_seed"] = 0
    cfg["offline_task"] = f"ogbench-puzzle-4x4-100m-sparse-play-task{task}"
    cfg["offline_steps"] = offline_steps
    cfg["eval_interval"] = clamp_peak_capture_interval(cfg.get("eval_interval"))
    cfg["save_interval"] = clamp_peak_capture_interval(cfg.get("save_interval"))
    cfg["selection_policy"] = f"best_peak_checkpoint_task{task}_seed0_followup"
    cfg["notes"] = f"Task{task} seed0 micro-tune derived from {source_tag}."
    return cfg


def task1_same_mode_variant_cfgs(source_cfg: dict, source_tag: str, offline_steps: int) -> list[tuple[str, dict]]:
    cfg = base_cfg_for_task(source_cfg, 1, source_tag, offline_steps)
    agent = dict(cfg.get("agent_overrides", {}))
    bd = float(agent.get("agent.behavior_distill_coef", 10.0))
    drift = float(agent.get("agent.drift_coef", 0.01))
    bdrift = float(agent.get("agent.behavior_drift_coef", 0.0))
    target_source = str(agent.get("agent.target_action_source", "actor"))
    eval_source = str(agent.get("agent.eval_action_source", target_source))
    target_num_samples = int(float(agent.get("agent.target_num_samples", 1)))
    eval_num_samples = int(float(agent.get("agent.eval_num_samples", 1)))

    def make_variant(tag: str, updates: dict, notes: str) -> tuple[str, dict]:
        new_cfg = dict(cfg)
        new_agent = dict(agent)
        new_agent.update(updates)
        new_cfg["agent_overrides"] = new_agent
        new_cfg["notes"] = notes
        new_cfg["name"] = f"task1_follow_{tag}_{'1p5m' if int(new_cfg.get('offline_steps', 1_000_000)) >= 1_500_000 else '1m'}"
        new_cfg["run_group"] = f"P4S_T1_FOLLOW_{tag.upper()}_{'1P5M' if int(new_cfg.get('offline_steps', 1_000_000)) >= 1_500_000 else '1M'}"
        return tag, new_cfg

    stronger_bd = round(max(bd * 2.0, bd + 300.0), 3)
    strongest_bd = round(max(bd * 3.0, bd + 1000.0), 3)

    def delayed_q_updates(
        *,
        q_coef: float,
        start_steps: int,
        selection_q_agg: str,
        target_samples: int,
        eval_samples: int,
        extra: dict | None = None,
    ) -> dict:
        updates = {
            "agent.normalize_q_loss": True,
            "agent.actor_q_agg": "mean",
            "agent.q_coef": q_coef,
            "agent.q_start_steps": start_steps,
            "agent.target_action_source": target_source,
            "agent.target_num_samples": max(target_num_samples, target_samples),
            "agent.eval_action_source": eval_source,
            "agent.eval_num_samples": max(eval_num_samples, eval_samples),
            "agent.selection_q_agg": selection_q_agg,
        }
        if "agent.refine_start_steps" in agent:
            updates["agent.refine_start_steps"] = start_steps
        if "agent.drift_coef" in agent:
            updates["agent.drift_coef"] = round(max(drift, 0.01), 4)
        if "agent.behavior_drift_coef" in agent:
            updates["agent.behavior_drift_coef"] = round(max(bdrift, 0.1), 4)
        if extra:
            updates.update(extra)
        return updates

    lower_q_delay = {
        "agent.normalize_q_loss": True,
        "agent.actor_q_agg": "mean",
        "agent.q_coef": 0.1,
        "agent.q_start_steps": 150000,
    }
    if "agent.refine_start_steps" in agent:
        lower_q_delay["agent.refine_start_steps"] = 150000

    variants: list[tuple[str, dict]] = []
    variants.append(
        make_variant(
            "same_base",
            {},
            "Task1 same-mode follow-up control: keep the current winner hyperparameters unchanged.",
        )
    )
    variants.append(
        make_variant(
            f"same_bd{sanitize_token(str(stronger_bd))}",
            {
                "agent.behavior_distill_coef": stronger_bd,
            },
            "Task1 same-mode follow-up: push behavior distillation substantially higher without changing the mode.",
        )
    )
    variants.append(
        make_variant(
            f"same_bd{sanitize_token(str(strongest_bd))}_q005_delay200",
            {
                "agent.behavior_distill_coef": strongest_bd,
                **delayed_q_updates(
                    q_coef=0.05,
                    start_steps=200000,
                    selection_q_agg=str(agent.get("agent.selection_q_agg", "min")),
                    target_samples=target_num_samples,
                    eval_samples=max(8, eval_num_samples),
                ),
            },
            "Task1 same-mode follow-up: much stronger behavior regularization plus a slower Q turn-on inside the same mode.",
        )
    )
    variants.append(
        make_variant(
            f"same_bd{sanitize_token(str(strongest_bd))}_q002_delay250",
            {
                "agent.behavior_distill_coef": strongest_bd,
                **delayed_q_updates(
                    q_coef=0.02,
                    start_steps=250000,
                    selection_q_agg=str(agent.get("agent.selection_q_agg", "min")),
                    target_samples=max(8, target_num_samples),
                    eval_samples=max(16, eval_num_samples),
                ),
            },
            "Task1 same-mode follow-up: push the actor closer to the dataset and keep Q influence very delayed.",
        )
    )
    variants.append(
        make_variant(
            "same_wide32_q005_delay200_min",
            delayed_q_updates(
                q_coef=0.05,
                start_steps=200000,
                selection_q_agg="min",
                target_samples=8,
                eval_samples=32,
            ),
            "Task1 same-mode follow-up: widen evaluation search to 32 samples while preserving the current action source.",
        )
    )
    variants.append(
        make_variant(
            "same_wide32_q005_delay200_mean",
            delayed_q_updates(
                q_coef=0.05,
                start_steps=200000,
                selection_q_agg="mean",
                target_samples=8,
                eval_samples=32,
            ),
            "Task1 same-mode follow-up: same widened search but switch candidate ranking to mean-Q.",
        )
    )
    variants.append(
        make_variant(
            "same_wide64_q002_delay250_min",
            delayed_q_updates(
                q_coef=0.02,
                start_steps=250000,
                selection_q_agg="min",
                target_samples=16,
                eval_samples=64,
                extra={"agent.behavior_distill_coef": strongest_bd},
            ),
            "Task1 same-mode follow-up: most conservative branch with 64-way evaluation and very late Q pressure.",
        )
    )
    variants.append(
        make_variant(
            "same_wide64_q002_delay250_mean",
            delayed_q_updates(
                q_coef=0.02,
                start_steps=250000,
                selection_q_agg="mean",
                target_samples=16,
                eval_samples=64,
                extra={"agent.behavior_distill_coef": strongest_bd},
            ),
            "Task1 same-mode follow-up: 64-way evaluation with mean-Q selection while staying in the exact same mode.",
        )
    )
    return variants


def variant_cfgs(source_cfg: dict, task: int, source_tag: str, offline_steps: int) -> list[tuple[str, dict]]:
    if task == 1:
        return task1_same_mode_variant_cfgs(source_cfg, source_tag, offline_steps)

    cfg = base_cfg_for_task(source_cfg, task, source_tag, offline_steps)
    agent = dict(cfg.get("agent_overrides", {}))
    bd = float(agent.get("agent.behavior_distill_coef", 10.0))
    drift = float(agent.get("agent.drift_coef", 0.01))
    bdrift = float(agent.get("agent.behavior_drift_coef", 0.1))
    opd = float(agent.get("agent.opd_neg_weight", 0.0))

    variants: list[tuple[str, dict]] = []

    def make_variant(tag: str, updates: dict) -> tuple[str, dict]:
        new_cfg = dict(cfg)
        new_agent = dict(agent)
        new_agent.update(updates)
        new_cfg["agent_overrides"] = new_agent
        new_cfg["name"] = f"task{task}_follow_{tag}_{'1p5m' if int(new_cfg.get('offline_steps', 1_000_000)) >= 1_500_000 else '1m'}"
        new_cfg["run_group"] = f"P4S_T{task}_FOLLOW_{tag.upper()}_{'1P5M' if int(new_cfg.get('offline_steps', 1_000_000)) >= 1_500_000 else '1M'}"
        return tag, new_cfg

    variants.append(make_variant("base", {}))
    variants.append(make_variant(f"bd{sanitize_token(str(clip_round(bd / 2.0, 0.3, 3)))}", {"agent.behavior_distill_coef": clip_round(bd / 2.0, 0.3, 3)}))
    variants.append(make_variant(f"bd{sanitize_token(str(round(bd * (1.5 if bd >= 3 else 2.0), 3)))}", {"agent.behavior_distill_coef": round(bd * (1.5 if bd >= 3 else 2.0), 3)}))
    variants.append(make_variant(f"d{sanitize_token(str(round(drift * 1.5, 4)))}", {"agent.drift_coef": round(drift * 1.5, 4)}))
    variants.append(make_variant(f"bdr{sanitize_token(str(round(bdrift * (2.0 if bdrift < 0.2 else 1.5), 3)))}", {"agent.behavior_drift_coef": round(bdrift * (2.0 if bdrift < 0.2 else 1.5), 3)}))
    variants.append(make_variant(f"opd{sanitize_token(str(round(opd * 2.0 if opd > 0 else 0.006, 3)))}", {"agent.opd_neg_weight": round(opd * 2.0 if opd > 0 else 0.006, 3)}))
    return variants


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--offline-steps", type=int, default=1_000_000)
    parser.add_argument("--gpus", default="0,1,2,3,5,7,8,9")
    parser.add_argument("--queue-prefix", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source_cfg = load_simple_yaml(args.source_config)
    source_tag = args.source_config.stem
    variants = variant_cfgs(source_cfg, args.task, source_tag, args.offline_steps)
    gpus = parse_gpus(args.gpus)
    assignments: dict[int, list[tuple[str, str]]] = {gpu: [] for gpu in gpus}
    queue_prefix = args.queue_prefix or f"queue_task{args.task}_seed0_follow"

    args.config_dir.mkdir(parents=True, exist_ok=True)
    stale_queue_paths = sorted(args.config_dir.glob(f"{queue_prefix}_gpu*.yaml"))
    if stale_queue_paths and not args.dry_run:
        for stale_path in stale_queue_paths:
            stale_path.unlink()
            print(f"removed_stale_queue={stale_path}")
    for idx, (tag, cfg) in enumerate(variants):
        config_name = f"task{args.task}_follow_{tag}_{'1p5m' if int(cfg.get('offline_steps', 1_000_000)) >= 1_500_000 else '1m'}.yaml"
        config_path = args.config_dir / config_name
        gpu = gpus[idx % len(gpus)]
        label = f"t{args.task}_{tag}"
        assignments[gpu].append((label, config_name))
        print(f"variant={tag} config={config_path} run_group={cfg['run_group']}")
        if not args.dry_run:
            write_config(config_path, cfg)

    for gpu in gpus:
        queue_path = args.config_dir / f"{queue_prefix}_gpu{gpu}.yaml"
        text = queue_text(args.task, gpu, assignments[gpu])
        if args.dry_run:
            print(f"--- {queue_path}")
            print(text, end="")
        else:
            queue_path.write_text(text)
            print(queue_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
