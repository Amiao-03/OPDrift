#!/usr/bin/env python3
"""Generate fixed-algorithm OPDrift seed-zero tuning queues for D4RL Pen."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_pen"
MODE = "opdrift-hybrid-driftbc-n01-d10"
TASKS = (
    ("pen_human", "pen-human-v1", 10_000.0),
    ("pen_cloned", "pen-cloned-v1", 10_000.0),
    ("pen_expert", "pen-expert-v1", 3_000.0),
)

# These are all hyperparameter settings of the same OPDrift-DBP architecture
# and deployment policy.  No queue changes the selected agent or algorithm mode.
TUNING_VARIANTS = (
    (
        "base",
        "5",
        {
            "agent.behavior_distill_coef": "{alpha}",
            "agent.behavior_drift_coef": 0.15,
            "agent.drift_coef": 0.05,
            "agent.opd_neg_weight": 0.01,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 0,
            "agent.refine_start_steps": 0,
        },
    ),
    (
        "support",
        "7",
        {
            "agent.behavior_distill_coef": "{alpha_x3}",
            "agent.behavior_drift_coef": 0.15,
            "agent.drift_coef": 0.05,
            "agent.opd_neg_weight": 0.01,
            "agent.q_coef": 0.5,
            "agent.q_start_steps": 100_000,
            "agent.refine_start_steps": 100_000,
        },
    ),
    (
        "late_q",
        "8",
        {
            "agent.behavior_distill_coef": "{alpha}",
            "agent.behavior_drift_coef": 0.10,
            "agent.drift_coef": 0.05,
            "agent.opd_neg_weight": 0.01,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 150_000,
            "agent.refine_start_steps": 150_000,
        },
    ),
    (
        "strong_opd",
        "9",
        {
            "agent.behavior_distill_coef": "{alpha}",
            "agent.behavior_drift_coef": 0.10,
            "agent.drift_coef": 0.10,
            "agent.opd_neg_weight": 0.03,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 100_000,
            "agent.refine_start_steps": 100_000,
        },
    ),
)


def scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def resolved(value: object, alpha: float) -> object:
    if value == "{alpha}":
        return alpha
    if value == "{alpha_x3}":
        return alpha * 3.0
    return value


def config_text(task_slug: str, env_name: str, alpha: float, variant: str, overrides: dict[str, object]) -> str:
    lines = [
        f"name: d4rl_adroit_{task_slug}_{variant}_seed0_500k",
        f"mode: {MODE}",
        f"offline_task: d4rl-{env_name}",
        "default_seed: 0",
        f"run_group: D4RL_ADROIT_{task_slug.upper()}_{variant.upper()}_S0_500K",
        "offline_steps: 500000",
        "eval_interval: 100000",
        "eval_episodes: 50",
        "log_interval: 5000",
        "save_interval: 100000",
        "selection_metric: evaluation/episode.normalized_return",
        "selection_epoch: 500000",
        "selection_policy: fixed_opdrift_dbp_seed0_hyperparameter_tuning",
        "agent_overrides:",
        "  agent.q_agg: min",
        "  agent.actor_q_agg: min",
        "  agent.selection_q_agg: min",
        "  agent.target_action_source: actor",
        "  agent.eval_action_source: actor",
        "  agent.eval_num_samples: 1",
        "  agent.normalize_q_loss: false",
    ]
    for key, value in overrides.items():
        lines.append(f"  {key}: {scalar(resolved(value, alpha))}")
    return "\n".join(lines) + "\n"


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in CONFIG_DIR.glob("*_seed0_500k.yaml"):
        path.unlink()
    for path in CONFIG_DIR.glob("queue_seed0_gpu*.yaml"):
        path.unlink()

    manifest = []
    queues = {gpu: [] for _, gpu, _ in TUNING_VARIANTS}
    for task_slug, env_name, alpha in TASKS:
        for variant, gpu, overrides in TUNING_VARIANTS:
            config_name = f"{task_slug}_{variant}_seed0_500k.yaml"
            run_group = f"D4RL_ADROIT_{task_slug.upper()}_{variant.upper()}_S0_500K"
            (CONFIG_DIR / config_name).write_text(config_text(task_slug, env_name, alpha, variant, overrides))
            queues[gpu].append((f"{task_slug}_{variant}_s0", config_name))
            manifest.append({
                "task": task_slug,
                "env_name": env_name,
                "fql_reference_alpha": alpha,
                "variant": variant,
                "mode": MODE,
                "config": config_name,
                "run_group": run_group,
            })

    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_pen_seed0_gpu{gpu}", "runs:"]
        for label, config_name in runs:
            lines.extend((f"  - label: {label}", f"    config: {config_name}", "    seed: 0"))
        (CONFIG_DIR / f"queue_seed0_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")

    (CONFIG_DIR / "seed0_tuning_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"generated_configs={len(manifest)} queues={len(queues)} mode={MODE}")


if __name__ == "__main__":
    main()
