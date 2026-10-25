#!/usr/bin/env python3
"""Generate seed-zero OPDrift tuning queues for Door, Hammer, and Relocate."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_remaining"
MODE = "opdrift-hybrid-driftbc-n01-d10"
TASKS = (
    ("door_human", "door-human-v1", 30_000.0),
    ("door_cloned", "door-cloned-v1", 30_000.0),
    ("door_expert", "door-expert-v1", 30_000.0),
    ("hammer_human", "hammer-human-v1", 30_000.0),
    ("hammer_cloned", "hammer-cloned-v1", 10_000.0),
    ("hammer_expert", "hammer-expert-v1", 30_000.0),
    ("relocate_human", "relocate-human-v1", 10_000.0),
    ("relocate_cloned", "relocate-cloned-v1", 30_000.0),
    ("relocate_expert", "relocate-expert-v1", 30_000.0),
)

# Each entry only changes exposed OPDrift coefficients and schedules.
VARIANTS = (
    ("base", "5", "alpha", 0.15, 0.05, 0.01, 1.0, 0),
    ("low_distill", "7", "alpha_div3", 0.15, 0.05, 0.01, 1.0, 0),
    ("high_distill_lateq", "8", "alpha_x3", 0.15, 0.05, 0.01, 0.5, 100_000),
    ("strong_opd", "9", "alpha", 0.10, 0.10, 0.03, 1.0, 100_000),
)


def coefficient(alpha: float, form: str) -> float:
    return {"alpha": alpha, "alpha_div3": alpha / 3.0, "alpha_x3": alpha * 3.0}[form]


def config_text(
    task: str,
    environment: str,
    variant: str,
    distill: float,
    behavior_drift: float,
    drift: float,
    neg_weight: float,
    q_coef: float,
    delayed_steps: int,
) -> str:
    return "\n".join((
        f"name: d4rl_adroit_{task}_{variant}_seed0_500k",
        f"mode: {MODE}",
        f"offline_task: d4rl-{environment}",
        "default_seed: 0",
        f"run_group: D4RL_ADROIT_{task.upper()}_{variant.upper()}_S0_500K",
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
        f"  agent.behavior_distill_coef: {distill}",
        f"  agent.behavior_drift_coef: {behavior_drift}",
        f"  agent.drift_coef: {drift}",
        f"  agent.opd_neg_weight: {neg_weight}",
        f"  agent.q_coef: {q_coef}",
        f"  agent.q_start_steps: {delayed_steps}",
        f"  agent.refine_start_steps: {delayed_steps}",
        "",
    ))


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in CONFIG_DIR.glob("*_seed0_500k.yaml"):
        path.unlink()
    for path in CONFIG_DIR.glob("queue_seed0_gpu*.yaml"):
        path.unlink()

    queues = {gpu: [] for _, gpu, *_ in VARIANTS}
    manifest = []
    for task, environment, alpha in TASKS:
        for variant, gpu, form, behavior_drift, drift, neg_weight, q_coef, delayed_steps in VARIANTS:
            config = f"{task}_{variant}_seed0_500k.yaml"
            group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_S0_500K"
            (CONFIG_DIR / config).write_text(config_text(
                task, environment, variant, coefficient(alpha, form), behavior_drift,
                drift, neg_weight, q_coef, delayed_steps,
            ))
            queues[gpu].append((f"{task}_{variant}_s0", config))
            manifest.append({
                "task": task,
                "env_name": environment,
                "fql_reference_alpha": alpha,
                "variant": variant,
                "mode": MODE,
                "config": config,
                "run_group": group,
            })

    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_remaining_seed0_gpu{gpu}", "runs:"]
        for label, config in runs:
            lines.extend((f"  - label: {label}", f"    config: {config}", "    seed: 0"))
        (CONFIG_DIR / f"queue_seed0_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    (CONFIG_DIR / "seed0_tuning_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"generated_configs={len(manifest)} queues={len(queues)} mode={MODE}")


if __name__ == "__main__":
    main()
