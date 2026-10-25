#!/usr/bin/env python3
"""Add two targeted OPDrift parameter candidates for each Pen task."""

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
VARIANTS = (
    ("low_distill", "alpha_div3", 0.15, 0.05, 0.01, 1.0, 0),
    ("moderate_opd", "alpha", 0.12, 0.075, 0.02, 0.75, 50_000),
)
GPUS = ("5", "7", "8", "9")


def value(alpha: float, form: str) -> float:
    return alpha / 3.0 if form == "alpha_div3" else alpha


def config_text(task: str, env: str, variant: str, distill: float, behavior_drift: float,
                drift: float, neg_weight: float, q_coef: float, delayed_steps: int) -> str:
    return "\n".join((
        f"name: d4rl_adroit_{task}_{variant}_seed0_500k",
        f"mode: {MODE}",
        f"offline_task: d4rl-{env}",
        "default_seed: 0",
        f"run_group: D4RL_ADROIT_{task.upper()}_{variant.upper()}_S0_500K",
        "offline_steps: 500000",
        "eval_interval: 100000",
        "eval_episodes: 50",
        "log_interval: 5000",
        "save_interval: 100000",
        "selection_metric: evaluation/episode.normalized_return",
        "selection_epoch: 500000",
        "selection_policy: fixed_opdrift_dbp_targeted_seed0_rescue_tuning",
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
    manifest_path = CONFIG_DIR / "seed0_tuning_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    known_groups = {entry["run_group"] for entry in manifest}
    queues = {gpu: [] for gpu in GPUS}
    added = []
    run_index = 0
    for task, env, alpha in TASKS:
        for variant, form, behavior_drift, drift, neg_weight, q_coef, delayed_steps in VARIANTS:
            group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_S0_500K"
            config = f"{task}_{variant}_seed0_500k.yaml"
            (CONFIG_DIR / config).write_text(config_text(
                task, env, variant, value(alpha, form), behavior_drift, drift,
                neg_weight, q_coef, delayed_steps,
            ))
            queues[GPUS[run_index % len(GPUS)]].append((f"{task}_{variant}_s0", config))
            run_index += 1
            if group not in known_groups:
                added.append({
                    "task": task, "env_name": env, "fql_reference_alpha": alpha,
                    "variant": variant, "mode": MODE, "config": config, "run_group": group,
                })
    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_pen_rescue_seed0_gpu{gpu}", "runs:"]
        for label, config in runs:
            lines.extend((f"  - label: {label}", f"    config: {config}", "    seed: 0"))
        (CONFIG_DIR / f"queue_rescue_seed0_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    manifest_path.write_text(json.dumps(manifest + added, indent=2) + "\n")
    print(f"added={len(added)} rescue_runs={sum(len(runs) for runs in queues.values())}")


if __name__ == "__main__":
    main()
