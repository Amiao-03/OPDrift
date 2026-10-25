#!/usr/bin/env python3
"""Add a GPU-3-only moderate-OPD seed-zero candidate for remaining Adroit tasks."""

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


def config_text(task: str, environment: str, alpha: float) -> str:
    return "\n".join((
        f"name: d4rl_adroit_{task}_moderate_opd_seed0_500k",
        f"mode: {MODE}",
        f"offline_task: d4rl-{environment}",
        "default_seed: 0",
        f"run_group: D4RL_ADROIT_{task.upper()}_MODERATE_OPD_S0_500K",
        "offline_steps: 500000",
        "eval_interval: 100000",
        "eval_episodes: 50",
        "log_interval: 5000",
        "save_interval: 100000",
        "selection_metric: evaluation/episode.normalized_return",
        "selection_epoch: 500000",
        "selection_policy: fixed_opdrift_dbp_gpu3_targeted_seed0_tuning",
        "agent_overrides:",
        "  agent.q_agg: min",
        "  agent.actor_q_agg: min",
        "  agent.selection_q_agg: min",
        "  agent.target_action_source: actor",
        "  agent.eval_action_source: actor",
        "  agent.eval_num_samples: 1",
        "  agent.normalize_q_loss: false",
        f"  agent.behavior_distill_coef: {alpha}",
        "  agent.behavior_drift_coef: 0.12",
        "  agent.drift_coef: 0.075",
        "  agent.opd_neg_weight: 0.02",
        "  agent.q_coef: 0.75",
        "  agent.q_start_steps: 50000",
        "  agent.refine_start_steps: 50000",
        "",
    ))


def main() -> None:
    manifest_path = CONFIG_DIR / "seed0_tuning_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    known_groups = {row["run_group"] for row in manifest}
    queue = ["name: d4rl_adroit_remaining_seed0_gpu3", "runs:"]
    added = []
    for task, environment, alpha in TASKS:
        variant = "moderate_opd"
        config = f"{task}_{variant}_seed0_500k.yaml"
        group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_S0_500K"
        (CONFIG_DIR / config).write_text(config_text(task, environment, alpha))
        queue.extend((f"  - label: {task}_{variant}_s0", f"    config: {config}", "    seed: 0"))
        if group not in known_groups:
            added.append({
                "task": task, "env_name": environment, "fql_reference_alpha": alpha,
                "variant": variant, "mode": MODE, "config": config, "run_group": group,
            })
    (CONFIG_DIR / "queue_seed0_gpu3.yaml").write_text("\n".join(queue) + "\n")
    manifest_path.write_text(json.dumps(manifest + added, indent=2) + "\n")
    print(f"added={len(added)} total={len(manifest) + len(added)}")


if __name__ == "__main__":
    main()
