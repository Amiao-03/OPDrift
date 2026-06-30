#!/usr/bin/env python3
"""Generate the first HumanoidMaze-medium task1 tuning sweep."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_giant_extension_queues import write_config


CANDIDATES: list[dict] = [
    {
        "tag": "bd10_n009_d05_q1_delay100",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.009,
            "agent.behavior_distill_coef": 10.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "bd20_n009_d05_q1_delay100",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.009,
            "agent.behavior_distill_coef": 20.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "bd30_n009_d05_q1_delay100",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.009,
            "agent.behavior_distill_coef": 30.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "bd20_n006_d04_q1_delay100",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.006,
            "agent.behavior_distill_coef": 20.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.04,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "bd20_n012_d06_q1_delay100",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.012,
            "agent.behavior_distill_coef": 20.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.06,
            "agent.q_coef": 1.0,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "bd20_n009_d05_q05_delay150",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.009,
            "agent.behavior_distill_coef": 20.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 0.5,
            "agent.q_start_steps": 150000,
            "agent.refine_start_steps": 150000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "bd30_n009_d05_q05_delay150",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.009,
            "agent.behavior_distill_coef": 30.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 0.5,
            "agent.q_start_steps": 150000,
            "agent.refine_start_steps": 150000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "behselect_bd20_q01_delay150",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "behavior",
            "agent.target_num_samples": 8,
            "agent.eval_action_source": "behavior",
            "agent.eval_num_samples": 32,
            "agent.opd_neg_weight": 0.009,
            "agent.behavior_distill_coef": 20.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 0.1,
            "agent.q_start_steps": 150000,
            "agent.refine_start_steps": 150000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
]


def queue_text(gpu: int, tag: str, config_name: str, seeds: list[int]) -> str:
    lines = [f"name: humanoidmaze_medium_task1_sweep1_{tag}_gpu{gpu}", "runs:"]
    for seed in seeds:
        lines.extend(
            [
                f"  - label: hmt1_sweep1_{tag}_seed{seed:02d}",
                f"    config: {config_name}",
                f"    seed: {seed}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=Path("configs/humanoidmaze_medium_singletask"))
    parser.add_argument("--queue-prefix", default="queue_task1_sweep1_seed0_1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [0, 1]
    args.config_dir.mkdir(parents=True, exist_ok=True)
    for gpu, candidate in enumerate(CANDIDATES):
        tag = candidate["tag"]
        config_name = f"task1_sweep1_{tag}_1m.yaml"
        cfg = {
            "name": f"humanoidmaze_medium_task1_sweep1_{tag}_1m",
            "mode": "opdrift-hybrid-driftbc-n01-d10",
            "offline_task": "ogbench-humanoidmaze-medium-navigate-task1",
            "default_seed": 0,
            "run_group": f"HMM_T1_SWEEP1_{tag.upper()}_1M",
            "offline_steps": 1_000_000,
            "eval_interval": 100_000,
            "eval_episodes": 50,
            "log_interval": 5000,
            "save_interval": 100_000,
            "selection_metric": "evaluation/success",
            "selection_policy": "best_peak_checkpoint_two_seed_tuning",
            "notes": "HumanoidMaze-medium task1 initial two-seed sweep; behavior_distill centered around FQL alpha=30.",
            "agent_overrides": candidate["overrides"],
        }
        config_path = args.config_dir / config_name
        queue_path = args.config_dir / f"{args.queue_prefix}_gpu{gpu}.yaml"
        print(f"candidate={tag} config={config_path} queue={queue_path}")
        if not args.dry_run:
            write_config(config_path, cfg)
            queue_path.write_text(queue_text(gpu, tag, config_name, seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
