#!/usr/bin/env python3
"""Generate broad two-seed fallback queues for giant task1."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_giant_extension_queues import write_config


CANDIDATES: list[dict] = [
    {
        "tag": "behselect_q010_delay150",
        "mode": "opdrift-hybrid-driftbc-n01-d10",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "behavior",
            "agent.target_num_samples": 8,
            "agent.eval_action_source": "behavior",
            "agent.eval_num_samples": 32,
            "agent.opd_neg_weight": 0.01,
            "agent.behavior_distill_coef": 10.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 0.1,
            "agent.q_start_steps": 150000,
            "agent.refine_start_steps": 150000,
            "agent.enable_guidance": False,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "guide_q050_delay200",
        "mode": "opdrift-hybrid-driftbc-n01-d10",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.01,
            "agent.behavior_distill_coef": 10.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 0.5,
            "agent.q_start_steps": 200000,
            "agent.refine_start_steps": 200000,
            "agent.guidance_start_steps": 200000,
            "agent.enable_guidance": True,
            "agent.enable_refine": True,
        },
    },
    {
        "tag": "noref_q050_delay200",
        "mode": "opdrift-hybrid-driftbc-n01-d10",
        "overrides": {
            "agent.normalize_q_loss": False,
            "agent.actor_q_agg": "mean",
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
            "agent.opd_neg_weight": 0.01,
            "agent.behavior_distill_coef": 10.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.05,
            "agent.q_coef": 0.5,
            "agent.q_start_steps": 200000,
            "agent.refine_start_steps": 200000,
            "agent.enable_guidance": False,
            "agent.enable_refine": False,
        },
    },
    {"tag": "flowbc_wide", "mode": "opdrift-flowbc-wide", "overrides": {}},
    {"tag": "flowbc_mean", "mode": "opdrift-flowbc-mean", "overrides": {}},
    {"tag": "flowbc_strong", "mode": "opdrift-flowbc-strong", "overrides": {}},
    {"tag": "warmbc", "mode": "opdrift-warmbc", "overrides": {}},
    {"tag": "hybrid_dfpbc", "mode": "opdrift-hybrid-dfpbc", "overrides": {}},
]


def queue_text(gpu: int, tag: str, config_name: str, seeds: list[int]) -> str:
    lines = [f"name: antmaze_giant_task1_broad2_{tag}_gpu{gpu}", "runs:"]
    for seed in seeds:
        lines.extend(
            [
                f"  - label: gt1_broad2_{tag}_seed{seed:02d}",
                f"    config: {config_name}",
                f"    seed: {seed}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--queue-prefix", default="queue_task1_broad2_seed0_1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [0, 1]
    args.config_dir.mkdir(parents=True, exist_ok=True)
    for gpu, candidate in enumerate(CANDIDATES):
        tag = candidate["tag"]
        config_name = f"task1_broad2_{tag}_1m.yaml"
        cfg = {
            "name": f"giant_task1_broad2_{tag}_1m",
            "mode": candidate["mode"],
            "offline_task": "ogbench-antmaze-giant-navigate-task1",
            "default_seed": 0,
            "run_group": f"ANTG_T1_BROAD2_{tag.upper()}_1M",
            "offline_steps": 1_000_000,
            "eval_interval": 100_000,
            "eval_episodes": 50,
            "log_interval": 5000,
            "save_interval": 100_000,
            "selection_metric": "evaluation/success",
            "selection_policy": "broad_robust_seed0_1_best_contiguous_window3",
            "notes": f"Broad two-seed fallback for giant task1; mechanism={tag}.",
            "agent_overrides": candidate["overrides"],
        }
        config_path = args.config_dir / config_name
        queue_path = args.config_dir / f"{args.queue_prefix}_gpu{gpu}.yaml"
        print(f"candidate={tag} mode={candidate['mode']} config={config_path} queue={queue_path}")
        if not args.dry_run:
            write_config(config_path, cfg)
            queue_path.write_text(queue_text(gpu, tag, config_name, seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
