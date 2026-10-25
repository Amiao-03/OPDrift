#!/usr/bin/env python3
"""Generate additional OPDrift-only Pen candidates after the Door campaign."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_pen_sota"
MODE = "opdrift-hybrid-driftbc-n01-d10"
TASKS = (
    ("pen_human", "pen-human-v1", 10_000.0),
    ("pen_cloned", "pen-cloned-v1", 10_000.0),
    ("pen_expert", "pen-expert-v1", 3_000.0),
)
VARIANTS = (
    ("very_low_distill", "alpha_div10", 0.15, 0.05, 0.01, 1.0, 0, "actor", 4, "min", "min"),
    ("conservative_drift", "alpha", 0.20, 0.025, 0.005, 0.50, 0, "actor", 4, "min", "min"),
    ("late_low_distill", "alpha_div3", 0.12, 0.075, 0.02, 0.75, 100_000, "actor", 4, "min", "min"),
    # The hybrid mode already trains the same OPDrift behavior flow.  These
    # variants only tune the source and candidate count used for TD targets.
    ("behavior_target8", "alpha_div3", 0.12, 0.075, 0.02, 0.75, 100_000, "behavior", 8, "min", "min"),
    ("mixed_target8", "alpha_div3", 0.12, 0.075, 0.02, 0.75, 100_000, "mixed", 8, "min", "min"),
    # Existing Adroit sweeps use conservative min aggregation throughout.
    # This is the single matched mean-aggregation check for the hybrid mode.
    ("mean_td_q", "alpha_div3", 0.12, 0.075, 0.02, 0.75, 100_000, "actor", 4, "mean", "mean"),
)
GPUS = ("3", "5", "7", "8", "9")


def resolve(alpha: float, form: str) -> float:
    return {"alpha": alpha, "alpha_div3": alpha / 3.0, "alpha_div10": alpha / 10.0}[form]


def text(task: str, env: str, variant: str, alpha: float, behavior: float, drift: float,
         neg_weight: float, q_coef: float, delayed: int, target_source: str,
         target_num_samples: int, q_agg: str, actor_q_agg: str) -> str:
    return "\n".join((
        f"name: d4rl_adroit_{task}_{variant}_sota_seed0_500k",
        f"mode: {MODE}", f"offline_task: d4rl-{env}", "default_seed: 0",
        f"run_group: D4RL_ADROIT_{task.upper()}_{variant.upper()}_SOTA_S0_500K",
        "offline_steps: 500000", "eval_interval: 100000", "eval_episodes: 50",
        "log_interval: 5000", "save_interval: 100000",
        "selection_metric: evaluation/episode.normalized_return", "selection_epoch: 500000",
        "selection_policy: pen_sota_targeted_opdrift_hyperparameter_tuning",
        "agent_overrides:", f"  agent.q_agg: {q_agg}", f"  agent.actor_q_agg: {actor_q_agg}",
        "  agent.selection_q_agg: min", f"  agent.target_action_source: {target_source}",
        f"  agent.target_num_samples: {target_num_samples}",
        "  agent.eval_action_source: actor", "  agent.eval_num_samples: 1",
        "  agent.normalize_q_loss: false", f"  agent.behavior_distill_coef: {alpha}",
        f"  agent.behavior_drift_coef: {behavior}", f"  agent.drift_coef: {drift}",
        f"  agent.opd_neg_weight: {neg_weight}", f"  agent.q_coef: {q_coef}",
        f"  agent.q_start_steps: {delayed}", f"  agent.refine_start_steps: {delayed}", "",
    ))


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in CONFIG_DIR.glob("*.yaml"):
        path.unlink()
    queues = {gpu: [] for gpu in GPUS}
    manifest = []
    index = 0
    for task, env, alpha in TASKS:
        for (variant, form, behavior, drift, neg_weight, q_coef, delayed, target_source,
             target_num_samples, q_agg, actor_q_agg) in VARIANTS:
            config = f"{task}_{variant}_sota_seed0_500k.yaml"
            group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_SOTA_S0_500K"
            (CONFIG_DIR / config).write_text(text(
                task, env, variant, resolve(alpha, form), behavior, drift,
                neg_weight, q_coef, delayed, target_source, target_num_samples,
                q_agg, actor_q_agg,
            ))
            gpu = GPUS[index % len(GPUS)]
            queues[gpu].append((f"{task}_{variant}_sota_s0", config))
            manifest.append({"task": task, "env_name": env, "variant": variant, "config": config, "run_group": group})
            index += 1
    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_pen_sota_seed0_gpu{gpu}", "runs:"]
        for label, config in runs:
            lines.extend((f"  - label: {label}", f"    config: {config}", "    seed: 0"))
        (CONFIG_DIR / f"queue_seed0_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    (CONFIG_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"candidates={len(manifest)}")


if __name__ == "__main__":
    main()
