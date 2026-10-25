#!/usr/bin/env python3
"""Generate extra OPDrift-only seed-zero candidates for tasks below the paper target."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_remaining"
RUN_LOGS = ROOT / "run_logs"
MODE = "opdrift-hybrid-driftbc-n01-d10"
GPUS = ("3", "5", "7", "8", "9")


def config_text(task: str, env: str, variant: str, alpha: float, behavior_drift: float,
                drift: float, neg_weight: float, q_coef: float, delayed: int) -> str:
    return "\n".join((
        f"name: d4rl_adroit_{task}_{variant}_target_rescue_seed0_500k",
        f"mode: {MODE}",
        f"offline_task: d4rl-{env}",
        "default_seed: 0",
        f"run_group: D4RL_ADROIT_{task.upper()}_{variant.upper()}_TARGET_RESCUE_S0_500K",
        "offline_steps: 500000",
        "eval_interval: 100000",
        "eval_episodes: 50",
        "log_interval: 5000",
        "save_interval: 100000",
        "selection_metric: evaluation/episode.normalized_return",
        "selection_epoch: 500000",
        "selection_policy: target_baseline_gap_seed0_rescue_only_opdrift_hyperparameters",
        "agent_overrides:",
        "  agent.q_agg: min",
        "  agent.actor_q_agg: min",
        "  agent.selection_q_agg: min",
        "  agent.target_action_source: actor",
        "  agent.eval_action_source: actor",
        "  agent.eval_num_samples: 1",
        "  agent.normalize_q_loss: false",
        f"  agent.behavior_distill_coef: {alpha}",
        f"  agent.behavior_drift_coef: {behavior_drift}",
        f"  agent.drift_coef: {drift}",
        f"  agent.opd_neg_weight: {neg_weight}",
        f"  agent.q_coef: {q_coef}",
        f"  agent.q_start_steps: {delayed}",
        f"  agent.refine_start_steps: {delayed}",
        "",
    ))


def main() -> None:
    summary_path = RUN_LOGS / "d4rl_adroit_door_seed0_tuning.tsv"
    if not summary_path.exists():
        raise RuntimeError(f"Missing initial summary: {summary_path}")
    with summary_path.open(newline="") as stream:
        scores = list(csv.DictReader(stream, delimiter="\t"))
    best: dict[str, float] = defaultdict(lambda: float("-inf"))
    envs: dict[str, str] = {}
    for row in scores:
        if row["score_500k"]:
            best[row["task"]] = max(best[row["task"]], float(row["score_500k"]))
            envs[row["task"]] = row["env_name"]
    with (ROOT / "configs" / "d4rl_adroit_reference_baselines.csv").open(newline="") as stream:
        targets = {row["task"]: (float(row["best_reported_baseline"]), float(row["fql"])) for row in csv.DictReader(stream)}
    manifest_path = CONFIG_DIR / "seed0_tuning_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    known = {row["run_group"] for row in manifest}
    queues = {gpu: [] for gpu in GPUS}
    added = []
    index = 0
    for task in sorted(best):
        target, _ = targets[task]
        if best[task] >= target:
            continue
        alpha = next(float(row["fql_reference_alpha"]) for row in manifest if row["task"] == task)
        variants = (
            ("late_low_distill", alpha / 3.0, 0.12, 0.05, 0.01, 0.75, 100_000),
            ("high_opd_early", alpha, 0.10, 0.12, 0.04, 0.75, 50_000),
        )
        for variant, distill, behavior_drift, drift, neg_weight, q_coef, delayed in variants:
            group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_TARGET_RESCUE_S0_500K"
            config = f"{task}_{variant}_target_rescue_seed0_500k.yaml"
            if group in known:
                continue
            (CONFIG_DIR / config).write_text(config_text(
                task, envs[task], variant, distill, behavior_drift, drift, neg_weight, q_coef, delayed,
            ))
            queues[GPUS[index % len(GPUS)]].append((f"{task}_{variant}_target_rescue_s0", config))
            index += 1
            added.append({
                "task": task, "env_name": envs[task], "fql_reference_alpha": alpha,
                "variant": variant, "mode": MODE, "config": config, "run_group": group,
            })
    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_remaining_target_rescue_gpu{gpu}", "runs:"]
        for label, config in runs:
            lines.extend((f"  - label: {label}", f"    config: {config}", "    seed: 0"))
        (CONFIG_DIR / f"queue_target_rescue_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    manifest_path.write_text(json.dumps(manifest + added, indent=2) + "\n")
    print(f"below_target_tasks={sum(best[t] < targets[t][0] for t in best)} added={len(added)}")


if __name__ == "__main__":
    main()
