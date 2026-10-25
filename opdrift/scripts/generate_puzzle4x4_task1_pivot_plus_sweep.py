#!/usr/bin/env python3
"""Generate a second conservative seed0 pivot sweep for puzzle-4x4 task1.

This batch complements the first pivot sweep. The first batch keeps the raw
FQL-style / Hybrid defaults where the actor Q term dominates early. Here we
explicitly move toward stronger behavior regularization for the puzzle-4x4
QAM-aligned setting:

* normalize the actor Q loss,
* raise behavior-flow distillation strength,
* and, for hybrid runs, restore a light behavior-drift prior with delayed
  refine/Q start.

The files are intentionally emitted under the same P4S_T1_PIVOT_* namespace so
the existing watcher counts both batches together.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_final_16seed_queues import parse_gpus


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


def queue_text(gpu: int, suffix: str, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: puzzle4x4_task1_seed0_pivot_gpu{gpu}{suffix}", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def base_config(task: int, mode: str, tag: str, notes: str, offline_steps: int) -> dict:
    step_suffix = "1p5m" if offline_steps >= 1_500_000 else "1m"
    step_group = "1P5M" if offline_steps >= 1_500_000 else "1M"
    return {
        "name": f"task{task}_pivot_{tag}_{step_suffix}",
        "mode": mode,
        "offline_task": f"ogbench-puzzle-4x4-100m-sparse-play-task{task}",
        "default_seed": 0,
        "run_group": f"P4S_T{task}_PIVOT_{tag.upper()}_{step_group}",
        "offline_steps": offline_steps,
        "eval_interval": 100000,
        "eval_episodes": 50,
        "log_interval": 5000,
        "save_interval": 100000,
        "selection_metric": "evaluation/success",
        "selection_policy": "best_peak_checkpoint_seed0_pivot",
        "notes": notes,
        "flags": {
            "ogbench_dataset_dir": "~/.ogbench/data/puzzle-4x4-play-100m-v0",
            "dataset_replace_interval": 1000,
            "sparse": True,
        },
        "agent_overrides": {},
    }


def variants(offline_steps: int) -> list[tuple[str, dict]]:
    task = 1
    items: list[tuple[str, dict]] = []

    def add(tag: str, mode: str, notes: str, agent_overrides: dict) -> None:
        cfg = base_config(task, mode, tag, notes, offline_steps)
        cfg["agent_overrides"] = agent_overrides
        items.append((tag, cfg))

    add(
        "fqlstyle_nq_bd100_actor",
        "opdrift-fqlstyle",
        "Conservative FQL-style actor with normalized Q and moderately stronger BC-flow distillation.",
        {
            "agent.normalize_q_loss": True,
            "agent.behavior_distill_coef": 100.0,
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
        },
    )
    add(
        "fqlstyle_nq_bd300_actor",
        "opdrift-fqlstyle",
        "Increase behavior support to make BC-flow distillation comparable to the normalized actor Q term.",
        {
            "agent.normalize_q_loss": True,
            "agent.behavior_distill_coef": 300.0,
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
        },
    )
    add(
        "fqlstyle_nq_bd1000_actor",
        "opdrift-fqlstyle",
        "Stress-test a QAM-like strong-regularization regime on the one-step actor backbone.",
        {
            "agent.normalize_q_loss": True,
            "agent.behavior_distill_coef": 1000.0,
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
        },
    )
    add(
        "hybrid_nq_bd100_actor_bdr010_d010_delay100",
        "opdrift-hybrid",
        "Hybrid backbone with normalized Q, delayed refine/Q start, and a light behavior-drift prior.",
        {
            "agent.normalize_q_loss": True,
            "agent.behavior_distill_coef": 100.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.01,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
        },
    )
    add(
        "hybrid_nq_bd300_actor_bdr010_d010_delay100",
        "opdrift-hybrid",
        "Same conservative hybrid regime with stronger BC-flow distillation.",
        {
            "agent.normalize_q_loss": True,
            "agent.behavior_distill_coef": 300.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.01,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.target_action_source": "actor",
            "agent.eval_action_source": "actor",
            "agent.eval_num_samples": 1,
        },
    )
    add(
        "hybrid_nq_bd300_behsel8_bdr010_d010_delay100",
        "opdrift-hybrid",
        "Deploy from behavior support under the conservative hybrid regime instead of trusting a single actor action.",
        {
            "agent.normalize_q_loss": True,
            "agent.behavior_distill_coef": 300.0,
            "agent.behavior_drift_coef": 0.1,
            "agent.drift_coef": 0.01,
            "agent.q_start_steps": 100000,
            "agent.refine_start_steps": 100000,
            "agent.target_action_source": "behavior",
            "agent.target_num_samples": 8,
            "agent.eval_action_source": "behavior",
            "agent.eval_num_samples": 8,
        },
    )
    return items


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("configs/puzzle_4x4_100m_sparse_singletask"),
    )
    parser.add_argument("--gpus", default="0,1,2,3,5,7,8,9")
    parser.add_argument("--offline-steps", type=int, default=1_000_000)
    parser.add_argument("--queue-prefix", default="queue_task1_seed0_pivot")
    parser.add_argument("--queue-suffix", default="b")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg_dir = args.config_dir
    cfg_dir.mkdir(parents=True, exist_ok=True)
    gpus = parse_gpus(args.gpus)
    sweep = variants(args.offline_steps)
    if len(gpus) != len(sweep):
        raise ValueError(f"Expected exactly {len(sweep)} GPUs, got {len(gpus)}: {gpus}")

    assignments: dict[int, list[tuple[str, str]]] = {gpu: [] for gpu in gpus}
    for gpu, (tag, cfg) in zip(gpus, sweep):
        config_name = f"{cfg['name']}.yaml"
        config_path = cfg_dir / config_name
        assignments[gpu].append((tag, config_name))
        print(f"gpu={gpu} config={config_name} run_group={cfg['run_group']}")
        if not args.dry_run:
            write_config(config_path, cfg)

    for gpu in gpus:
        queue_path = cfg_dir / f"{args.queue_prefix}_gpu{gpu}{args.queue_suffix}.yaml"
        text = queue_text(gpu, args.queue_suffix, assignments[gpu])
        if args.dry_run:
            print(f"--- {queue_path}")
            print(text, end="")
        else:
            queue_path.write_text(text)
            print(queue_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
