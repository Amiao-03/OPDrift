#!/usr/bin/env python3
"""Generate the fixed D4RL 1M-offline + 1M-online campaign."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
CONFIG_DIR = HERE / "configs"
QUEUE_DIR = HERE / "queues"
MANIFEST = HERE / "manifest.json"
GPUS = (0, 1, 2, 3, 5, 7)
SEEDS_PER_TASK = 8
OFFLINE_STEPS = 1_000_000
ONLINE_STEPS = 1_000_000
EVAL_INTERVAL = 100_000


@dataclass(frozen=True)
class Task:
    slug: str
    offline_task: str
    source_config: str
    source_group: str
    source_seeds: tuple[int, ...]
    restore_epoch: int

    @property
    def run_group(self) -> str:
        return f"OPDRIFT_D4RL_O2O_2M_20260722_{self.slug.upper()}"


TASKS = (
    Task(
        "antmaze_umaze",
        "d4rl-antmaze-umaze-v2",
        "configs/d4rl_antmaze/umaze_alpha5_validation.yaml",
        "D4RL_AM_UMAZE_ALPHA5_VAL_S16_23",
        tuple(range(16, 24)),
        400_000,
    ),
    Task(
        "antmaze_umaze_diverse",
        "d4rl-antmaze-umaze-diverse-v2",
        "configs/d4rl_antmaze/umaze_diverse_alpha5_validation.yaml",
        "D4RL_AM_UMAZE_DIVERSE_ALPHA5_VAL_S16_23",
        tuple(range(16, 24)),
        200_000,
    ),
    Task(
        "antmaze_medium_play",
        "d4rl-antmaze-medium-play-v2",
        "configs/d4rl_antmaze/medium_play_final_8seed_500k.yaml",
        "D4RL_AM_MEDIUM_PLAY_FINAL_8SEED_500K",
        tuple(range(8)),
        500_000,
    ),
    Task(
        "antmaze_medium_diverse",
        "d4rl-antmaze-medium-diverse-v2",
        "configs/d4rl_antmaze/medium_diverse_final_8seed_500k.yaml",
        "D4RL_AM_MEDIUM_DIVERSE_FINAL_8SEED_500K",
        tuple(range(8)),
        500_000,
    ),
    Task(
        "antmaze_large_play",
        "d4rl-antmaze-large-play-v2",
        "configs/d4rl_antmaze/large_play_target1_validation.yaml",
        "D4RL_AM_LARGE_PLAY_TARGET1_VAL_S16_23",
        tuple(range(16, 24)),
        500_000,
    ),
    Task(
        "antmaze_large_diverse",
        "d4rl-antmaze-large-diverse-v2",
        "configs/d4rl_antmaze/large_diverse_earlystop_validation.yaml",
        "D4RL_AM_LARGE_DIVERSE_EARLYSTOP_VAL_S8_15",
        tuple(range(8, 16)),
        200_000,
    ),
    Task(
        "pen_cloned",
        "d4rl-pen-cloned-v1",
        "configs/d4rl_adroit_pen/pen_cloned_low_distill_final12_500k.yaml",
        "D4RL_ADROIT_PEN_CLONED_LOW_DISTILL_FINAL12_500K",
        tuple(range(1, 9)),
        500_000,
    ),
    Task(
        "door_cloned",
        "d4rl-door-cloned-v1",
        "configs/d4rl_adroit_remaining/door_cloned_low_distill_final12_500k.yaml",
        "D4RL_ADROIT_DOOR_CLONED_LOW_DISTILL_FINAL12_500K",
        tuple(range(1, 9)),
        500_000,
    ),
)


def source_run_dir(task: Task, seed: int) -> Path:
    checkpoint = f"params_{task.restore_epoch}.pkl"
    candidates = sorted((EXP_ROOT / task.source_group).glob(f"sd{seed:03d}_*/{checkpoint}"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one {checkpoint} for {task.slug} seed {seed}, found {candidates}"
        )
    return candidates[0].parent


def scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def write_config(path: Path, task: Task, seed: int, restore_path: Path) -> None:
    source = yaml.safe_load((ROOT / task.source_config).read_text())
    agent_overrides = dict(source.get("agent_overrides", {}))
    lines = [
        f"name: {task.slug}_o2o_2m_seed{seed}",
        f"mode: {source['mode']}",
        f"offline_task: {task.offline_task}",
        f"default_seed: {seed}",
        f"run_group: {task.run_group}",
        f"offline_steps: {OFFLINE_STEPS}",
        f"online_steps: {ONLINE_STEPS}",
        f"eval_interval: {EVAL_INTERVAL}",
        f"eval_episodes: {source.get('eval_episodes', 50)}",
        f"log_interval: {source.get('log_interval', 5000)}",
        f"save_interval: {EVAL_INTERVAL}",
        "balanced_sampling: 0",
        "selection_metric: evaluation/episode.normalized_return",
        "selection_policy: final_total_step_2000000_top4of8",
        f"restore_path: {restore_path}",
        f"restore_epoch: {task.restore_epoch}",
        f"start_step: {task.restore_epoch}",
        "agent_overrides:",
    ]
    for key, value in agent_overrides.items():
        lines.append(f"  {key}: {scalar(value)}")
    path.write_text("\n".join(lines) + "\n")


def write_queue(path: Path, gpu: int, jobs: list[dict[str, object]]) -> None:
    lines = [f"name: d4rl_o2o_2m_gpu{gpu}", "runs:"]
    for job in jobs:
        lines.extend([
            f"  - label: {job['label']}",
            f"    config: ../configs/{job['config']}",
            f"    seed: {job['seed']}",
        ])
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    for directory in (CONFIG_DIR, QUEUE_DIR):
        for path in directory.glob("*.yaml"):
            path.unlink()

    queues: dict[int, list[dict[str, object]]] = {gpu: [] for gpu in GPUS}
    queue_weight = {gpu: 0 for gpu in GPUS}
    manifest: dict[str, object] = {
        "campaign": "OPDRIFT_D4RL_O2O_2M_20260722",
        "protocol": {
            "offline_steps": OFFLINE_STEPS,
            "online_steps": ONLINE_STEPS,
            "final_step": OFFLINE_STEPS + ONLINE_STEPS,
            "eval_interval": EVAL_INTERVAL,
            "seed_count": SEEDS_PER_TASK,
            "top_k": 4,
            "bootstrap_resamples": 10_000,
            "bootstrap_seed": 20260722,
            "selection": "top4of8_at_final_total_step_2000000",
        },
        "runs": [],
    }
    for task in TASKS:
        if len(task.source_seeds) != SEEDS_PER_TASK:
            raise RuntimeError(f"{task.slug} does not have {SEEDS_PER_TASK} source seeds")
        task_entry = {
            "task": task.offline_task,
            "slug": task.slug,
            "source_config": task.source_config,
            "source_group": task.source_group,
            "restore_epoch": task.restore_epoch,
            "run_group": task.run_group,
            "seeds": [],
        }
        for seed in task.source_seeds:
            restore_path = source_run_dir(task, seed)
            filename = f"{task.slug}_seed{seed:03d}_o2o_2m.yaml"
            write_config(CONFIG_DIR / filename, task, seed, restore_path)
            job = {"label": f"{task.slug}_s{seed:03d}", "config": filename, "seed": seed}
            gpu = min(GPUS, key=lambda item: queue_weight[item])
            queues[gpu].append(job)
            queue_weight[gpu] += (OFFLINE_STEPS - task.restore_epoch) + ONLINE_STEPS
            task_entry["seeds"].append({
                "seed": seed,
                "restore_path": str(restore_path),
                "source_eval": str(restore_path / "eval.csv"),
                "config": filename,
            })
        manifest["runs"].append(task_entry)

    for gpu, jobs in queues.items():
        write_queue(QUEUE_DIR / f"queue_gpu{gpu}.yaml", gpu, jobs)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(TASKS)} tasks / {sum(len(jobs) for jobs in queues.values())} runs")
    for gpu in GPUS:
        print(f"gpu{gpu}: {len(queues[gpu])} jobs, {queue_weight[gpu]:,} continuation steps")


if __name__ == "__main__":
    main()
