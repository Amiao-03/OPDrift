#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
CONFIG_DIR = HERE / "configs"
QUEUE_DIR = HERE / "migration_gpu0_3"
TARGET_GPUS = (0, 1, 2, 3)
FINAL_STEP = 2_000_000
MOVED = (
    ("d4rl-antmaze-large-play-v2", 20, 0),
    ("d4rl-antmaze-large-play-v2", 21, 2),
    ("d4rl-antmaze-large-diverse-v2", 9, 1),
    ("d4rl-antmaze-large-diverse-v2", 10, 3),
)
RESUME_FROM_CAMPAIGN_CHECKPOINT = {
    ("d4rl-antmaze-large-play-v2", 20),
    ("d4rl-antmaze-large-play-v2", 21),
}


def has_final_eval(run_group: str, seed: int) -> bool:
    run_root = ROOT / "offline_o2o" / "exp" / "fql" / run_group
    for path in run_root.glob(f"sd{seed:03d}_*/eval.csv"):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if int(float(row["step"])) == FINAL_STEP:
                    return True
    return False


def latest_checkpoint(run_group: str, seed: int) -> tuple[Path, int]:
    run_root = ROOT / "offline_o2o" / "exp" / "fql" / run_group
    candidates: list[tuple[int, float, Path]] = []
    for run_dir in run_root.glob(f"sd{seed:03d}_*"):
        for checkpoint in run_dir.glob("params_*.pkl"):
            match = re.fullmatch(r"params_(\d+)\.pkl", checkpoint.name)
            if match:
                candidates.append((int(match.group(1)), checkpoint.stat().st_mtime, run_dir))
    if not candidates:
        raise RuntimeError(f"no campaign checkpoint for {run_group} seed {seed}")
    step, _, run_dir = max(candidates)
    return run_dir.resolve(), step


def update_resume_config(path: Path, run_dir: Path, step: int) -> None:
    replacements = {
        "restore_path": str(run_dir),
        "restore_epoch": str(step),
        "start_step": str(step),
    }
    seen: set[str] = set()
    lines = []
    for line in path.read_text().splitlines():
        key = line.split(":", 1)[0].strip()
        if key in replacements:
            lines.append(f"{key}: {replacements[key]}")
            seen.add(key)
        else:
            lines.append(line)
    if seen != set(replacements):
        raise RuntimeError(f"missing resume fields in {path}: {set(replacements) - seen}")
    path.write_text("\n".join(lines) + "\n")


def write_queue(path: Path, gpu: int, jobs: list[dict[str, object]]) -> None:
    lines = [f"name: d4rl_o2o_2m_migration_gpu{gpu}", "runs:"]
    for job in jobs:
        lines.extend(
            [
                f"  - label: migrate_{job['slug']}_s{int(job['seed']):03d}",
                f"    config: ../configs/{job['config']}",
                f"    seed: {job['seed']}",
            ]
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    entries = {str(entry["task"]): entry for entry in manifest["runs"]}
    moved_keys = {(task, seed) for task, seed, _ in MOVED}

    for task, seed, _ in MOVED:
        if (task, seed) not in RESUME_FROM_CAMPAIGN_CHECKPOINT:
            print(f"restart {task} seed{seed} from its original configured checkpoint")
            continue
        entry = entries[task]
        seed_entry = next(item for item in entry["seeds"] if int(item["seed"]) == seed)
        run_dir, step = latest_checkpoint(str(entry["run_group"]), seed)
        update_resume_config(CONFIG_DIR / str(seed_entry["config"]), run_dir, step)
        print(f"resume {task} seed{seed}: {run_dir} @ {step}")

    missing: list[dict[str, object]] = []
    for entry in manifest["runs"]:
        for seed_entry in entry["seeds"]:
            seed = int(seed_entry["seed"])
            if has_final_eval(str(entry["run_group"]), seed):
                continue
            missing.append(
                {
                    "task": str(entry["task"]),
                    "slug": str(entry["slug"]),
                    "config": str(seed_entry["config"]),
                    "seed": seed,
                }
            )

    queues: dict[int, list[dict[str, object]]] = {gpu: [] for gpu in TARGET_GPUS}
    by_key = {(str(job["task"]), int(job["seed"])): job for job in missing}
    for task, seed, gpu in MOVED:
        job = by_key.get((task, seed))
        if job is not None:
            queues[gpu].append(job)

    remaining = [job for job in missing if (str(job["task"]), int(job["seed"])) not in moved_keys]
    for job in remaining:
        gpu = min(TARGET_GPUS, key=lambda item: len(queues[item]))
        queues[gpu].append(job)

    QUEUE_DIR.mkdir(exist_ok=True)
    for path in QUEUE_DIR.glob("queue_gpu*.yaml"):
        path.unlink()
    for gpu in TARGET_GPUS:
        write_queue(QUEUE_DIR / f"queue_gpu{gpu}.yaml", gpu, queues[gpu])
        print(f"gpu{gpu}: {len(queues[gpu])} migration candidates")
    print(f"migration queues cover {len(missing)} currently missing retained runs")


if __name__ == "__main__":
    main()
