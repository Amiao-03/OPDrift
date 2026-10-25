#!/usr/bin/env python3
"""Generate retry queues only for D4RL O2O seeds lacking the 2M evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
RETRY_DIR = HERE / "retry_queues"
FINAL_STEP = 2_000_000
GPUS = (0, 1, 2, 3, 5, 7)


def has_final_eval(run_group: str, seed: int) -> bool:
    for path in (ROOT / "offline_o2o" / "exp" / "fql" / run_group).glob(f"sd{seed:03d}_*/eval.csv"):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if int(float(row["step"])) == FINAL_STEP:
                    return True
    return False


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    missing = []
    for task in manifest["runs"]:
        for seed_entry in task["seeds"]:
            seed = int(seed_entry["seed"])
            if not has_final_eval(task["run_group"], seed):
                missing.append({
                    "label": f"retry_{task['slug']}_s{seed:03d}",
                    "config": f"../configs/{seed_entry['config']}",
                    "seed": seed,
                })
    RETRY_DIR.mkdir(exist_ok=True)
    for path in RETRY_DIR.glob("queue_gpu*.yaml"):
        path.unlink()
    queues = {gpu: [] for gpu in GPUS}
    for index, job in enumerate(missing):
        queues[GPUS[index % len(GPUS)]].append(job)
    for gpu, jobs in queues.items():
        lines = [f"name: d4rl_o2o_2m_retry_gpu{gpu}", "runs:"]
        for job in jobs:
            lines.extend((
                f"  - label: {job['label']}",
                f"    config: {job['config']}",
                f"    seed: {job['seed']}",
            ))
        (RETRY_DIR / f"queue_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    print(f"wrote retry queues for {len(missing)} missing final evaluations")


if __name__ == "__main__":
    main()
