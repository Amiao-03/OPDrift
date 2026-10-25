#!/usr/bin/env python3
"""Prepare final Door 12-seed queues without extending plateaus."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_remaining"
RUN_LOGS = ROOT / "run_logs"
GPUS = ("3", "5", "7", "8", "9")


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def final_config(task: str, candidate: dict[str, str], refined: bool) -> tuple[str, str, int]:
    source_config = CONFIG_DIR / candidate["config"]
    horizon = 1_000_000 if refined else 500_000
    suffix = "1m" if refined else "500k"
    group = f"D4RL_ADROIT_{task.upper()}_{candidate['variant'].upper()}_FINAL12_{suffix.upper()}"
    config_name = f"{task}_{candidate['variant']}_final12_{suffix}.yaml"
    retained = []
    for line in source_config.read_text().splitlines():
        key = line.split(":", 1)[0].strip()
        if key in {"restore_path", "restore_epoch", "start_step"}:
            continue
        if key == "name":
            retained.append(f"name: d4rl_adroit_{task}_{candidate['variant']}_final12_{suffix}")
        elif key == "run_group":
            retained.append(f"run_group: {group}")
        elif key == "selection_policy":
            policy = "refined_1m_winner" if refined else "fixed_500k_winner_no_late_gain"
            retained.append(f"selection_policy: fixed_opdrift_dbp_seed0_{policy}_final12")
        else:
            retained.append(line)
    (CONFIG_DIR / config_name).write_text("\n".join(retained) + "\n")
    return config_name, group, horizon


def main() -> None:
    seed0 = read_tsv(RUN_LOGS / "d4rl_adroit_door_seed0_tuning.tsv")
    if not seed0:
        raise RuntimeError("Missing seed-zero tuning summary")
    seed0_by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in seed0:
        if row["score_500k"]:
            seed0_by_task[row["task"]].append(row)

    refined_by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_tsv(RUN_LOGS / "d4rl_adroit_door_refine1m.tsv"):
        if row["score_1m"]:
            refined_by_task[row["task"]].append(row)

    winners = {}
    for task, candidates in sorted(seed0_by_task.items()):
        seed0_winner = max(candidates, key=lambda row: float(row["score_500k"]))
        refined = refined_by_task.get(task, [])
        refined_winner = max(refined, key=lambda row: float(row["score_1m"])) if refined else None
        if refined_winner and float(refined_winner["score_1m"]) > float(seed0_winner["score_500k"]):
            winner = refined_winner
            source_group = winner["run_group"]
            source_score = winner["score_1m"]
            is_refined = True
            selection = "1M refined winner exceeds the best fixed-500K candidate"
        else:
            winner = seed0_winner
            source_group = winner["run_group"]
            source_score = winner["score_500k"]
            is_refined = False
            selection = "best fixed-500K candidate retained because refinement did not improve it"
        config_name, final_group, selection_step = final_config(task, winner, is_refined)
        winners[task] = {
            **winner,
            "seed0_run_group": source_group,
            "seed0_selection_score": source_score,
            "final_run_group": final_group,
            "final_config": config_name,
            "selection_step": selection_step,
            "seed_pool": "0-11",
            "selection": selection,
        }
    if len(winners) != 3:
        raise RuntimeError(f"Expected three Door winners, got {sorted(winners)}")

    for path in CONFIG_DIR.glob("queue_final12_gpu*.yaml"):
        path.unlink()
    queues = {gpu: [] for gpu in GPUS}
    index = 0
    for task in sorted(winners):
        config = winners[task]["final_config"]
        for seed in range(1, 12):
            gpu = GPUS[index % len(GPUS)]
            queues[gpu].append((f"{task}_s{seed:02d}", config, seed))
            index += 1
    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_door_final12_gpu{gpu}", "runs:"]
        for label, config, seed in runs:
            lines.extend((f"  - label: {label}", f"    config: {config}", f"    seed: {seed}"))
        (CONFIG_DIR / f"queue_final12_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    (CONFIG_DIR / "winner_manifest.json").write_text(json.dumps(winners, indent=2) + "\n")
    print(CONFIG_DIR / "winner_manifest.json")


if __name__ == "__main__":
    main()
