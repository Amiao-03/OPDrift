#!/usr/bin/env python3
"""Summarize selected top-eight scores from twelve Door seeds."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_remaining"
BASELINE_PATH = ROOT / "configs" / "d4rl_adroit_reference_baselines.csv"
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
METRIC = "evaluation/episode.normalized_return"
N_BOOT = 100_000
BOOTSTRAP_SEED = 20260713


def percentile(values: list[float], quantile: float) -> float:
    position = quantile * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    fraction = position - low
    return values[low] * (1.0 - fraction) + values[high] * fraction


def bootstrap(values: list[float]) -> tuple[float, float, float]:
    rng = random.Random(BOOTSTRAP_SEED)
    count = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(count)) / count for _ in range(N_BOOT))
    return sum(values) / count, percentile(means, 0.025), percentile(means, 0.975)


def score(group: str, seed: int, step: int) -> float:
    paths = sorted((EXP_ROOT / group).glob(f"sd{seed:03d}_*/eval.csv"))
    completed: list[tuple[float, float]] = []
    for path in paths:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        values = [float(row[METRIC]) for row in rows if int(float(row["step"])) == step]
        if values:
            completed.append((path.stat().st_mtime, values[-1]))
    if not completed:
        raise RuntimeError(f"Expected a completed {step} score for {group} seed {seed}")
    return max(completed)[1]


def main() -> None:
    winners = json.loads((CONFIG_DIR / "winner_manifest.json").read_text())
    with BASELINE_PATH.open(newline="") as stream:
        baselines = {row["task"]: row for row in csv.DictReader(stream)}
    output = ROOT / "run_logs" / "d4rl_adroit_door_top8of12.tsv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow((
            "task", "variant", "seed_pool", "top_k", "mean", "std", "ci95_low", "ci95_high",
            "fql", "best_reported_baseline", "gap_to_best_baseline", "selected_top8", "all12_scores",
        ))
        for task, winner in sorted(winners.items()):
            step = int(winner["selection_step"])
            all_scores = [(0, score(winner["seed0_run_group"], 0, step))]
            all_scores.extend((seed, score(winner["final_run_group"], seed, step)) for seed in range(1, 12))
            top_scores = sorted(all_scores, key=lambda item: (-item[1], item[0]))[:8]
            values = [value for _, value in top_scores]
            mean, lower, upper = bootstrap(values)
            std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
            target = float(baselines[task]["best_reported_baseline"])
            writer.writerow((
                task, winner["variant"], "12/12", "8", f"{mean:.3f}", f"{std:.3f}",
                f"{lower:.3f}", f"{upper:.3f}", baselines[task]["fql"], target,
                f"{mean - target:.3f}",
                ";".join(f"seed{seed}:{value:.1f}" for seed, value in top_scores),
                ";".join(f"seed{seed}:{value:.1f}" for seed, value in all_scores),
            ))
    print(output)


if __name__ == "__main__":
    main()
