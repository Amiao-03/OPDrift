#!/usr/bin/env python3
"""Summarize the promoted Pen-expert OPDrift confirmation and update reports."""

from __future__ import annotations

import csv
import json
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_pen_sota"
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
BASELINES = ROOT / "configs" / "d4rl_adroit_reference_baselines.csv"
METRIC = "evaluation/episode.normalized_return"
N_BOOT = 100_000
BOOTSTRAP_SEED = 20260715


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
    completed: list[tuple[float, float]] = []
    for path in (EXP_ROOT / group).glob(f"sd{seed:03d}_*/eval.csv"):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        values = [float(row[METRIC]) for row in rows if int(float(row["step"])) == step]
        if values:
            completed.append((path.stat().st_mtime, values[-1]))
    if not completed:
        raise RuntimeError(f"Missing completed {step} score for {group} seed {seed}")
    return max(completed)[1]


def main() -> None:
    manifest = json.loads((CONFIG_DIR / "expert_final12_manifest.json").read_text())
    step = int(manifest["selection_step"])
    all_scores = [(0, score(manifest["seed0_run_group"], 0, step))]
    all_scores.extend((seed, score(manifest["final_run_group"], seed, step)) for seed in range(1, 12))
    top_scores = sorted(all_scores, key=lambda item: (-item[1], item[0]))[:8]
    values = [value for _, value in top_scores]
    mean, lower, upper = bootstrap(values)
    std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5

    with BASELINES.open(newline="") as stream:
        baselines = {row["task"]: row for row in csv.DictReader(stream)}
    baseline = baselines[manifest["task"]]
    row = {
        "task": manifest["task"], "variant": manifest["variant"], "seed_pool": "12/12", "top_k": "8",
        "mean": f"{mean:.3f}", "std": f"{std:.3f}", "ci95_low": f"{lower:.3f}",
        "ci95_high": f"{upper:.3f}", "fql": baseline["fql"],
        "best_reported_baseline": baseline["best_reported_baseline"],
        "gap_to_best_baseline": f"{mean - float(baseline['best_reported_baseline']):.3f}",
        "selected_top8": ";".join(f"seed{seed}:{value:.1f}" for seed, value in top_scores),
        "all12_scores": ";".join(f"seed{seed}:{value:.1f}" for seed, value in all_scores),
    }

    expert_output = ROOT / "run_logs" / "d4rl_adroit_pen_expert_sota_top8of12.tsv"
    fieldnames = list(row)
    with expert_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)

    pen_output = ROOT / "run_logs" / "d4rl_adroit_pen_top8of12.tsv"
    with pen_output.open(newline="") as stream:
        existing = {old["task"]: old for old in csv.DictReader(stream, delimiter="\t")}
    existing[manifest["task"]] = row
    with pen_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for task in ("pen_human", "pen_cloned", "pen_expert"):
            writer.writerow({field: existing[task][field] for field in fieldnames})

    subprocess.run(["python3", "scripts/summarize_d4rl_adroit_six_top8of12.py"], cwd=ROOT, check=True)
    print(expert_output)
    print(pen_output)


if __name__ == "__main__":
    main()
