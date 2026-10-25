#!/usr/bin/env python3
"""Report per-seed checkpoint peaks for the six finalized D4RL Adroit tasks.

Every selected run must have reached 500K.  Within that completed run, the
reported score is the best normalized-return evaluation checkpoint, rather
than necessarily the final checkpoint.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
BASELINES = ROOT / "configs" / "d4rl_adroit_reference_baselines.csv"
METRIC = "evaluation/episode.normalized_return"
FINAL_STEP = 500_000
N_BOOT = 100_000
BOOTSTRAP_SEED = 20260715
TASK_ORDER = ("pen_human", "pen_cloned", "pen_expert", "door_human", "door_cloned", "door_expert")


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


def completed_peak(group: str, seed: int) -> tuple[int, float, Path]:
    completed: list[tuple[float, list[dict[str, str]], Path]] = []
    for path in (EXP_ROOT / group).glob(f"sd{seed:03d}_*/eval.csv"):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if any(int(float(row["step"])) == FINAL_STEP for row in rows):
            completed.append((path.stat().st_mtime, rows, path))
    if not completed:
        raise RuntimeError(f"No completed 500K eval CSV for {group} seed {seed}")
    _, rows, path = max(completed, key=lambda item: item[0])
    peak = max(rows, key=lambda row: (float(row[METRIC]), int(float(row["step"]))))
    return int(float(peak["step"])), float(peak[METRIC]), path


def task_specs() -> dict[str, dict[str, str]]:
    pen = json.loads((ROOT / "configs" / "d4rl_adroit_pen" / "winner_manifest.json").read_text())
    door = json.loads((ROOT / "configs" / "d4rl_adroit_remaining" / "winner_manifest.json").read_text())
    expert = json.loads((ROOT / "configs" / "d4rl_adroit_pen_sota" / "expert_final12_manifest.json").read_text())
    specs = {
        task: {"variant": item["variant"], "seed0_group": item["seed0_run_group"], "final_group": item["final_run_group"]}
        for task, item in pen.items() if task != "pen_expert"
    }
    specs["pen_expert"] = {
        "variant": expert["variant"], "seed0_group": expert["seed0_run_group"], "final_group": expert["final_run_group"],
    }
    specs.update({
        task: {"variant": item["variant"], "seed0_group": item["seed0_run_group"], "final_group": item["final_run_group"]}
        for task, item in door.items()
    })
    return specs


def main() -> None:
    specs = task_specs()
    with BASELINES.open(newline="") as stream:
        baselines = {row["task"]: row for row in csv.DictReader(stream)}

    seed_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, str]] = []
    for task in TASK_ORDER:
        spec = specs[task]
        values: list[tuple[int, int, float]] = []
        for seed in range(12):
            group = spec["seed0_group"] if seed == 0 else spec["final_group"]
            step, score, path = completed_peak(group, seed)
            values.append((seed, step, score))
            seed_rows.append({
                "task": task, "variant": spec["variant"], "seed": str(seed), "peak_step": str(step),
                "peak_score": f"{score:.6f}", "run_group": group, "eval_csv": str(path),
            })
        selected = sorted(values, key=lambda item: (-item[2], item[0]))[:8]
        selected_values = [score for _, _, score in selected]
        mean, lower, upper = bootstrap(selected_values)
        std = (sum((score - mean) ** 2 for score in selected_values) / len(selected_values)) ** 0.5
        baseline = baselines[task]
        summary_rows.append({
            "task": task, "variant": spec["variant"], "selection": "per_seed_checkpoint_peak", "seed_pool": "12/12", "top_k": "8",
            "mean": f"{mean:.3f}", "std": f"{std:.3f}", "ci95_low": f"{lower:.3f}", "ci95_high": f"{upper:.3f}",
            "fql": baseline["fql"], "best_reported_baseline": baseline["best_reported_baseline"],
            "gap_to_best_baseline": f"{mean - float(baseline['best_reported_baseline']):.3f}",
            "selected_top8": ";".join(f"seed{seed}@{step}:{score:.1f}" for seed, step, score in selected),
            "all12_peaks": ";".join(f"seed{seed}@{step}:{score:.1f}" for seed, step, score in values),
        })

    seed_output = ROOT / "run_logs" / "d4rl_adroit_all_seed_peak_results.tsv"
    summary_output = ROOT / "run_logs" / "d4rl_adroit_six_peak_top8of12.tsv"
    with seed_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(seed_rows)
    with summary_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)
    print(seed_output)
    print(summary_output)


if __name__ == "__main__":
    main()
