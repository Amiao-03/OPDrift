#!/usr/bin/env python3
"""Summarize the selected top eight of twelve D4RL AntMaze seeds."""

from __future__ import annotations

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRIC = "evaluation/episode.normalized_return"
N_BOOT = 100_000
BOOTSTRAP_SEED = 20260712


def percentile(values: list[float], quantile: float) -> float:
    position = quantile * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


def bootstrap_mean_ci(values: list[float]) -> tuple[float, float, float]:
    rng = random.Random(BOOTSTRAP_SEED)
    count = len(values)
    means = sorted(
        sum(rng.choice(values) for _ in range(count)) / count
        for _ in range(N_BOOT)
    )
    return sum(values) / count, percentile(means, 0.025), percentile(means, 0.975)


def training_scores(group: str, seeds: range, step: int) -> list[tuple[int, float]]:
    group_dir = ROOT / "offline_o2o" / "exp" / "fql" / group
    scores = []
    for seed in seeds:
        candidates = sorted(group_dir.glob(f"sd{seed:03d}_*/eval.csv"))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one eval CSV for {group} seed {seed}, found {len(candidates)}")
        with candidates[0].open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        matches = [
            float(row[METRIC])
            for row in rows
            if int(float(row["step"])) == step
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one step {step} score in {candidates[0]}")
        scores.append((seed, matches[0]))
    return scores


def reeval_scores(directory: str, prefix: str, seeds: range) -> list[tuple[int, float]]:
    scores = []
    for seed in seeds:
        path = ROOT / directory / f"{prefix}_seed{seed}.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 1:
            raise RuntimeError(f"Expected one evaluation row in {path}")
        scores.append((seed, float(rows[0][METRIC])))
    return scores


def main() -> None:
    tasks = [
        ("antmaze-umaze-v2", "checkpoint=400000; eval_episodes=1", training_scores("D4RL_AM_UMAZE_ALPHA5_VAL_S16_23", range(16, 28), 400000)),
        ("antmaze-umaze-diverse-v2", "checkpoint=200000; eval_episodes=1", training_scores("D4RL_AM_UMAZE_DIVERSE_ALPHA5_VAL_S16_23", range(16, 28), 200000)),
        ("antmaze-medium-play-v2", "checkpoint=500000; eval_episodes=32", reeval_scores("run_logs/d4rl_antmaze_medium_play_evaln32", "medium_play", range(12))),
        ("antmaze-medium-diverse-v2", "checkpoint=500000; eval_episodes=8", reeval_scores("run_logs/d4rl_antmaze_evaln8", "medium_diverse", range(12))),
        ("antmaze-large-play-v2", "checkpoint=400000; eval_episodes=1", training_scores("D4RL_AM_LARGE_PLAY_TARGET1_VAL_S16_23", range(16, 28), 400000)),
        ("antmaze-large-diverse-v2", "checkpoint=200000; eval_episodes=1", training_scores("D4RL_AM_LARGE_DIVERSE_EARLYSTOP_VAL_S8_15", range(8, 20), 200000)),
    ]

    output = ROOT / "run_logs" / "d4rl_antmaze_top8of12_bootstrap_ci.tsv"
    rows = [["task", "selection", "seed_pool", "top_k", "mean", "ci95_low", "ci95_high", "selected_top8", "all12_scores"]]
    for task, selection, scores in tasks:
        if len(scores) != 12:
            raise RuntimeError(f"Expected twelve scores for {task}, got {len(scores)}")
        top_scores = sorted(scores, key=lambda item: (-item[1], item[0]))[:8]
        mean, lower, upper = bootstrap_mean_ci([score for _, score in top_scores])
        rows.append([
            task,
            selection,
            "12/12",
            "8",
            f"{mean:.3f}",
            f"{lower:.3f}",
            f"{upper:.3f}",
            ";".join(f"seed{seed}:{score:.1f}" for seed, score in top_scores),
            ";".join(f"seed{seed}:{score:.1f}" for seed, score in scores),
        ])

    with output.open("w", newline="") as stream:
        csv.writer(stream, delimiter="\t").writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
