#!/usr/bin/env python3
"""Summarize one-million-step fixed-OPDrift Door candidates."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_remaining"
BASELINE_PATH = ROOT / "configs" / "d4rl_adroit_reference_baselines.csv"
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
METRIC = "evaluation/episode.normalized_return"
STEP = 1_000_000


def score(group: str) -> float | None:
    paths = sorted((EXP_ROOT / group).glob("sd000_*/eval.csv"))
    if len(paths) != 1:
        return None
    with paths[0].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = [float(row[METRIC]) for row in rows if int(float(row["step"])) == STEP]
    return values[-1] if values else None


def main() -> None:
    manifest = json.loads((CONFIG_DIR / "refine1m_manifest.json").read_text())
    with BASELINE_PATH.open(newline="") as stream:
        baselines = {row["task"]: row for row in csv.DictReader(stream)}
    output = ROOT / "run_logs" / "d4rl_adroit_door_refine1m.tsv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("task", "variant", "rank_at_500k", "score_500k", "score_1m", "best_reported_baseline", "gap_to_best_baseline", "run_group", "config"))
        for row in manifest:
            value = score(row["run_group"])
            target = float(baselines[row["task"]]["best_reported_baseline"])
            writer.writerow((
                row["task"], row["variant"], row["rank_at_500k"], row["score_500k"],
                "" if value is None else f"{value:.3f}", target,
                "" if value is None else f"{value - target:.3f}", row["run_group"], row["config"],
            ))
    completed = sum(score(row["run_group"]) is not None for row in manifest)
    print(f"{output}\tcomplete={completed}/{len(manifest)}")


if __name__ == "__main__":
    main()
