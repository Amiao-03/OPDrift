#!/usr/bin/env python3
"""Summarize fixed-500K seed-zero Pen hyperparameter tuning results."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_pen"
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
METRIC = "evaluation/episode.normalized_return"
SELECTION_STEP = 500_000


def score(run_group: str) -> float | None:
    paths = sorted((EXP_ROOT / run_group).glob("sd000_*/eval.csv"))
    if len(paths) != 1:
        return None
    with paths[0].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = [float(row[METRIC]) for row in rows if int(float(row["step"])) == SELECTION_STEP]
    return values[-1] if values else None


def main() -> None:
    manifest = json.loads((CONFIG_DIR / "seed0_tuning_manifest.json").read_text())
    with (CONFIG_DIR / "baselines.csv").open(newline="") as stream:
        baselines = {row["task"]: row for row in csv.DictReader(stream)}
    output = ROOT / "run_logs" / "d4rl_adroit_pen_seed0_tuning.tsv"
    output.parent.mkdir(exist_ok=True)
    grouped: dict[str, list[dict[str, object]]] = {}
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow((
            "task", "env_name", "variant", "score_500k", "fql", "best_reported_baseline",
            "gap_to_best_baseline", "run_group", "config",
        ))
        for row in manifest:
            row["score_500k"] = score(str(row["run_group"]))
            grouped.setdefault(str(row["task"]), []).append(row)
            baseline = baselines[str(row["task"])]
            value = row["score_500k"]
            writer.writerow((
                row["task"], row["env_name"], row["variant"],
                "" if value is None else f"{float(value):.3f}",
                baseline["fql"], baseline["best_reported_baseline"],
                "" if value is None else f"{float(value) - float(baseline['best_reported_baseline']):.3f}",
                row["run_group"], row["config"],
            ))
    completed = sum(row["score_500k"] is not None for row in manifest)
    print(f"{output}\tcomplete={completed}/{len(manifest)}")
    for task, rows in sorted(grouped.items()):
        ready = [row for row in rows if row["score_500k"] is not None]
        if ready:
            winner = max(ready, key=lambda row: float(row["score_500k"]))
            target = float(baselines[task]["best_reported_baseline"])
            value = float(winner["score_500k"])
            print(f"{task}\t{winner['variant']}\t{value:.3f}\tgap_to_best={value - target:.3f}")


if __name__ == "__main__":
    main()
