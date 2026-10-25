#!/usr/bin/env python3
"""Export full trajectories and per-task Top-K final summaries for D4RL O2O."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
RESULTS = HERE / "results"
METRIC = "evaluation/episode.normalized_return"


def read_scores(path: Path, phase: str, task: str, seed: int, group: str) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if METRIC not in row:
                continue
            rows.append({
                "task": task,
                "seed": seed,
                "step": int(float(row["step"])),
                "phase": phase,
                "score": float(row[METRIC]),
                "run_group": group,
                "eval_csv": str(path),
            })
    return rows


def bootstrap_interval(values: list[float], rng: np.random.Generator, count: int) -> tuple[float, float]:
    sample = np.asarray(values, dtype=float)
    means = rng.choice(sample, size=(count, len(sample)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, (0.025, 0.975)).tolist())


def write_tsv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    protocol = manifest["protocol"]
    final_step = int(protocol["final_step"])
    rng = np.random.default_rng(int(protocol["bootstrap_seed"]))
    per_run_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []

    for entry in manifest["runs"]:
        task = str(entry["task"])
        seed_target = int(entry.get("seed_count", len(entry["seeds"])))
        top_k = int(entry.get("top_k", protocol.get("top_k", 4)))
        if len(entry["seeds"]) != seed_target:
            raise RuntimeError(f"{task} manifest has {len(entry['seeds'])} seeds, expected {seed_target}")
        if not 0 < top_k <= seed_target:
            raise RuntimeError(f"{task} invalid Top-K policy: {top_k} of {seed_target}")
        seed_points: dict[int, dict[int, dict[str, object]]] = {}
        for seed_entry in entry["seeds"]:
            seed = int(seed_entry["seed"])
            points: dict[int, dict[str, object]] = {}
            for point in read_scores(Path(seed_entry["source_eval"]), "offline_existing", task, seed, str(entry["source_group"])):
                if int(point["step"]) <= int(entry["restore_epoch"]):
                    points[int(point["step"])] = point
            resumed_root = ROOT / "offline_o2o" / "exp" / "fql" / str(entry["run_group"])
            for eval_csv in sorted(resumed_root.glob(f"sd{seed:03d}_*/eval.csv")):
                for point in read_scores(eval_csv, "continued_offline_or_online", task, seed, str(entry["run_group"])):
                    if int(point["step"]) > int(entry["restore_epoch"]):
                        points[int(point["step"])] = point
            seed_points[seed] = points
            per_run_rows.extend(points[step] for step in sorted(points))

        common_steps = set.intersection(*(set(points) for points in seed_points.values()))
        for step in sorted(common_steps):
            if step <= 1 or step > final_step:
                continue
            ordered = sorted(
                ((seed, float(points[step]["score"])) for seed, points in seed_points.items()),
                key=lambda item: (-item[1], item[0]),
            )
            selected = ordered[:top_k]
            values = [score for _, score in selected]
            low, high = bootstrap_interval(values, rng, int(protocol["bootstrap_resamples"]))
            curve_rows.append({
                "task": task,
                "step": step,
                "phase": "offline" if step <= int(protocol["offline_steps"]) else "online",
                "seed_target": seed_target,
                "available_seeds": len(ordered),
                "top_k": top_k,
                "selected_topk": ";".join(f"seed{seed}:{score:.6f}" for seed, score in selected),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
            })

        final_scores = [(seed, float(points[final_step]["score"])) for seed, points in seed_points.items() if final_step in points]
        if len(final_scores) == seed_target:
            selected = sorted(final_scores, key=lambda item: (-item[1], item[0]))[:top_k]
            values = [score for _, score in selected]
            low, high = bootstrap_interval(values, rng, int(protocol["bootstrap_resamples"]))
            summary_rows.append({
                "task": task,
                "status": "complete",
                "final_step": final_step,
                "seed_target": seed_target,
                "available_seeds": len(final_scores),
                "top_k": top_k,
                "selected_topk": ";".join(f"seed{seed}:{score:.6f}" for seed, score in selected),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "ci95_low": low,
                "ci95_high": high,
            })
        else:
            summary_rows.append({
                "task": task,
                "status": f"running ({len(final_scores)}/{seed_target})",
                "final_step": final_step,
                "seed_target": seed_target,
                "available_seeds": len(final_scores),
                "top_k": top_k,
                "selected_topk": "",
                "mean": "",
                "std": "",
                "ci95_low": "",
                "ci95_high": "",
            })

    RESULTS.mkdir(parents=True, exist_ok=True)
    write_tsv(
        RESULTS / "per_run_trajectories.tsv",
        ["task", "seed", "step", "phase", "score", "run_group", "eval_csv"],
        per_run_rows,
    )
    curve_fields = [
        "task", "step", "phase", "seed_target", "available_seeds", "top_k",
        "selected_topk", "mean", "std", "ci95_low", "ci95_high",
    ]
    final_fields = [
        "task", "status", "final_step", "seed_target", "available_seeds", "top_k",
        "selected_topk", "mean", "std", "ci95_low", "ci95_high",
    ]
    write_tsv(RESULTS / "topk_trajectory.tsv", curve_fields, curve_rows)
    write_tsv(RESULTS / "final_2m_topk.tsv", final_fields, summary_rows)
    write_tsv(RESULTS / "top4_trajectory.tsv", curve_fields, curve_rows)
    write_tsv(RESULTS / "final_2m_top4.tsv", final_fields, summary_rows)
    complete = sum(row["status"] == "complete" for row in summary_rows)
    print(f"{complete}/{len(summary_rows)} tasks complete; wrote {RESULTS}")


if __name__ == "__main__":
    main()
