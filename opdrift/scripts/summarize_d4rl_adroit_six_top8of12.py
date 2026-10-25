#!/usr/bin/env python3
"""Combine validated Pen and Door top-eight-of-twelve reports."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = (
    ROOT / "run_logs" / "d4rl_adroit_pen_top8of12.tsv",
    ROOT / "run_logs" / "d4rl_adroit_door_top8of12.tsv",
)
TASK_ORDER = (
    "pen_human", "pen_cloned", "pen_expert",
    "door_human", "door_cloned", "door_expert",
)


def read_report(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise RuntimeError(f"Missing source report: {path}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        task = row["task"]
        if task in result:
            raise RuntimeError(f"Duplicate task {task} in {path}")
        if row["seed_pool"] != "12/12" or row["top_k"] != "8":
            raise RuntimeError(f"Unverified seed/top-k protocol for {task} in {path}")
        result[task] = row
    return result


def main() -> None:
    rows: dict[str, dict[str, str]] = {}
    for report in REPORTS:
        for task, row in read_report(report).items():
            if task in rows:
                raise RuntimeError(f"Task {task} appears in multiple reports")
            rows[task] = row
    if set(rows) != set(TASK_ORDER):
        missing = sorted(set(TASK_ORDER) - set(rows))
        unexpected = sorted(set(rows) - set(TASK_ORDER))
        raise RuntimeError(f"Expected exactly six tasks; missing={missing}, unexpected={unexpected}")

    output = ROOT / "run_logs" / "d4rl_adroit_six_top8of12.tsv"
    fieldnames = (
        "task", "variant", "seed_pool", "top_k", "mean", "std", "ci95_low", "ci95_high",
        "fql", "best_reported_baseline", "gap_to_best_baseline", "selected_top8", "all12_scores",
    )
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for task in TASK_ORDER:
            writer.writerow({field: rows[task][field] for field in fieldnames})
    print(output)


if __name__ == "__main__":
    main()
