#!/usr/bin/env python3
"""Compare the second Pen OPDrift-only seed-zero sweep to incumbents.

The report is intentionally descriptive rather than launching more training:
only a candidate with a material fixed-horizon improvement should be promoted
to a new twelve-seed confirmation campaign.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_pen_sota"
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
BASELINES = ROOT / "configs" / "d4rl_adroit_reference_baselines.csv"
INCUMBENTS = ROOT / "configs" / "d4rl_adroit_pen" / "winner_manifest.json"
METRIC = "evaluation/episode.normalized_return"
STEP = 500_000
MATERIAL_GAIN = 3.0


def score(run_group: str) -> float | None:
    """Return the completed 500K evaluation, ignoring incomplete retries."""
    values: list[float] = []
    for path in sorted((EXP_ROOT / run_group).glob("sd000_*/eval.csv")):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        values.extend(
            float(row[METRIC]) for row in rows if int(float(row["step"])) == STEP
        )
    return values[-1] if values else None


def main() -> None:
    candidates = json.loads((CONFIG_DIR / "manifest.json").read_text())
    incumbents = json.loads(INCUMBENTS.read_text())
    with BASELINES.open(newline="") as stream:
        baselines = {row["task"]: row for row in csv.DictReader(stream)}

    by_task: dict[str, list[dict[str, object]]] = {}
    for candidate in candidates:
        candidate["score_500k"] = score(str(candidate["run_group"]))
        by_task.setdefault(str(candidate["task"]), []).append(candidate)

    output = ROOT / "run_logs" / "d4rl_adroit_pen_sota_seed0_tuning.tsv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow((
            "task", "variant", "score_500k", "incumbent_variant", "incumbent_score_500k",
            "gain_vs_incumbent", "best_reported_baseline", "gap_to_best_baseline",
            "decision", "run_group", "config",
        ))
        completed = 0
        for task in sorted(by_task):
            incumbent = incumbents[task]
            incumbent_score = float(incumbent["seed0_selection_score"])
            target = float(baselines[task]["best_reported_baseline"])
            for candidate in by_task[task]:
                value = candidate["score_500k"]
                if value is None:
                    decision = "incomplete"
                    gain = None
                else:
                    completed += 1
                    gain = float(value) - incumbent_score
                    decision = (
                        "promote_to_new_12seed_confirmation"
                        if gain >= MATERIAL_GAIN
                        else "do_not_expand_without_material_gain"
                    )
                writer.writerow((
                    task, candidate["variant"], "" if value is None else f"{float(value):.3f}",
                    incumbent["variant"], f"{incumbent_score:.3f}",
                    "" if gain is None else f"{gain:.3f}", f"{target:.3f}",
                    "" if value is None else f"{float(value) - target:.3f}", decision,
                    candidate["run_group"], candidate["config"],
                ))
    print(f"{output}\tcomplete={completed}/{len(candidates)}")


if __name__ == "__main__":
    main()
