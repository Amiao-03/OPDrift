#!/usr/bin/env python3
"""Archive cube-double O2O learning-curve points for plotting."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def seed_from_path(path: Path) -> str:
    match = re.search(r"sd(\d+)_", path.name)
    return match.group(1) if match else "NA"


def is_cube_o2o_run(run_dir: Path) -> bool:
    path_text = str(run_dir).upper()
    if "CUBE_O2O" in path_text or "CUBE_DOUBLE_O2O" in path_text:
        return True
    flags_path = run_dir / "flags.json"
    if not flags_path.exists():
        return False
    try:
        flags = json.loads(flags_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    text = json.dumps(flags)
    return "cube-double-play" in text or "ogbench-cube-double-play" in text


def discover_run_dirs(root: Path) -> list[Path]:
    run_dirs = []
    for current, _, files in os.walk(root):
        names = set(files)
        path = Path(current)
        if "eval.csv" in names and is_cube_o2o_run(path):
            run_dirs.append(path)
    return sorted(run_dirs)


def phase(step: int) -> str:
    if step <= 1_000_000:
        return "offline"
    return "online"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--out-dir", type=Path, default=Path("run_logs/o2o_curve_snapshots"))
    ns = parser.parse_args()

    root = ns.root.resolve()
    ns.out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = ns.out_dir / f"cube_o2o_curve_snapshot_{timestamp}.csv"
    latest_path = ns.out_dir / "cube_o2o_curve_latest.csv"

    rows = []
    for run_dir in discover_run_dirs(root):
        group = run_dir.parent.name
        seed = seed_from_path(run_dir)
        for row in read_csv(run_dir / "eval.csv"):
            try:
                step = int(float(row["step"]))
                success = float(row.get("evaluation/success", ""))
            except (KeyError, TypeError, ValueError):
                continue
            episode_return = row.get("evaluation/episode.return", "")
            episode_length = row.get("evaluation/episode.length", "")
            rows.append(
                {
                    "group": group,
                    "seed": seed,
                    "run_dir": str(run_dir.relative_to(root)),
                    "step": step,
                    "phase": phase(step),
                    "success": success,
                    "success_pct": 100.0 * success,
                    "episode_return": episode_return,
                    "episode_length": episode_length,
                }
            )

    rows.sort(key=lambda r: (r["group"], r["seed"], int(r["step"])))
    fieldnames = [
        "group",
        "seed",
        "run_dir",
        "step",
        "phase",
        "success",
        "success_pct",
        "episode_return",
        "episode_length",
    ]
    for path in (out_path, latest_path):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"runs={len({row['run_dir'] for row in rows})} points={len(rows)}")
    print(f"snapshot={out_path}")
    print(f"latest={latest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
