#!/usr/bin/env python3
"""Generate giant task5 seed0 sweep configs from large-task5 templates."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_giant_extension_queues import write_config
from launch_antmaze_yaml import load_simple_yaml


FIRST = [
    ("p2_d9_bd010", "task5_phase2_d9_bd010_1m.yaml"),
    ("p2_d8_bd008", "task5_phase2_d8_bd008_1m.yaml"),
    ("p2_d8_q090_bd010", "task5_phase2_d8_q090_bd010_1m.yaml"),
    ("p2_d8_bd012", "task5_phase2_d8_bd012_1m.yaml"),
    ("p2_d8_n008_bd010", "task5_phase2_d8_n008_bd010_1m.yaml"),
    ("p3_d8_q075_bd010", "task5_phase3_d8_q075_bd010_1m.yaml"),
    ("p3_d8_drift006_bd010", "task5_phase3_d8_drift006_bd010_1m.yaml"),
    ("d8_bd010", "task5_d8_bd010_1m.yaml"),
]

PHASE2 = [
    ("bd010", "task5_bd010_1m.yaml"),
    ("bd012", "task5_bd012_1m.yaml"),
    ("drift006_bd010", "task5_drift006_bd010_1m.yaml"),
    ("q050_bd010", "task5_q050_bd010_1m.yaml"),
    ("q125_bd010", "task5_q125_bd010_1m.yaml"),
    ("ref010_bd010", "task5_ref010_bd010_1m.yaml"),
    ("ref015_bd010", "task5_ref015_bd010_1m.yaml"),
    ("delay200_bd010", "task5_delay200_bd010_1m.yaml"),
]


def queue_text(name: str, runs: list[tuple[str, str]]) -> str:
    lines = [f"name: {name}", "runs:"]
    for label, config in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", "    seed: 0"])
    return "\n".join(lines) + "\n"


def emit_family(
    source_dir: Path,
    out_dir: Path,
    candidates: list[tuple[str, str]],
    prefix: str,
    queue_prefix: str,
    dry_run: bool,
) -> None:
    for gpu, (tag, source_name) in enumerate(candidates):
        source_path = source_dir / source_name
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        cfg = load_simple_yaml(source_path)
        cfg["name"] = f"giant_task5_{prefix}_{tag}_1m"
        cfg["offline_task"] = "ogbench-antmaze-giant-navigate-task5"
        cfg["run_group"] = f"ANTG_T5_{prefix.upper()}_{tag.upper()}_1M"
        cfg["offline_steps"] = 1_000_000
        cfg["eval_interval"] = 100_000
        cfg["eval_episodes"] = 50
        cfg["save_interval"] = 100_000
        cfg["selection_policy"] = "best_contiguous_window3"
        cfg["notes"] = (
            f"Giant task5 {prefix} seed0 sweep copied from large task5 source={source_name}; "
            "run at 1M first, extend only if late trend is strong."
        )
        config_name = f"task5_{prefix}_{tag}_1m.yaml"
        config_path = out_dir / config_name
        queue_path = out_dir / f"{queue_prefix}_gpu{gpu}.yaml"
        print(f"{prefix}: tag={tag} source={source_path} config={config_path} queue={queue_path}")
        if not dry_run:
            write_config(config_path, cfg)
            queue_path.write_text(queue_text(f"antmaze_giant_task5_{prefix}_seed0_gpu{gpu}", [(f"gt5_{prefix}_{tag}_seed00", config_name)]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("configs/antmaze_large_multitask"))
    parser.add_argument("--out-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    emit_family(args.source_dir, args.out_dir, FIRST, "seed0", "queue_task5_seed0_sweep", args.dry_run)
    emit_family(args.source_dir, args.out_dir, PHASE2, "phase2", "queue_task5_phase2_seed0", args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
