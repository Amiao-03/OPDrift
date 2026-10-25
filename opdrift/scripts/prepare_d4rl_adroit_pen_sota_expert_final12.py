#!/usr/bin/env python3
"""Prepare the sole materially improved Pen-expert SOTA confirmation run."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_pen_sota"
GPUS = ("3", "5", "7", "8", "9")
TASK = "pen_expert"
VARIANT = "late_low_distill"
SOURCE_CONFIG = CONFIG_DIR / f"{TASK}_{VARIANT}_sota_seed0_500k.yaml"
SOURCE_GROUP = "D4RL_ADROIT_PEN_EXPERT_LATE_LOW_DISTILL_SOTA_S0_500K"
FINAL_GROUP = "D4RL_ADROIT_PEN_EXPERT_LATE_LOW_DISTILL_SOTA_FINAL12_500K"
FINAL_CONFIG = f"{TASK}_{VARIANT}_sota_final12_500k.yaml"


def final_config() -> None:
    lines: list[str] = []
    for line in SOURCE_CONFIG.read_text().splitlines():
        key = line.split(":", 1)[0].strip()
        if key == "name":
            lines.append("name: d4rl_adroit_pen_expert_late_low_distill_sota_final12_500k")
        elif key == "run_group":
            lines.append(f"run_group: {FINAL_GROUP}")
        elif key == "selection_policy":
            lines.append("selection_policy: pen_sota_material_gain_final12_confirmation")
        else:
            lines.append(line)
    (CONFIG_DIR / FINAL_CONFIG).write_text("\n".join(lines) + "\n")


def main() -> None:
    final_config()
    for path in CONFIG_DIR.glob("queue_expert_final12_gpu*.yaml"):
        path.unlink()
    queues = {gpu: [] for gpu in GPUS}
    for index, seed in enumerate(range(1, 12)):
        queues[GPUS[index % len(GPUS)]].append(seed)
    for gpu, seeds in queues.items():
        lines = [f"name: d4rl_adroit_pen_expert_final12_gpu{gpu}", "runs:"]
        for seed in seeds:
            lines.extend((
                f"  - label: pen_expert_late_low_distill_s{seed:02d}",
                f"    config: {FINAL_CONFIG}",
                f"    seed: {seed}",
            ))
        (CONFIG_DIR / f"queue_expert_final12_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    manifest = {
        "task": TASK,
        "variant": VARIANT,
        "seed0_run_group": SOURCE_GROUP,
        "seed0_score_500k": 145.54001053254424,
        "final_run_group": FINAL_GROUP,
        "final_config": FINAL_CONFIG,
        "selection_step": 500000,
        "seed_pool": "0-11",
        "promotion_rule": "seed-zero gain >= 3.0 over prior Pen-expert winner",
    }
    (CONFIG_DIR / "expert_final12_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(CONFIG_DIR / "expert_final12_manifest.json")


if __name__ == "__main__":
    main()
