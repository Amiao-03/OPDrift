#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"

POLICIES = {
    "d4rl-antmaze-umaze-v2": (tuple(range(16, 24)), 4),
    "d4rl-antmaze-umaze-diverse-v2": (tuple(range(16, 24)), 4),
    "d4rl-antmaze-medium-play-v2": (tuple(range(6)), 3),
    "d4rl-antmaze-medium-diverse-v2": (tuple(range(6)), 3),
    "d4rl-antmaze-large-play-v2": (tuple(range(16, 22)), 3),
    "d4rl-antmaze-large-diverse-v2": (tuple(range(8, 14)), 3),
    "d4rl-pen-cloned-v1": (tuple(range(1, 7)), 3),
    "d4rl-door-cloned-v1": (tuple(range(1, 7)), 3),
}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    for entry in manifest["runs"]:
        task = str(entry["task"])
        allowed, top_k = POLICIES[task]
        seeds = {int(item["seed"]): item for item in entry["seeds"]}
        missing = sorted(set(allowed) - set(seeds))
        if missing:
            raise RuntimeError(f"{task} missing manifest seeds: {missing}")
        entry["seeds"] = [seeds[seed] for seed in allowed]
        entry["seed_count"] = len(allowed)
        entry["top_k"] = top_k
    manifest["protocol"]["selection"] = "per_task_topk_at_final_total_step_2000000"
    manifest["protocol"]["remaining_seed_count"] = 6
    manifest["protocol"]["remaining_top_k"] = 3
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("updated manifest: completed U-Maze tasks remain 8/Top-4; remaining tasks use 6/Top-3")


if __name__ == "__main__":
    main()
