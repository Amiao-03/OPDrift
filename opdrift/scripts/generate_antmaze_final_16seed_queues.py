#!/usr/bin/env python3
"""Generate GPU queue files for an AntMaze final seed batch."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def config_exists(out_dir: Path, config: str) -> bool:
    root = Path(__file__).resolve().parents[1]
    candidates = [
        out_dir / config,
        Path(config),
        root / config,
        root / "configs" / "antmaze_large_multitask" / config,
    ]
    return any(candidate.exists() for candidate in candidates)


def parse_gpus(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return list(range(8))
    gpus: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        gpu = int(item)
        if gpu in gpus:
            raise ValueError(f"Duplicate GPU id: {gpu}")
        gpus.append(gpu)
    if not gpus:
        raise ValueError("GPU list is empty")
    return gpus


def parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"Invalid seed range: {item}")
            values = range(start, end + 1)
        else:
            values = [int(item)]
        for seed in values:
            if seed in seeds:
                raise ValueError(f"Duplicate seed: {seed}")
            if seed < 0:
                raise ValueError(f"Invalid negative seed: {seed}")
            seeds.append(seed)
    if not seeds:
        raise ValueError("Seed list is empty")
    return seeds


def auto_queue_suffix(seeds: list[int]) -> str:
    if seeds == list(range(16)):
        return "16seed"
    ordered = sorted(seeds)
    if ordered == list(range(ordered[0], ordered[-1] + 1)):
        return f"seed{ordered[0]}_{ordered[-1]}"
    return "seeds" + "_".join(str(seed) for seed in ordered)


def queue_text(task: str, tag: str, queue_suffix: str, config: str, gpu: int, seeds: list[int]) -> str:
    lines = [
        f"name: antmaze_task{task}_{tag}_{queue_suffix}_gpu{gpu}",
        "runs:",
    ]
    for seed in seeds:
        lines.extend(
            [
                f"  - label: t{task}_{tag}_seed{seed:02d}",
                f"    config: {config}",
                f"    seed: {seed}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Task id used in labels, e.g. 3.")
    parser.add_argument("--tag", required=True, help="Short config tag, e.g. final_d8.")
    parser.add_argument("--config", required=True, help="Config YAML filename or path.")
    parser.add_argument("--out-dir", type=Path, default=Path("configs/antmaze_large_multitask"))
    parser.add_argument(
        "--seeds",
        default=os.environ.get("ANTMAZE_FINAL_SEEDS", "0-15"),
        help="Comma/range seed spec, e.g. 0-7, 8-15, or 0,2,4. Defaults to ANTMAZE_FINAL_SEEDS or 0-15.",
    )
    parser.add_argument(
        "--queue-suffix",
        default=None,
        help="Queue filename suffix after task/tag. Defaults to 16seed for 0-15, seed0_7 for 0-7, etc.",
    )
    parser.add_argument(
        "--gpus",
        default=os.environ.get("ANTMAZE_FINAL_GPUS"),
        help="Comma-separated physical GPU ids. Defaults to ANTMAZE_FINAL_GPUS or 0,1,2,3,4,5,6,7.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    if not config_exists(out_dir, args.config):
        raise FileNotFoundError(args.config)

    gpus = parse_gpus(args.gpus)
    seeds = parse_seeds(args.seeds)
    queue_suffix = args.queue_suffix or auto_queue_suffix(seeds)
    assignments = {gpu: [] for gpu in gpus}
    for idx, seed in enumerate(seeds):
        assignments[gpus[idx % len(gpus)]].append(seed)

    prefix = f"queue_task{args.task}_{args.tag}_{queue_suffix}"
    stale_paths = sorted(out_dir.glob(f"{prefix}_gpu*.yaml"))
    if stale_paths and not args.dry_run:
        for stale_path in stale_paths:
            stale_path.unlink()
            print(f"removed_stale_queue={stale_path}")

    for gpu in gpus:
        path = out_dir / f"{prefix}_gpu{gpu}.yaml"
        text = queue_text(args.task, args.tag, queue_suffix, args.config, gpu, assignments[gpu])
        if args.dry_run:
            print(f"--- {path}")
            print(text, end="")
        else:
            path.write_text(text)
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
