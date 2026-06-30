#!/usr/bin/env python3
"""Generate per-seed resume queues for final AntMaze runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_final_16seed_queues import parse_gpus, parse_seeds
from generate_antmaze_giant_extension_queues import scalar, write_config
from launch_antmaze_yaml import load_simple_yaml


def latest_seed_dir_with_checkpoint(root: Path, group: str, seed: int, step: int) -> Path:
    group_dir = root / group
    dirs = sorted(group_dir.glob(f"sd{seed:03d}_*"))
    for run_dir in reversed(dirs):
        if (run_dir / f"params_{step}.pkl").exists():
            return run_dir
    raise FileNotFoundError(f"missing {group} seed{seed} params_{step}.pkl")


def queue_text(name: str, runs: list[tuple[str, str, int]]) -> str:
    lines = [f"name: {name}", "runs:"]
    for label, config, seed in runs:
        lines.extend([f"  - label: {label}", f"    config: {config}", f"    seed: {seed}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--from-step", type=int, default=1_000_000)
    parser.add_argument("--to-step", type=int, default=1_200_000)
    parser.add_argument("--queue-prefix", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    gpus = parse_gpus(args.gpus)
    source_cfg = load_simple_yaml(args.source_config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    assignments: dict[int, list[tuple[str, str, int]]] = {gpu: [] for gpu in gpus}
    for idx, seed in enumerate(seeds):
        run_dir = latest_seed_dir_with_checkpoint(args.root, args.group, seed, args.from_step)
        cfg = dict(source_cfg)
        cfg["name"] = f"{source_cfg.get('name', 'final')}_resume_seed{seed:02d}_{args.to_step}"
        cfg["run_group"] = args.group
        cfg["default_seed"] = seed
        cfg["offline_steps"] = args.to_step
        cfg["restore_path"] = str(run_dir)
        cfg["restore_epoch"] = args.from_step
        cfg["start_step"] = args.from_step
        cfg["selection_policy"] = "best_contiguous_window3_resume"
        cfg["notes"] = (
            f"Resume {args.group} seed{seed} from {args.from_step} to {args.to_step}; "
            f"restore={run_dir}."
        )

        config_name = f"{args.source_config.stem}_resume_seed{seed:02d}_{args.from_step}_{args.to_step}.yaml"
        config_path = args.out_dir / config_name
        label = f"{args.group.lower()}_resume_seed{seed:02d}_{args.from_step}_{args.to_step}"
        assignments[gpus[idx % len(gpus)]].append((label, config_name, seed))
        print(f"seed={seed} restore={run_dir} config={config_path}")
        if not args.dry_run:
            write_config(config_path, cfg)

    for gpu in gpus:
        queue_path = args.out_dir / f"{args.queue_prefix}_gpu{gpu}.yaml"
        text = queue_text(f"{args.queue_prefix}_gpu{gpu}", assignments[gpu])
        if args.dry_run:
            print(f"--- {queue_path}")
            print(text, end="")
        else:
            queue_path.write_text(text)
            print(queue_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
