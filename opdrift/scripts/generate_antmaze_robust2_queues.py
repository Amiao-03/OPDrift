#!/usr/bin/env python3
"""Generate two-seed robust validation queues for AntMaze giant tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_antmaze_giant_extension_queues import write_config
from launch_antmaze_yaml import load_simple_yaml


DEFAULT_TASK1_CANDIDATES = [
    ("focus_n009", "task1_focus_n009_delay100_bd010_1m.yaml"),
    ("n008", "task1_n008_delay100_bd010_1m.yaml"),
    ("drift004", "task1_drift004_delay100_bd010_1m.yaml"),
    ("n008_drift004", "task1_deep_n008_drift004_delay100_bd010_1m.yaml"),
    ("n008_drift004_bd009", "task1_focus_n008_drift004_bd009_delay100_1m.yaml"),
    ("n008_ref015", "task1_deep_n008_ref015_delay100_bd010_1m.yaml"),
    ("q090", "task1_q090_delay100_bd010_1m.yaml"),
    ("base_delay100_bd010", "task1_delay100_bd010_1m.yaml"),
]


def parse_candidates(raw: str | None) -> list[tuple[str, str]]:
    if raw is None or raw.strip() == "":
        return DEFAULT_TASK1_CANDIDATES
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"candidate must be tag=config.yaml: {item}")
        tag, config = item.split("=", 1)
        out.append((tag.strip(), config.strip()))
    if not out:
        raise ValueError("empty candidate list")
    return out


def parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_s, end_s = item.split("-", 1)
            seeds.extend(range(int(start_s), int(end_s) + 1))
        else:
            seeds.append(int(item))
    seeds = sorted(dict.fromkeys(seeds))
    if not seeds:
        raise ValueError("empty seed list")
    return seeds


def queue_text(task: int, gpu: int, tag: str, config_name: str, seeds: list[int]) -> str:
    lines = [f"name: antmaze_giant_task{task}_rob2_{tag}_gpu{gpu}", "runs:"]
    for seed in seeds:
        lines.extend(
            [
                f"  - label: gt{task}_rob2_{tag}_seed{seed:02d}",
                f"    config: {config_name}",
                f"    seed: {seed}",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=1)
    parser.add_argument("--config-dir", type=Path, default=Path("configs/antmaze_giant_singletask"))
    parser.add_argument("--candidates", default=None, help="Comma list of tag=config.yaml entries.")
    parser.add_argument("--seeds", default="0-1")
    parser.add_argument("--queue-prefix", default="queue_task1_rob2_seed0_1")
    parser.add_argument("--group-prefix", default="ANTG_T1_ROB2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    candidates = parse_candidates(args.candidates)
    seeds = parse_seeds(args.seeds)
    args.config_dir.mkdir(parents=True, exist_ok=True)

    for gpu, (tag, source_name) in enumerate(candidates):
        source_path = args.config_dir / source_name
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        cfg = load_simple_yaml(source_path)
        out_name = f"task{args.task}_rob2_{tag}_1m.yaml"
        new_cfg = dict(cfg)
        new_cfg["name"] = f"giant_task{args.task}_rob2_{tag}_1m"
        new_cfg["run_group"] = f"{args.group_prefix}_{tag.upper()}_1M"
        new_cfg["offline_steps"] = 1_000_000
        new_cfg["eval_interval"] = 100_000
        new_cfg["save_interval"] = 100_000
        new_cfg["selection_policy"] = "robust_seed0_1_best_contiguous_window3"
        new_cfg["notes"] = (
            f"Two-seed robust validation for task{args.task}; "
            f"source={source_name}; seeds={','.join(str(seed) for seed in seeds)}."
        )

        config_path = args.config_dir / out_name
        queue_path = args.config_dir / f"{args.queue_prefix}_gpu{gpu}.yaml"
        print(f"candidate={tag} source={source_path} config={config_path} queue={queue_path}")
        if args.dry_run:
            print(f"--- {config_path}")
            write_config_preview = []
            for key in ("name", "run_group", "offline_steps", "eval_interval", "save_interval", "selection_policy"):
                write_config_preview.append(f"{key}: {new_cfg.get(key)}")
            print("\n".join(write_config_preview))
            print(f"--- {queue_path}")
            print(queue_text(args.task, gpu, tag, out_name, seeds), end="")
        else:
            write_config(config_path, new_cfg)
            queue_path.write_text(queue_text(args.task, gpu, tag, out_name, seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
