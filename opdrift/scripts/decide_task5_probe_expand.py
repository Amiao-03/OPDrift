#!/usr/bin/env python3
"""Choose the best task5 seed0 probe and optionally launch a 12-seed expansion."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

from launch_antmaze_yaml import load_simple_yaml
from summarize_offline_peaks import label, summarize_group


def find_config_for_group(config_dir: Path, run_group: str) -> Path | None:
    for path in sorted(config_dir.glob("*.yaml")):
        try:
            cfg = load_simple_yaml(path)
        except Exception:
            continue
        if str(cfg.get("run_group", "")) == run_group:
            return path
    return None


def write_queues(config_dir: Path, config_path: Path, queue_prefix: str, seeds: list[int]) -> list[Path]:
    slots = [(gpu, suffix) for gpu in (0, 1, 2, 3) for suffix in ("a", "b")]
    assigned: dict[tuple[int, str], list[int]] = {slot: [] for slot in slots}
    for index, seed in enumerate(seeds):
        assigned[slots[index % len(slots)]].append(seed)

    queue_paths: list[Path] = []
    for (gpu, suffix), slot_seeds in assigned.items():
        if not slot_seeds:
            continue
        queue_path = config_dir / f"{queue_prefix}_gpu{gpu}{suffix}.yaml"
        lines = [f"name: {queue_prefix}_gpu{gpu}{suffix}", "runs:"]
        for seed in slot_seeds:
            lines.extend(
                [
                    f"  - label: task5_bestprobe_seed{seed:02d}",
                    f"    config: {config_path.name}",
                    f"    seed: {seed}",
                ]
            )
        queue_path.write_text("\n".join(lines) + "\n")
        queue_paths.append(queue_path)
    return queue_paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("configs/puzzle_4x4_100m_sparse_singletask"),
    )
    parser.add_argument("--pattern", default="P4S_T5_PROBE_*")
    parser.add_argument("--min-step", type=int, default=50_000)
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--threshold", type=float, default=14.0)
    parser.add_argument("--seeds", default="0-11")
    parser.add_argument("--queue-prefix", default=None)
    parser.add_argument("--launch-session", default=None)
    parser.add_argument("--launcher", default="scripts/launch_antmaze_queue_glob_tmux.sh")
    ns = parser.parse_args()

    candidates = []
    for group_dir in sorted(ns.root.glob(ns.pattern)):
        if not group_dir.is_dir():
            continue
        summary = summarize_group(
            group_dir=group_dir,
            metric="evaluation/success",
            scale=100.0,
            min_step=ns.min_step,
            final_step=ns.final_step,
            top_k=1,
        )
        if summary is None:
            continue
        peak = summary["peak"]
        candidates.append((peak[1], peak[0], summary["group"], summary))

    if not candidates:
        print("[decide] no probe has an eval point after min_step; no launch")
        return 0

    candidates.sort(reverse=True)
    best_value, best_step, best_group, _summary = candidates[0]
    print(f"[decide] best_probe group={best_group} peak={best_value:.1f} step={label(best_step)}")
    if best_value < ns.threshold:
        print(f"[decide] best peak below threshold {ns.threshold:.1f}; no launch")
        return 0

    config_path = find_config_for_group(ns.config_dir, best_group)
    if config_path is None:
        raise FileNotFoundError(f"no config found for run_group={best_group}")

    if "-" in ns.seeds:
        start, end = ns.seeds.split("-", 1)
        seeds = list(range(int(start), int(end) + 1))
    else:
        seeds = [int(item) for item in ns.seeds.split(",") if item.strip()]

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    queue_prefix = ns.queue_prefix or f"queue_task5_bestprobe_expand_{stamp}"
    queue_paths = write_queues(ns.config_dir, config_path, queue_prefix, seeds)
    print(f"[decide] config={config_path}")
    print(f"[decide] wrote {len(queue_paths)} queue files prefix={queue_prefix}")

    if ns.launch_session:
        pattern = str(ns.config_dir / f"{queue_prefix}_gpu*.yaml")
        env = os.environ.copy()
        env.setdefault("OPDRIFT_CONDA_ENV", "opdrift")
        cmd = ["bash", ns.launcher, pattern, ns.launch_session]
        print(f"[decide] launching {' '.join(cmd)}")
        return subprocess.run(cmd, env=env, check=False).returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
