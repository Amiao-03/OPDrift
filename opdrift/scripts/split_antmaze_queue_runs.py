#!/usr/bin/env python3
"""Split sequential queue files into one-run queue files for same-GPU concurrency."""

from __future__ import annotations

import argparse
import string
from pathlib import Path

from launch_antmaze_yaml_queue import load_queue


def queue_text(name: str, runs: list[dict]) -> str:
    lines = [f"name: {name}", "runs:"]
    for run in runs:
        lines.extend(
            [
                f"  - label: {run['label']}",
                f"    config: {run['config']}",
                f"    seed: {run.get('seed', 0)}",
            ]
        )
    return "\n".join(lines) + "\n"


def chunk_runs(runs: list[dict], max_groups: int | None) -> list[list[dict]]:
    if not runs:
        return []
    if max_groups is None or max_groups <= 0:
        return [[run] for run in runs]

    group_count = min(max_groups, len(runs))
    groups: list[list[dict]] = []
    start = 0
    remaining_runs = len(runs)
    remaining_groups = group_count
    while remaining_groups > 0:
        group_size = (remaining_runs + remaining_groups - 1) // remaining_groups
        end = start + group_size
        groups.append(runs[start:end])
        start = end
        remaining_runs = len(runs) - start
        remaining_groups -= 1
    return groups


def parse_gpu_suffix(path: Path) -> tuple[str, str]:
    stem = path.stem
    marker = "_gpu"
    if marker not in stem:
        raise ValueError(f"queue filename must contain '{marker}': {path.name}")
    prefix, suffix = stem.rsplit(marker, 1)
    if not suffix or not suffix[0].isdigit():
        raise ValueError(f"queue filename must end with a gpu id: {path.name}")
    digits = []
    for ch in suffix:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    gpu = "".join(digits)
    return prefix, gpu


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-glob", required=True, help="Glob for source queue files.")
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--out-prefix", required=True, help="Stem prefix for exploded queue files.")
    parser.add_argument(
        "--max-files-per-gpu",
        type=int,
        default=None,
        help="Cap the number of output queue files per physical GPU; each output file may contain multiple sequential runs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    queue_paths = sorted(args.config_dir.glob(args.queue_glob))
    if not queue_paths:
        raise FileNotFoundError(f"no queue files matched {args.queue_glob} under {args.config_dir}")

    stale_output_paths = sorted(args.config_dir.glob(f"{args.out_prefix}_gpu*.yaml"))
    if stale_output_paths and not args.dry_run:
        for stale_path in stale_output_paths:
            stale_path.unlink()
            print(f"removed_stale_output={stale_path.name}")

    for queue_path in queue_paths:
        queue = load_queue(queue_path)
        _, gpu = parse_gpu_suffix(queue_path)
        runs = queue.get("runs", [])
        if not runs:
            continue
        for idx, run_group in enumerate(chunk_runs(runs, args.max_files_per_gpu)):
            suffix = string.ascii_lowercase[idx]
            out_name = f"{args.out_prefix}_gpu{gpu}{suffix}.yaml"
            out_path = args.config_dir / out_name
            queue_name = f"{queue.get('name', queue_path.stem)}_{suffix}"
            text = queue_text(queue_name, run_group)
            labels = ",".join(str(run["label"]) for run in run_group)
            print(f"source={queue_path.name} runs={labels} out={out_path.name}")
            if not args.dry_run:
                out_path.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
