#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
SOURCE_DIR = CAMPAIGN / "queues"
OUTPUT_DIR = CAMPAIGN / "queues_two_per_gpu"
GPU_ORDER = (0, 1, 2, 3, 5, 7)
COMPLETED_PREFIX = 4


def load_runs(path: Path) -> list[dict[str, str]]:
    runs: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in path.read_text().splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("- "):
            current = {}
            runs.append(current)
            stripped = stripped[2:].strip()
        if current is None or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        current[key.strip()] = value.strip()
    return runs


def write_queue(path: Path, gpu: int, runs: list[dict[str, str]]) -> None:
    lines = [f"name: d4rl_o2o_2m_gpu{gpu}_lane2", "runs:"]
    for run in runs:
        lines.extend(
            [
                f"  - label: {run['label']}",
                f"    config: {run['config']}",
                f"    seed: {run['seed']}",
            ]
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_runs = {
        gpu: load_runs(SOURCE_DIR / f"queue_gpu{gpu}.yaml")[COMPLETED_PREFIX:]
        for gpu in GPU_ORDER
    }
    expected = {
        run["label"] for runs in source_runs.values() for run in runs
    }
    emitted: set[str] = set()
    for target_index, target_gpu in enumerate(GPU_ORDER):
        source_gpu = GPU_ORDER[target_index - 1]
        runs = source_runs[source_gpu]
        write_queue(OUTPUT_DIR / f"queue_gpu{target_gpu}_lane2.yaml", target_gpu, runs)
        for run in runs:
            label = run["label"]
            if label in emitted:
                raise RuntimeError(f"duplicate lane-2 label: {label}")
            emitted.add(label)
    if emitted != expected:
        raise RuntimeError(f"lane-2 coverage mismatch: {len(emitted)} != {len(expected)}")
    print(f"wrote {len(GPU_ORDER)} queues covering {len(emitted)} pending runs")


if __name__ == "__main__":
    main()
