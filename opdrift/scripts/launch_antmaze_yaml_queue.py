#!/usr/bin/env python3
"""Run AntMaze YAML configs sequentially on a single GPU.

The queue file intentionally uses a tiny YAML subset:

name: queue_name
runs:
  - label: main_seed2
    config: driftbc_n01_d10_bd015_1p5m.yaml
    seed: 2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from launch_antmaze_yaml import add_flag, load_simple_yaml


def _parse_value(value: str):
    value = value.strip()
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    try:
        return int(value)
    except ValueError:
        return value.strip("\"'")


def load_queue(path: Path) -> dict:
    queue: dict = {"runs": []}
    current: dict | None = None
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped == "runs:":
            continue
        if stripped.startswith("- "):
            current = {}
            queue["runs"].append(current)
            stripped = stripped[2:].strip()
            if not stripped:
                continue
        target = current if current is not None and raw_line.startswith(" ") else queue
        if ":" not in stripped:
            raise ValueError(f"Unsupported queue line in {path}: {raw_line}")
        key, value = stripped.split(":", 1)
        target[key.strip()] = _parse_value(value)
    return queue


def resolve_config(queue_path: Path, config_name: str) -> Path:
    candidates = [
        queue_path.parent / config_name,
        Path(__file__).resolve().parents[1] / config_name,
        Path(__file__).resolve().parents[1] / "configs" / "antmaze_task1" / config_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(config_name)


def command_from_config(config_path: Path, seed: int) -> list[str]:
    cfg = load_simple_yaml(config_path)
    root = Path(__file__).resolve().parents[1]
    cmd = ["bash", str(root / "scripts" / "run_antmaze_full_worker.sh"), cfg["mode"], str(seed)]
    for key in (
        "offline_task",
        "offline_steps",
        "online_steps",
        "buffer_size",
        "balanced_sampling",
        "eval_interval",
        "eval_episodes",
        "log_interval",
        "save_interval",
        "run_group",
        "restore_path",
        "restore_epoch",
        "start_step",
    ):
        add_flag(cmd, key, cfg.get(key))
    for key, value in cfg.get("flags", {}).items():
        add_flag(cmd, key, value)
    for key, value in cfg.get("agent_overrides", {}).items():
        add_flag(cmd, key, value)
    return cmd


def wait_for_pid(pid: int, interval: int) -> None:
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", type=Path)
    parser.add_argument("--wait-pid", type=int, default=None)
    parser.add_argument("--wait-interval", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args()

    queue_path = ns.queue.resolve()
    queue = load_queue(queue_path)
    root = Path(__file__).resolve().parents[1]
    log_root = root / "run_logs" / "queues" / str(queue.get("name", queue_path.stem))
    log_root.mkdir(parents=True, exist_ok=True)

    if ns.wait_pid is not None:
        print(f"[queue] waiting for pid {ns.wait_pid}", flush=True)
        if not ns.dry_run:
            wait_for_pid(ns.wait_pid, ns.wait_interval)

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    had_failure = False
    for idx, run in enumerate(queue["runs"], start=1):
        config_path = resolve_config(queue_path, str(run["config"]))
        seed = int(run.get("seed", 0))
        label = str(run.get("label", f"run{idx:02d}"))
        cmd = command_from_config(config_path, seed)
        print(f"[queue] {idx}/{len(queue['runs'])} {label}: {' '.join(cmd)}", flush=True)
        if ns.dry_run:
            continue
        log_path = log_root / f"{idx:02d}_{label}.log"
        with log_path.open("w") as log_file:
            log_file.write(f"command: {' '.join(cmd)}\n")
            log_file.flush()
            completed = subprocess.run(cmd, cwd=root, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        print(f"[queue] {label} exit={completed.returncode} log={log_path}", flush=True)
        if completed.returncode != 0:
            had_failure = True
    return 1 if had_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
