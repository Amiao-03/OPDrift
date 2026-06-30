#!/usr/bin/env python3
"""Run cube-double O2O YAML configs sequentially on one GPU."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from launch_antmaze_yaml_queue import load_queue


def resolve_config(queue_path: Path, config_name: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    candidates = [
        queue_path.parent / config_name,
        root / config_name,
        root / "configs" / "cube_double_o2o" / config_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(config_name)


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
    env.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")

    for idx, run in enumerate(queue["runs"], start=1):
        config_path = resolve_config(queue_path, str(run["config"]))
        seed = int(run.get("seed", 0))
        label = str(run.get("label", f"run{idx:02d}"))
        cmd = [
            sys.executable,
            str(root / "scripts" / "launch_cube_double_yaml.py"),
            str(config_path),
            "--seed",
            str(seed),
        ]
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
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
