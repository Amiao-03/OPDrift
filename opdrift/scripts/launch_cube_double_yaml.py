#!/usr/bin/env python3
"""Launch a cube-double O2O experiment from a small YAML config.

The parser intentionally reuses the tiny YAML subset from
scripts/launch_antmaze_yaml.py, so the fql environment does not need PyYAML.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from launch_antmaze_yaml import add_flag, load_simple_yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args()

    cfg = load_simple_yaml(ns.config)
    seed = ns.seed if ns.seed is not None else int(cfg.get("seed", cfg.get("default_seed", 0)))
    mode = cfg.get("mode", "opdrift-dbp")

    root = Path(__file__).resolve().parents[1]
    cmd = ["bash", str(root / "scripts" / "run_cube_double_o2o_worker.sh"), mode, str(seed)]

    for key in (
        "offline_steps",
        "online_steps",
        "buffer_size",
        "balanced_sampling",
        "eval_interval",
        "eval_episodes",
        "log_interval",
        "save_interval",
        "run_group",
    ):
        add_flag(cmd, key, cfg.get(key))

    for key, value in cfg.get("flags", {}).items():
        add_flag(cmd, key, value)

    for key, value in cfg.get("agent_overrides", {}).items():
        add_flag(cmd, key, value)

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")

    print(" ".join(cmd))
    if ns.dry_run:
        return 0
    completed = subprocess.run(cmd, cwd=root, env=env, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
