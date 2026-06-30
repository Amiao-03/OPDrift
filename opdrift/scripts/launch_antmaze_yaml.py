#!/usr/bin/env python3
"""Launch an AntMaze experiment from a small YAML config.

This intentionally supports only the simple YAML subset used in
configs/antmaze_task1/*.yaml, so it does not require PyYAML in the fql env.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def _strip_comment(line: str) -> str:
    in_quote = None
    for idx, char in enumerate(line):
        if char in ('"', "'"):
            in_quote = None if in_quote == char else char
        elif char == "#" and in_quote is None:
            return line[:idx]
    return line


def _parse_scalar(value: str):
    value = value.strip()
    if value == "":
        return ""
    if value[0:1] in ('"', "'") and value[-1:] == value[0]:
        return value[1:-1]
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "None"):
        return None
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        if not body:
            return []
        return [_parse_scalar(part.strip()) for part in body.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def load_simple_yaml(path: Path) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]

    for raw_line in path.read_text().splitlines():
        line = _strip_comment(raw_line).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            raise ValueError(f"Unsupported YAML line in {path}: {raw_line}")

        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def add_flag(args: list[str], name: str, value) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        value = "true" if value else "false"
    args.append(f"--{name}={value}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args()

    cfg = load_simple_yaml(ns.config)
    seed = ns.seed if ns.seed is not None else int(cfg.get("seed", cfg.get("default_seed", 0)))
    mode = cfg["mode"]

    root = Path(__file__).resolve().parents[1]
    cmd = ["bash", str(root / "scripts" / "launch_antmaze_full.sh"), mode, str(seed)]

    for key in (
        "offline_task",
        "offline_steps",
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

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    print(" ".join(cmd))
    if ns.dry_run:
        return 0
    completed = subprocess.run(cmd, cwd=root, env=env, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
