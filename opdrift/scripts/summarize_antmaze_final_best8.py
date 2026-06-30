#!/usr/bin/env python3
"""Summarize AntMaze final runs by the requested best-8/window-3 rule."""

from __future__ import annotations

import argparse
from pathlib import Path

from summarize_antmaze_large_1p5m import summarize_group


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", help="Run group names under --root.")
    parser.add_argument("--root", type=Path, default=Path("offline_o2o/exp/fql"))
    parser.add_argument("--final-step", type=int, default=1_000_000)
    parser.add_argument("--best-seeds", type=int, default=8)
    args = parser.parse_args()

    status = 0
    for idx, group in enumerate(args.groups):
        if idx:
            print()
        status |= summarize_group(args.root, group, args.final_step, args.best_seeds)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
