#!/usr/bin/env python3
"""Render contact-sheet snapshots for saved Offline RL checkpoints.

For each experiment group, the script selects the highest-scoring eval point
that still has a matching ``params_<step>.pkl`` file, restores that agent, and
renders one deterministic evaluation rollout.  Outputs are self-contained:
PNG contact sheets plus a JSON manifest that records source checkpoints,
scores, and any render failures.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


# Must precede the imports below: env_utils configures Gymnasium/MuJoCo imports.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
os.environ.setdefault("OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN", "0")

import jax
import numpy as np
import ogbench
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
OFFLINE_ROOT = ROOT / "offline_o2o"
if str(OFFLINE_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFLINE_ROOT))

from agents import agents  # noqa: E402
from envs import d4rl_utils  # noqa: E402
from envs.env_utils import FrameStackWrapper  # noqa: E402
from utils.flax_utils import restore_agent  # noqa: E402


PARAM_RE = re.compile(r"params_(\d+)\.pkl$")
SEED_RE = re.compile(r"^sd(\d+)_")
METRIC_PRIORITY = ("evaluation/success", "evaluation/episode.normalized_return")


@dataclass(frozen=True)
class Candidate:
    group: str
    run_dir: str
    checkpoint: str
    seed: int
    step: int
    metric: str
    score: float
    env_name: str
    offline_task: str | None
    sparse: bool


def parse_seed(path: Path) -> int:
    match = SEED_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected run directory name: {path.name}")
    return int(match.group(1))


def parse_step(path: Path) -> int:
    match = PARAM_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected checkpoint name: {path.name}")
    return int(match.group(1))


def metric_from_header(fieldnames: list[str] | None) -> str | None:
    fields = set(fieldnames or [])
    return next((metric for metric in METRIC_PRIORITY if metric in fields), None)


def latest_run_dirs(group_dir: Path) -> list[Path]:
    by_seed: dict[int, list[Path]] = {}
    for child in group_dir.iterdir():
        if not child.is_dir() or not (child / "eval.csv").exists():
            continue
        match = SEED_RE.match(child.name)
        if match is None:
            continue
        by_seed.setdefault(int(match.group(1)), []).append(child)
    return [sorted(paths)[-1] for _, paths in sorted(by_seed.items())]


def select_candidate(group_dir: Path) -> Candidate:
    best: Candidate | None = None
    for run_dir in latest_run_dirs(group_dir):
        flags_path = run_dir / "flags.json"
        if not flags_path.exists():
            continue
        flags = json.loads(flags_path.read_text())
        available = {
            parse_step(path): path
            for path in run_dir.glob("params_*.pkl")
            if PARAM_RE.match(path.name)
        }
        if not available:
            continue
        with (run_dir / "eval.csv").open(newline="") as handle:
            reader = csv.DictReader(handle)
            metric = metric_from_header(reader.fieldnames)
            if metric is None:
                continue
            for row in reader:
                try:
                    step = int(float(row["step"]))
                    score = float(row[metric])
                except (KeyError, TypeError, ValueError):
                    continue
                # OGBench logs success as a fraction, while D4RL normalized
                # return is already in the conventional percentage scale.
                if metric == "evaluation/success":
                    score *= 100.0
                checkpoint = available.get(step)
                if checkpoint is None or not np.isfinite(score):
                    continue
                candidate = Candidate(
                    group=group_dir.name,
                    run_dir=str(run_dir.resolve()),
                    checkpoint=str(checkpoint.resolve()),
                    seed=parse_seed(run_dir),
                    step=step,
                    metric=metric,
                    score=score,
                    env_name=str(flags["env_name"]),
                    offline_task=flags.get("offline_task"),
                    sparse=bool(flags.get("sparse", False)),
                )
                # Stable tie-break: later checkpoint, then lower seed ID.
                if best is None or (candidate.score, candidate.step, -candidate.seed) > (
                    best.score,
                    best.step,
                    -best.seed,
                ):
                    best = candidate
    if best is None:
        raise RuntimeError(f"No evaluable saved checkpoint found in {group_dir}")
    return best


def make_eval_env(flags: dict[str, Any]):
    env_name = str(flags["env_name"])
    if "singletask" in env_name:
        env = ogbench.make_env_and_datasets(env_name, env_only=True)
    else:
        # d4rl_utils handles the Gym v21 wrapper expected by D4RL.
        env = d4rl_utils.make_env(env_name)
    frame_stack = flags.get("frame_stack")
    if frame_stack is not None:
        env = FrameStackWrapper(env, int(frame_stack))
    return env


def restore(flags: dict[str, Any], checkpoint: Path, env):
    observation, _ = env.reset(seed=int(flags.get("seed", 0)))
    observation = np.asarray(observation)
    actions = np.zeros((1, int(np.prod(env.action_space.shape))), dtype=np.float32)
    agent_config = copy.deepcopy(flags["agent"])
    agent_class = agents[agent_config["agent_name"]]
    agent = agent_class.create(
        int(flags.get("seed", 0)),
        observation[None, ...],
        actions,
        agent_config,
    )
    return restore_agent(agent, str(checkpoint), None)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise RuntimeError(f"Renderer returned an invalid frame with shape {frame.shape}")
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.shape[0] <= 2 or frame.shape[1] <= 2:
        raise RuntimeError("MuJoCo renderer returned a fallback/blank frame")
    return frame


def render_env(env) -> np.ndarray:
    # GymV21Environment (used for D4RL) is a Gymnasium compatibility wrapper
    # whose public render() returns None. Its wrapped legacy Gym env still
    # exposes the rgb_array rendering API.
    legacy_env = getattr(env.unwrapped, "gym_env", None)
    if legacy_env is not None:
        return legacy_env.render(mode="rgb_array")
    return env.render()


def rollout_frames(agent, env, seed: int, max_steps: int, frame_count: int) -> tuple[list[tuple[int, np.ndarray]], int]:
    observation, _ = env.reset(seed=seed)
    captures: list[tuple[int, np.ndarray]] = []
    capture_every = max(1, max_steps // max(1, frame_count - 1))
    rng = jax.random.PRNGKey(seed)
    length = 0
    done = False
    while not done and length < max_steps:
        if length == 0 or length % capture_every == 0:
            captures.append((length, normalize_frame(render_env(env))))
        rng, action_rng = jax.random.split(rng)
        action = agent.sample_actions(observations=observation, seed=action_rng, temperature=0)
        action = np.clip(np.asarray(action), -1.0, 1.0)
        observation, _, terminated, truncated, _ = env.step(action)
        length += 1
        done = bool(terminated or truncated)
    if not captures or captures[-1][0] != length:
        captures.append((length, normalize_frame(render_env(env))))
    if len(captures) > frame_count:
        indices = np.linspace(0, len(captures) - 1, frame_count, dtype=int)
        captures = [captures[index] for index in indices]
    return captures, length


def draw_contact_sheet(candidate: Candidate, captures: list[tuple[int, np.ndarray]], length: int, out_path: Path) -> None:
    columns = 3
    cell_width, cell_height = 360, 270
    label_height, header_height = 24, 72
    rows = int(np.ceil(len(captures) / columns))
    sheet = Image.new("RGB", (columns * cell_width, header_height + rows * (cell_height + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    title = f"{candidate.group} | seed {candidate.seed} | step {candidate.step:,}"
    subtitle = f"{candidate.metric.replace('evaluation/', '')}={candidate.score:.3f} | episode length={length}"
    draw.text((10, 10), title, fill="black", font=font)
    draw.text((10, 36), subtitle, fill="black", font=font)
    for index, (step, frame) in enumerate(captures):
        image = Image.fromarray(frame)
        image = ImageOps.contain(image, (cell_width, cell_height), method=Image.Resampling.LANCZOS)
        x = (index % columns) * cell_width + (cell_width - image.width) // 2
        y = header_height + (index // columns) * (cell_height + label_height) + (cell_height - image.height) // 2
        sheet.paste(image, (x, y))
        draw.text((index % columns * cell_width + 8, y + cell_height), f"environment step {step}", fill="black", font=font)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", required=True, help="Experiment group under offline_o2o/exp/fql.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()

    exp_root = ROOT / "offline_o2o" / "exp" / "fql"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for group_name in args.group:
        group_dir = exp_root / group_name
        try:
            candidate = select_candidate(group_dir)
            flags = json.loads((Path(candidate.run_dir) / "flags.json").read_text())
            env = make_eval_env(flags)
            try:
                agent = restore(flags, Path(candidate.checkpoint), env)
                captures, length = rollout_frames(agent, env, candidate.seed, args.max_steps, args.frames)
                filename = f"{candidate.group.lower()}__seed{candidate.seed:03d}__step{candidate.step}.png"
                draw_contact_sheet(candidate, captures, length, args.output_dir / filename)
                row = asdict(candidate) | {"snapshot": filename, "episode_length": length, "status": "rendered"}
                print(f"rendered {group_name}: {filename}", flush=True)
            finally:
                env.close()
        except Exception as exc:  # Keep the batch useful if an individual renderer is unavailable.
            row = {"group": group_name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"failed {group_name}: {row['error']}", flush=True)
        manifest.append(row)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
