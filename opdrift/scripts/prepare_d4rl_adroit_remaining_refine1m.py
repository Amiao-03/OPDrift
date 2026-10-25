#!/usr/bin/env python3
"""Extend only improving seed-zero Door candidates to one million steps."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "d4rl_adroit_remaining"
EXP_ROOT = ROOT / "offline_o2o" / "exp" / "fql"
GPUS = ("3", "5", "7", "8", "9")
METRIC = "evaluation/episode.normalized_return"
SELECTION_STEP = 500_000
PREVIOUS_STEP = 400_000
MIN_LAST_INTERVAL_GAIN = 3.0


def score_at_step(group: str, step: int) -> float | None:
    paths = sorted((EXP_ROOT / group).glob("sd000_*/eval.csv"))
    if len(paths) != 1:
        return None
    with paths[0].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = [float(row[METRIC]) for row in rows if int(float(row["step"])) == step]
    return values[-1] if values else None


def observed_refinement_decay(task: str, variant: str, score_500k: float) -> bool:
    group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_REFINE1M_S0"
    paths = sorted((EXP_ROOT / group).glob("sd000_*/eval.csv"))
    if len(paths) != 1:
        return False
    with paths[0].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    later_scores = [float(row[METRIC]) for row in rows if int(float(row["step"])) > 500_000]
    return bool(later_scores) and later_scores[-1] < score_500k


def rewrite_config(source: Path, destination: Path, name: str, run_group: str, restore_path: Path) -> None:
    replacements = {
        "name": name,
        "run_group": run_group,
        "offline_steps": "1000000",
        "selection_epoch": "1000000",
        "selection_policy": "fixed_opdrift_dbp_seed0_top2_extension_to_1m",
    }
    retained = []
    for line in source.read_text().splitlines():
        key = line.split(":", 1)[0].strip()
        if key in {"restore_path", "restore_epoch", "start_step"}:
            continue
        if key in replacements:
            retained.append(f"{key}: {replacements[key]}")
        else:
            retained.append(line)
    retained.extend((
        "  agent.num_student: 32",
        "  agent.target_num_samples: 32",
        "  agent.eval_num_samples: 32",
        f"restore_path: {restore_path}",
        "restore_epoch: 500000",
        "start_step: 500000",
    ))
    destination.write_text("\n".join(retained) + "\n")


def main() -> None:
    with (ROOT / "run_logs" / "d4rl_adroit_door_seed0_tuning.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if not row["score_500k"]:
            raise RuntimeError(f"Missing 500K score for {row['task']} {row['variant']}")
        grouped[row["task"]].append(row)
    if len(grouped) != 3:
        raise RuntimeError(f"Expected three Door tasks, found {sorted(grouped)}")

    for path in CONFIG_DIR.glob("*_refine1m_s0.yaml"):
        path.unlink()
    for path in CONFIG_DIR.glob("queue_refine1m_gpu*.yaml"):
        path.unlink()
    selected = []
    queues = {gpu: [] for gpu in GPUS}
    decision_rows = []
    index = 0
    for task, candidates in sorted(grouped.items()):
        scored = []
        for candidate in candidates:
            score_400k = score_at_step(candidate["run_group"], PREVIOUS_STEP)
            score_500k = float(candidate["score_500k"])
            gain = None if score_400k is None else score_500k - score_400k
            scored.append((score_500k + max(0.0, gain or 0.0), candidate, score_400k, score_500k, gain))
        ranked = sorted(scored, key=lambda item: item[0], reverse=True)
        for rank, (priority, candidate, score_400k, score_500k, last_interval_gain) in enumerate(ranked[:2], start=1):
            extend = last_interval_gain is not None and last_interval_gain >= MIN_LAST_INTERVAL_GAIN
            observed_decay = observed_refinement_decay(task, candidate["variant"], score_500k)
            if observed_decay:
                extend = False
            decision_rows.append((
                task, candidate["variant"], rank, score_400k, score_500k,
                last_interval_gain, priority,
                "stop_after_observed_refinement_decay" if observed_decay else ("extend" if extend else "stop_at_500k"),
            ))
            if not extend:
                continue
            source_group = candidate["run_group"]
            restore_dirs = sorted((EXP_ROOT / source_group).glob("sd000_*"))
            if len(restore_dirs) != 1 or not (restore_dirs[0] / "params_500000.pkl").exists():
                raise RuntimeError(f"Missing 500K checkpoint for {source_group}")
            variant = candidate["variant"]
            config_name = f"{task}_{variant}_refine1m_s0.yaml"
            run_group = f"D4RL_ADROIT_{task.upper()}_{variant.upper()}_REFINE1M_S0"
            rewrite_config(
                CONFIG_DIR / candidate["config"],
                CONFIG_DIR / config_name,
                f"d4rl_adroit_{task}_{variant}_refine1m_seed0",
                run_group,
                restore_dirs[0],
            )
            gpu = GPUS[index % len(GPUS)]
            queues[gpu].append((f"{task}_{variant}_r{rank}_s0", config_name, 0))
            selected.append({
                "task": task,
                "env_name": candidate["env_name"],
                "variant": variant,
                "rank_at_500k": rank,
                "score_500k": candidate["score_500k"],
                "source_config": candidate["config"],
                "source_run_group": source_group,
                "restore_path": str(restore_dirs[0]),
                "config": config_name,
                "run_group": run_group,
            })
            index += 1
    for gpu, runs in queues.items():
        lines = [f"name: d4rl_adroit_remaining_refine1m_gpu{gpu}", "runs:"]
        for label, config, seed in runs:
            lines.extend((f"  - label: {label}", f"    config: {config}", f"    seed: {seed}"))
        (CONFIG_DIR / f"queue_refine1m_gpu{gpu}.yaml").write_text("\n".join(lines) + "\n")
    (CONFIG_DIR / "refine1m_manifest.json").write_text(json.dumps(selected, indent=2) + "\n")
    decision_output = ROOT / "run_logs" / "d4rl_adroit_door_extension_decisions.tsv"
    with decision_output.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow((
                "task", "variant", "rank_at_500k", "score_400k", "score_500k",
            "gain_400k_to_500k", "extension_priority", "decision",
        ))
        for row in decision_rows:
            writer.writerow((
                row[0], row[1], row[2],
                "" if row[3] is None else f"{row[3]:.3f}", f"{row[4]:.3f}",
                "" if row[5] is None else f"{row[5]:.3f}", f"{row[6]:.3f}", row[7],
            ))
    print(CONFIG_DIR / "refine1m_manifest.json")
    print(f"{decision_output}\textended={len(selected)}\tthreshold={MIN_LAST_INTERVAL_GAIN:.1f}")


if __name__ == "__main__":
    main()
