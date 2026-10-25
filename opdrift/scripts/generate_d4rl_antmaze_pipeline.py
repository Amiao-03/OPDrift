#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'configs' / 'd4rl_antmaze'
EXP_ROOT = ROOT / 'offline_o2o' / 'exp' / 'fql'

TASKS = (
    ('umaze', 'antmaze-umaze-v2', 10.0, 98.0, 96.0),
    ('umaze_diverse', 'antmaze-umaze-diverse-v2', 10.0, 89.0, 89.0),
    ('medium_play', 'antmaze-medium-play-v2', 10.0, 90.0, 78.0),
    ('medium_diverse', 'antmaze-medium-diverse-v2', 10.0, 85.0, 71.0),
    ('large_play', 'antmaze-large-play-v2', 3.0, 84.0, 84.0),
    ('large_diverse', 'antmaze-large-diverse-v2', 3.0, 83.0, 83.0),
)

VARIANTS = (
    ('fqlstyle', 'opdrift-fqlstyle', 'base'),
    ('hybrid50', 'opdrift-hybrid-driftbc-n01-d10', 'hybrid50'),
    ('support100', 'opdrift-hybrid-driftbc-n01-d10', 'support100'),
    ('qnorm50', 'opdrift-hybrid-driftbc-n01-d10', 'qnorm50'),
)

REFINE_VARIANTS = (
    ('late150', 'opdrift-hybrid-driftbc-n01-d10', 'late150'),
    ('support50', 'opdrift-hybrid-driftbc-n01-d10', 'support50'),
    ('opdstrong100', 'opdrift-hybrid-driftbc-n01-d10', 'opdstrong100'),
    ('opdstrong200', 'opdrift-hybrid-driftbc-n01-d10', 'opdstrong200'),
)

GPU_SLOTS = ('0a', '1a', '2a', '3a', '5a', '0b', '1b', '2b', '3b', '5b')


def overrides(kind: str, alpha: float) -> dict[str, object]:
    common = {
        'agent.q_agg': 'mean',
        'agent.actor_q_agg': 'mean',
        'agent.target_action_source': 'actor',
        'agent.eval_action_source': 'actor',
        'agent.eval_num_samples': 1,
        'agent.selection_q_agg': 'mean',
    }
    if kind == 'base':
        return {
            **common,
            'agent.behavior_distill_coef': alpha,
            'agent.q_coef': 1.0,
            'agent.q_start_steps': 0,
            'agent.normalize_q_loss': False,
        }
    if kind == 'hybrid50':
        return {
            **common,
            'agent.opd_neg_weight': 0.01,
            'agent.behavior_distill_coef': alpha,
            'agent.behavior_drift_coef': 0.1,
            'agent.drift_coef': 0.05,
            'agent.q_coef': 1.0,
            'agent.q_start_steps': 50_000,
            'agent.refine_start_steps': 50_000,
            'agent.normalize_q_loss': False,
        }
    if kind == 'support100':
        return {
            **common,
            'agent.opd_neg_weight': 0.01,
            'agent.behavior_distill_coef': alpha * 3.0,
            'agent.behavior_drift_coef': 0.15,
            'agent.drift_coef': 0.05,
            'agent.q_coef': 0.5,
            'agent.q_start_steps': 100_000,
            'agent.refine_start_steps': 100_000,
            'agent.normalize_q_loss': False,
        }
    if kind == 'qnorm50':
        return {
            **common,
            'agent.opd_neg_weight': 0.01,
            'agent.behavior_distill_coef': alpha,
            'agent.behavior_drift_coef': 0.1,
            'agent.drift_coef': 0.05,
            'agent.q_coef': 0.1,
            'agent.q_start_steps': 50_000,
            'agent.refine_start_steps': 50_000,
            'agent.normalize_q_loss': True,
        }
    if kind == 'late150':
        return {
            **common,
            'agent.opd_neg_weight': 0.01,
            'agent.behavior_distill_coef': alpha,
            'agent.behavior_drift_coef': 0.1,
            'agent.drift_coef': 0.05,
            'agent.q_coef': 1.0,
            'agent.q_start_steps': 150_000,
            'agent.refine_start_steps': 150_000,
            'agent.normalize_q_loss': False,
        }
    if kind == 'support50':
        return {
            **common,
            'agent.opd_neg_weight': 0.01,
            'agent.behavior_distill_coef': alpha * 3.0,
            'agent.behavior_drift_coef': 0.15,
            'agent.drift_coef': 0.05,
            'agent.q_coef': 1.0,
            'agent.q_start_steps': 50_000,
            'agent.refine_start_steps': 50_000,
            'agent.normalize_q_loss': False,
        }
    if kind == 'opdstrong100':
        return {
            **common,
            'agent.opd_neg_weight': 0.03,
            'agent.behavior_distill_coef': alpha,
            'agent.behavior_drift_coef': 0.1,
            'agent.drift_coef': 0.1,
            'agent.q_coef': 1.0,
            'agent.q_start_steps': 100_000,
            'agent.refine_start_steps': 100_000,
            'agent.normalize_q_loss': False,
        }
    if kind == 'opdstrong200':
        return {
            **common,
            'agent.opd_neg_weight': 0.03,
            'agent.behavior_distill_coef': alpha,
            'agent.behavior_drift_coef': 0.1,
            'agent.drift_coef': 0.1,
            'agent.q_coef': 1.0,
            'agent.q_start_steps': 200_000,
            'agent.refine_start_steps': 200_000,
            'agent.normalize_q_loss': False,
        }
    raise ValueError(kind)


def dump_config(path: Path, *, slug: str, env_name: str, variant: str, mode: str, values: dict[str, object], run_group: str) -> None:
    lines = [
        f'name: d4rl_{slug}_{variant}_seed0_500k',
        f'mode: {mode}',
        f'offline_task: d4rl-{env_name}',
        'default_seed: 0',
        f'run_group: {run_group}',
        'offline_steps: 500000',
        'eval_interval: 100000',
        'eval_episodes: 50',
        'log_interval: 5000',
        'save_interval: 100000',
        'selection_metric: evaluation/episode.normalized_return',
        'selection_policy: final_500k_epoch_fql_aligned',
        'agent_overrides:',
    ]
    for key, value in values.items():
        if isinstance(value, bool):
            rendered = 'true' if value else 'false'
        else:
            rendered = str(value)
        lines.append(f'  {key}: {rendered}')
    path.write_text('\n'.join(lines) + '\n')


def generate_tuning() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    queues = {slot: [] for slot in GPU_SLOTS}
    manifest = []
    run_index = 0
    for slug, env_name, alpha, best_reported, fql_score in TASKS:
        for variant, mode, kind in VARIANTS:
            run_group = f'D4RL_AM_{slug.upper()}_{variant.upper()}_S0_500K'
            filename = f'{slug}_{variant}_seed0_500k.yaml'
            config_path = CONFIG_DIR / filename
            dump_config(
                config_path,
                slug=slug,
                env_name=env_name,
                variant=variant,
                mode=mode,
                values=overrides(kind, alpha),
                run_group=run_group,
            )
            slot = GPU_SLOTS[run_index % len(GPU_SLOTS)]
            queues[slot].append((f'{slug}_{variant}', filename, 0))
            manifest.append({
                'slug': slug,
                'env_name': env_name,
                'variant': variant,
                'config': filename,
                'run_group': run_group,
                'best_reported_baseline': best_reported,
                'fql_score': fql_score,
            })
            run_index += 1

    for slot, runs in queues.items():
        path = CONFIG_DIR / f'queue_tune_gpu{slot}.yaml'
        lines = [f'name: d4rl_antmaze_tune_gpu{slot}', 'runs:']
        for label, config, seed in runs:
            lines.extend((f'  - label: {label}', f'    config: {config}', f'    seed: {seed}'))
        path.write_text('\n'.join(lines) + '\n')

    (CONFIG_DIR / 'tuning_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with (CONFIG_DIR / 'baselines.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('env_name', 'best_reported_baseline', 'fql_score'))
        for _, env_name, _, best_reported, fql_score in TASKS:
            writer.writerow((env_name, best_reported, fql_score))


def generate_refinement() -> None:
    initial_manifest = json.loads((CONFIG_DIR / 'tuning_manifest.json').read_text())
    queues = {slot: [] for slot in GPU_SLOTS}
    manifest = []
    run_index = 0
    for slug, env_name, alpha, best_reported, fql_score in TASKS:
        initial_entries = [entry for entry in initial_manifest if entry['slug'] == slug]
        scores = [
            result[0]
            for entry in initial_entries
            if (result := final_score(entry['run_group'])) is not None
        ]
        if not scores:
            raise RuntimeError(f'No complete initial tuning result for {env_name}')
        initial_best = max(scores)
        if initial_best >= 0.95 * best_reported:
            continue
        for variant, mode, kind in REFINE_VARIANTS:
            run_group = f'D4RL_AM_{slug.upper()}_REFINE_{variant.upper()}_S0_500K'
            filename = f'{slug}_refine_{variant}_seed0_500k.yaml'
            dump_config(
                CONFIG_DIR / filename,
                slug=slug,
                env_name=env_name,
                variant=f'refine_{variant}',
                mode=mode,
                values=overrides(kind, alpha),
                run_group=run_group,
            )
            slot = GPU_SLOTS[run_index % len(GPU_SLOTS)]
            queues[slot].append((f'{slug}_refine_{variant}', filename, 0))
            manifest.append({
                'slug': slug,
                'env_name': env_name,
                'variant': f'refine_{variant}',
                'config': filename,
                'run_group': run_group,
                'best_reported_baseline': best_reported,
                'fql_score': fql_score,
                'initial_best': initial_best,
            })
            run_index += 1

    for old_path in CONFIG_DIR.glob('queue_refine_gpu*.yaml'):
        old_path.unlink()
    for slot, runs in queues.items():
        if not runs:
            continue
        path = CONFIG_DIR / f'queue_refine_gpu{slot}.yaml'
        lines = [f'name: d4rl_antmaze_refine_gpu{slot}', 'runs:']
        for label, config, seed in runs:
            lines.extend((f'  - label: {label}', f'    config: {config}', f'    seed: {seed}'))
        path.write_text('\n'.join(lines) + '\n')
    (CONFIG_DIR / 'refinement_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(len(manifest))


def final_score(run_group: str) -> tuple[float, Path] | None:
    candidates = sorted((EXP_ROOT / run_group).glob('sd000_*/eval.csv'))
    best = None
    for path in candidates:
        with path.open(newline='') as file:
            rows = list(csv.DictReader(file))
        if not rows:
            continue
        exact = [row for row in rows if int(float(row['step'])) == 500_000]
        row = exact[-1] if exact else max(rows, key=lambda item: int(float(item['step'])))
        if int(float(row['step'])) < 500_000:
            continue
        if 'evaluation/episode.normalized_return' in row and row['evaluation/episode.normalized_return']:
            score = float(row['evaluation/episode.normalized_return'])
        elif 'evaluation/success' in row and row['evaluation/success']:
            score = 100.0 * float(row['evaluation/success'])
        else:
            continue
        if best is None or score > best[0]:
            best = (score, path)
    return best


def prepare_final() -> None:
    manifest = json.loads((CONFIG_DIR / 'tuning_manifest.json').read_text())
    refinement_path = CONFIG_DIR / 'refinement_manifest.json'
    if refinement_path.exists():
        manifest.extend(json.loads(refinement_path.read_text()))
    winners = []
    queues = {slot: [] for slot in GPU_SLOTS}
    queue_index = 0
    for slug, env_name, _, best_reported, fql_score in TASKS:
        entries = [entry for entry in manifest if entry['slug'] == slug]
        scored = []
        for entry in entries:
            result = final_score(entry['run_group'])
            if result is not None:
                scored.append((result[0], entry, result[1]))
        if not scored:
            raise RuntimeError(f'No complete 500K tuning result for {env_name}')
        score, winner, eval_path = max(scored, key=lambda item: item[0])
        source = CONFIG_DIR / winner['config']
        final_name = f'{slug}_final_8seed_500k.yaml'
        final_path = CONFIG_DIR / final_name
        run_group = f'D4RL_AM_{slug.upper()}_FINAL_8SEED_500K'
        text = source.read_text()
        text = text.replace(f"run_group: {winner['run_group']}", f'run_group: {run_group}')
        text = text.replace('name: d4rl_', 'name: d4rl_final_', 1)
        final_path.write_text(text)
        winners.append({
            'slug': slug,
            'env_name': env_name,
            'winner_variant': winner['variant'],
            'seed0_final_score': score,
            'best_reported_baseline': best_reported,
            'fql_score': fql_score,
            'source_eval': str(eval_path),
            'final_config': final_name,
            'final_run_group': run_group,
        })
        for seed in range(8):
            slot = GPU_SLOTS[queue_index % len(GPU_SLOTS)]
            queues[slot].append((f'{slug}_s{seed:02d}', final_name, seed))
            queue_index += 1

    for slot, runs in queues.items():
        path = CONFIG_DIR / f'queue_final_gpu{slot}.yaml'
        lines = [f'name: d4rl_antmaze_final_gpu{slot}', 'runs:']
        for label, config, seed in runs:
            lines.extend((f'  - label: {label}', f'    config: {config}', f'    seed: {seed}'))
        path.write_text('\n'.join(lines) + '\n')
    (CONFIG_DIR / 'winner_manifest.json').write_text(json.dumps(winners, indent=2) + '\n')


def summarize_final() -> None:
    winners = json.loads((CONFIG_DIR / 'winner_manifest.json').read_text())
    print('env\tseeds\tmean\tstd\tbaseline\tfql')
    for winner in winners:
        scores = []
        for seed in range(8):
            candidates = sorted((EXP_ROOT / winner['final_run_group']).glob(f'sd{seed:03d}_*/eval.csv'))
            values = []
            for path in candidates:
                with path.open(newline='') as file:
                    rows = list(csv.DictReader(file))
                exact = [row for row in rows if int(float(row['step'])) == 500_000]
                if not exact:
                    continue
                row = exact[-1]
                if row.get('evaluation/episode.normalized_return'):
                    values.append(float(row['evaluation/episode.normalized_return']))
                elif row.get('evaluation/success'):
                    values.append(100.0 * float(row['evaluation/success']))
            if values:
                scores.append(values[-1])
        if scores:
            mean = sum(scores) / len(scores)
            variance = sum((value - mean) ** 2 for value in scores) / len(scores)
            print(
                f"{winner['env_name']}\t{len(scores)}/8\t{mean:.3f}\t{variance ** 0.5:.3f}\t"
                f"{winner['best_reported_baseline']:.1f}\t{winner['fql_score']:.1f}"
            )
        else:
            print(f"{winner['env_name']}\t0/8\tNA\tNA\t{winner['best_reported_baseline']:.1f}\t{winner['fql_score']:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'action',
        choices=('generate-tuning', 'generate-refinement', 'prepare-final', 'summarize-final'),
    )
    args = parser.parse_args()
    if args.action == 'generate-tuning':
        generate_tuning()
    elif args.action == 'generate-refinement':
        generate_refinement()
    elif args.action == 'prepare-final':
        prepare_final()
    else:
        summarize_final()


if __name__ == '__main__':
    main()
