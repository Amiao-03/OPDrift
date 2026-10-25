"""Smoke test for the registered OGBench OfflineTask.

This loads the target OGBench dataset and verifies the FQL task defaults.  It
does not train, so it is suitable as a quick environment/data sanity check.
"""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'offline_o2o'))

from agents.fql import get_config as get_fql_config
from envs.env_utils import make_env_and_datasets
from tasks import get_offline_task


TASK_NAME = 'ogbench-antmaze-large-navigate-task1'
GIANT_TASK_NAME = 'ogbench-antmaze-giant-navigate-task1'
HUMANOID_TASK_NAME = 'ogbench-humanoidmaze-medium-navigate-task1'
PUZZLE_TASK_NAME = 'ogbench-puzzle-4x4-100m-sparse-play-task1'


task = get_offline_task(TASK_NAME)
assert task.env_name == 'antmaze-large-navigate-singletask-task1-v0'

cfg = get_fql_config()
for key, value in task.overrides_for(cfg['agent_name']).items():
    cfg[key] = value
assert cfg['q_agg'] == 'min'
assert cfg['alpha'] == 10.0
assert cfg['discount'] == 0.99

giant_task = get_offline_task(GIANT_TASK_NAME)
assert giant_task.env_name == 'antmaze-giant-navigate-singletask-task1-v0'
giant_cfg = get_fql_config()
for key, value in giant_task.overrides_for(giant_cfg['agent_name']).items():
    giant_cfg[key] = value
assert giant_cfg['q_agg'] == 'min'
assert giant_cfg['alpha'] == 10.0
assert giant_cfg['discount'] == 0.995

humanoid_task = get_offline_task(HUMANOID_TASK_NAME)
assert humanoid_task.env_name == 'humanoidmaze-medium-navigate-singletask-task1-v0'
humanoid_cfg = get_fql_config()
for key, value in humanoid_task.overrides_for(humanoid_cfg['agent_name']).items():
    humanoid_cfg[key] = value
assert humanoid_cfg['alpha'] == 30.0
assert humanoid_cfg['discount'] == 0.995

puzzle_task = get_offline_task(PUZZLE_TASK_NAME)
assert puzzle_task.env_name == 'puzzle-4x4-play-singletask-task1-v0'
assert puzzle_task.flag_overrides['ogbench_dataset_dir'].endswith('puzzle-4x4-play-100m-v0')
assert puzzle_task.flag_overrides['dataset_replace_interval'] == 1000
assert puzzle_task.flag_overrides['sparse'] is True
puzzle_cfg = get_fql_config()
for key, value in puzzle_task.overrides_for(puzzle_cfg['agent_name']).items():
    puzzle_cfg[key] = value
assert puzzle_cfg['alpha'] == 1.0

env, eval_env, train_dataset, val_dataset = make_env_and_datasets(task.env_name)
ob, _ = env.reset()
eval_ob, _ = eval_env.reset()

for dataset_name, dataset in [('train', train_dataset), ('val', val_dataset)]:
    for key in ('observations', 'actions', 'rewards', 'masks', 'terminals', 'next_observations'):
        assert key in dataset, f'{dataset_name}: missing {key}'
    assert len(dataset['observations']) == len(dataset['actions'])
    assert np.isfinite(dataset['observations'][:16]).all()
    assert np.isfinite(dataset['actions'][:16]).all()

print(
    f'{TASK_NAME}: env={task.env_name} '
    f'obs_shape={ob.shape} eval_obs_shape={eval_ob.shape} '
    f'train={len(train_dataset["observations"])} val={len(val_dataset["observations"])} '
    f'action_dim={train_dataset["actions"].shape[-1]} fql_alpha={cfg["alpha"]} '
    f'discount={cfg["discount"]} q_agg={cfg["q_agg"]}'
)
