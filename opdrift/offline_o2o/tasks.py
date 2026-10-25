"""Offline task presets shared by FQL and OPDrift runs.

The upstream FQL code expresses benchmark tasks as command-line flags.  This
module keeps that interface intact while adding a small named preset layer for
experiments that must be repeated exactly.
"""

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class OfflineTask:
    """A reproducible offline-RL benchmark preset."""

    name: str
    env_name: str
    description: str
    offline_steps: int = 1_000_000
    eval_episodes: int = 50
    flag_overrides: Mapping[str, Any] = field(default_factory=dict)
    agent_overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def overrides_for(self, agent_name):
        """Return config overrides for the selected agent."""
        overrides = dict(self.agent_overrides.get('*', {}))
        overrides.update(self.agent_overrides.get(agent_name, {}))
        return overrides


def _make_antmaze_large_navigate_task(task_id: int) -> OfflineTask:
    return OfflineTask(
        name=f'ogbench-antmaze-large-navigate-task{task_id}',
        env_name=f'antmaze-large-navigate-singletask-task{task_id}-v0',
        description=(
            f'OGBench AntMaze large navigate single-task task{task_id}; '
            'FQL antmaze-large protocol.'
        ),
        agent_overrides={
            '*': {'discount': 0.99, 'q_agg': 'min'},
            'fql': {'alpha': 10.0},
        },
    )


def _make_antmaze_giant_navigate_task(task_id: int) -> OfflineTask:
    return OfflineTask(
        name=f'ogbench-antmaze-giant-navigate-task{task_id}',
        env_name=f'antmaze-giant-navigate-singletask-task{task_id}-v0',
        description=(
            f'OGBench AntMaze giant navigate single-task task{task_id}; '
            'FQL antmaze-giant protocol.'
        ),
        agent_overrides={
            '*': {'discount': 0.995, 'q_agg': 'min'},
            'fql': {'alpha': 10.0},
        },
    )


def _make_humanoidmaze_medium_navigate_task(task_id: int) -> OfflineTask:
    return OfflineTask(
        name=f'ogbench-humanoidmaze-medium-navigate-task{task_id}',
        env_name=f'humanoidmaze-medium-navigate-singletask-task{task_id}-v0',
        description=(
            f'OGBench HumanoidMaze medium navigate single-task task{task_id}; '
            'FQL humanoidmaze-medium protocol.'
        ),
        agent_overrides={
            '*': {'discount': 0.995},
            'fql': {'alpha': 30.0},
        },
    )


def _make_puzzle_4x4_100m_sparse_play_task(task_id: int) -> OfflineTask:
    return OfflineTask(
        name=f'ogbench-puzzle-4x4-100m-sparse-play-task{task_id}',
        env_name=f'puzzle-4x4-play-singletask-task{task_id}-v0',
        description=(
            f'OGBench puzzle-4x4 play single-task task{task_id} with the '
            'QAM 100M sparse offline dataset protocol.'
        ),
        flag_overrides={
            'ogbench_dataset_dir': '~/.ogbench/data/puzzle-4x4-play-100m-v0',
            'dataset_replace_interval': 1000,
            'sparse': True,
        },
        agent_overrides={
            # QAM tunes FQL to alpha=1 on puzzle-4x4-100M-sparse. Keep that
            # as a reference point, but leave OPDrift tuning to the experiment
            # configs instead of baking in a misleading one-size-fits-all prior.
            'fql': {'alpha': 1.0},
        },
    )


def _make_d4rl_antmaze_task(env_name: str) -> OfflineTask:
    return OfflineTask(
        name=f'd4rl-{env_name}',
        env_name=env_name,
        description=f'D4RL {env_name}; FQL-aligned 500K offline protocol.',
        offline_steps=500_000,
        eval_episodes=50,
        agent_overrides={
            '*': {'discount': 0.99, 'q_agg': 'mean'},
        },
    )


def _make_d4rl_adroit_task(env_name: str) -> OfflineTask:
    return OfflineTask(
        name=f'd4rl-{env_name}',
        env_name=env_name,
        description=f'D4RL Adroit {env_name}; FQL-aligned 500K offline protocol.',
        offline_steps=500_000,
        eval_episodes=50,
        agent_overrides={
            '*': {'discount': 0.99, 'q_agg': 'min'},
        },
    )


ANTMAZE_LARGE_NAVIGATE_TASKS = {
    task_id: _make_antmaze_large_navigate_task(task_id)
    for task_id in range(1, 6)
}
ANTMAZE_LARGE_NAVIGATE_TASK1 = ANTMAZE_LARGE_NAVIGATE_TASKS[1]

ANTMAZE_GIANT_NAVIGATE_TASKS = {
    task_id: _make_antmaze_giant_navigate_task(task_id)
    for task_id in range(1, 6)
}
ANTMAZE_GIANT_NAVIGATE_TASK1 = ANTMAZE_GIANT_NAVIGATE_TASKS[1]

HUMANOIDMAZE_MEDIUM_NAVIGATE_TASKS = {
    task_id: _make_humanoidmaze_medium_navigate_task(task_id)
    for task_id in range(1, 6)
}
HUMANOIDMAZE_MEDIUM_NAVIGATE_TASK1 = HUMANOIDMAZE_MEDIUM_NAVIGATE_TASKS[1]

PUZZLE_4X4_100M_SPARSE_PLAY_TASKS = {
    task_id: _make_puzzle_4x4_100m_sparse_play_task(task_id)
    for task_id in range(1, 6)
}
PUZZLE_4X4_100M_SPARSE_PLAY_TASK4 = PUZZLE_4X4_100M_SPARSE_PLAY_TASKS[4]

D4RL_ANTMAZE_ENV_NAMES = (
    'antmaze-umaze-v2',
    'antmaze-umaze-diverse-v2',
    'antmaze-medium-play-v2',
    'antmaze-medium-diverse-v2',
    'antmaze-large-play-v2',
    'antmaze-large-diverse-v2',
)
D4RL_ANTMAZE_TASKS = {
    env_name: _make_d4rl_antmaze_task(env_name)
    for env_name in D4RL_ANTMAZE_ENV_NAMES
}

D4RL_ADROIT_REFERENCE_ALPHAS = {
    'pen-human-v1': 10_000.0,
    'pen-cloned-v1': 10_000.0,
    'pen-expert-v1': 3_000.0,
    'door-human-v1': 30_000.0,
    'door-cloned-v1': 30_000.0,
    'door-expert-v1': 30_000.0,
    'hammer-human-v1': 30_000.0,
    'hammer-cloned-v1': 10_000.0,
    'hammer-expert-v1': 30_000.0,
    'relocate-human-v1': 10_000.0,
    'relocate-cloned-v1': 30_000.0,
    'relocate-expert-v1': 30_000.0,
}
D4RL_ADROIT_TASKS = {
    env_name: _make_d4rl_adroit_task(env_name)
    for env_name in D4RL_ADROIT_REFERENCE_ALPHAS
}

CUBE_DOUBLE_PLAY_TASK2 = OfflineTask(
    name='ogbench-cube-double-play-task2',
    env_name='cube-double-play-singletask-v0',
    description='OGBench cube-double play single-task default task; equivalent to task2 in FQL README.',
    agent_overrides={
        'fql': {'alpha': 300.0},
        # FQL needs a much stronger BC coefficient on this manipulation task
        # than on AntMaze.  OPDrift-DBP maps that protocol knob to its
        # behavior-prior distillation weight while keeping the OPD/drift terms.
        'opdrift': {'behavior_distill_coef': 300.0},
    },
)


OFFLINE_TASKS = {
    CUBE_DOUBLE_PLAY_TASK2.name: CUBE_DOUBLE_PLAY_TASK2,
    CUBE_DOUBLE_PLAY_TASK2.env_name: CUBE_DOUBLE_PLAY_TASK2,
    'cube-double-play-singletask-task2-v0': CUBE_DOUBLE_PLAY_TASK2,
}

for _task_id, _task in ANTMAZE_LARGE_NAVIGATE_TASKS.items():
    OFFLINE_TASKS[_task.name] = _task
    OFFLINE_TASKS[_task.env_name] = _task

for _task_id, _task in ANTMAZE_GIANT_NAVIGATE_TASKS.items():
    OFFLINE_TASKS[_task.name] = _task
    OFFLINE_TASKS[_task.env_name] = _task

for _task_id, _task in HUMANOIDMAZE_MEDIUM_NAVIGATE_TASKS.items():
    OFFLINE_TASKS[_task.name] = _task
    OFFLINE_TASKS[_task.env_name] = _task

for _task_id, _task in PUZZLE_4X4_100M_SPARSE_PLAY_TASKS.items():
    OFFLINE_TASKS[_task.name] = _task
    OFFLINE_TASKS[_task.env_name] = _task

for _env_name, _task in D4RL_ANTMAZE_TASKS.items():
    OFFLINE_TASKS[_task.name] = _task
    OFFLINE_TASKS[_env_name] = _task

for _env_name, _task in D4RL_ADROIT_TASKS.items():
    OFFLINE_TASKS[_task.name] = _task
    OFFLINE_TASKS[_env_name] = _task

OFFLINE_TASKS['antmaze-large-navigate-singletask-v0'] = ANTMAZE_LARGE_NAVIGATE_TASK1
OFFLINE_TASKS['antmaze-giant-navigate-singletask-v0'] = ANTMAZE_GIANT_NAVIGATE_TASK1
OFFLINE_TASKS['humanoidmaze-medium-navigate-singletask-v0'] = HUMANOIDMAZE_MEDIUM_NAVIGATE_TASK1
OFFLINE_TASKS['puzzle-4x4-play-100M-sparse-singletask-v0'] = PUZZLE_4X4_100M_SPARSE_PLAY_TASK4


def list_offline_tasks():
    """Return canonical task names."""
    return sorted({task.name for task in OFFLINE_TASKS.values()})


def get_offline_task(name):
    """Look up an offline task preset by canonical name, env id, or alias."""
    try:
        return OFFLINE_TASKS[name]
    except KeyError as exc:
        known = ', '.join(list_offline_tasks())
        raise ValueError(f'Unknown offline task {name!r}. Known tasks: {known}') from exc


def _flag_present(flags_obj, name):
    try:
        return bool(flags_obj[name].present)
    except KeyError:
        return False


def apply_offline_task(flags_obj, config):
    """Apply a named OfflineTask to flags/config without clobbering CLI overrides."""
    if flags_obj.offline_task is None:
        return None

    task = get_offline_task(flags_obj.offline_task)
    if not _flag_present(flags_obj, 'env_name'):
        flags_obj.env_name = task.env_name
    if not _flag_present(flags_obj, 'offline_steps'):
        flags_obj.offline_steps = task.offline_steps
    if not _flag_present(flags_obj, 'eval_episodes'):
        flags_obj.eval_episodes = task.eval_episodes
    for key, value in task.flag_overrides.items():
        if hasattr(flags_obj, key) and not _flag_present(flags_obj, key):
            setattr(flags_obj, key, value)

    agent_name = config['agent_name']
    for key, value in task.overrides_for(agent_name).items():
        if key in config and not _flag_present(flags_obj, f'agent.{key}'):
            config[key] = value

    return task
