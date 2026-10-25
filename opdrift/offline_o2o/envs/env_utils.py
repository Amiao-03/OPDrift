import os
import collections
import re
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

if os.environ.get('OPDRIFT_DISABLE_SHIMMY_GYMNASIUM_PLUGIN', '1') == '1':
    # OGBench cube tasks do not need shimmy's Gymnasium plugin. On migrated
    # machines without MuJoCo 2.1, that plugin imports mujoco_py during
    # `import gymnasium` and prevents non-D4RL experiments from starting.
    from importlib import metadata as _metadata

    _original_entry_points = _metadata.entry_points

    def _entry_points_without_shimmy(*args, **kwargs):
        entry_points = _original_entry_points(*args, **kwargs)
        if kwargs.get('group') == 'gymnasium.envs':
            return [
                entry_point
                for entry_point in entry_points
                if entry_point.value != 'shimmy.registration:register_gymnasium_envs'
            ]
        return entry_points

    _metadata.entry_points = _entry_points_without_shimmy

import gymnasium
import numpy as np
import ogbench
from gymnasium.spaces import Box

from envs.ogbench_utils import make_ogbench_env_and_datasets
from utils.datasets import Dataset


if os.environ.get('OPDRIFT_MUJOCO_RENDER_FALLBACK', '1') == '1':
    from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

    _original_mujoco_render = MujocoRenderer.render

    class _DummyCamera:
        def __init__(self):
            self.lookat = np.zeros(3, dtype=np.float64)
            self.distance = 0.0
            self.elevation = 0.0
            self.azimuth = 0.0

    class _DummyViewer:
        def __init__(self):
            self.cam = _DummyCamera()

        def close(self):
            pass

    def _render_with_fallback(self, render_mode, camera_id=None, camera_name=None):
        try:
            return _original_mujoco_render(self, render_mode, camera_id, camera_name)
        except Exception as exc:
            if os.environ.get('OPDRIFT_STRICT_MUJOCO_RENDER', '0') == '1':
                raise
            message = str(exc)
            render_failure = (
                'EGL' in message
                or 'OpenGL' in message
                or 'glGetError' in message
                or 'Cannot initialize' in message
                or exc.__class__.__name__ in {'GLError', 'EGLError', 'ImportError'}
            )
            if not render_failure:
                raise
            self.viewer = self._viewers.get(render_mode)
            if self.viewer is None:
                self.viewer = _DummyViewer()
                self._viewers[render_mode] = self.viewer
            if render_mode == 'depth_array':
                return np.zeros((1, 1), dtype=np.float32)
            if render_mode == 'rgb_array':
                return np.zeros((1, 1, 3), dtype=np.uint8)
            return None

    MujocoRenderer.render = _render_with_fallback


class EpisodeMonitor(gymnasium.Wrapper):
    """Environment wrapper to monitor episode statistics."""

    def __init__(self, env, filter_regexes=None):
        super().__init__(env)
        self._reset_stats()
        self.total_timesteps = 0
        self.filter_regexes = filter_regexes if filter_regexes is not None else []

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        # Remove keys that are not needed for logging.
        for filter_regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(filter_regex, key) is not None:
                    del info[key]

        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info['total'] = {'timesteps': self.total_timesteps}

        if terminated or truncated:
            info['episode'] = {}
            info['episode']['final_reward'] = reward
            info['episode']['return'] = self.reward_sum
            info['episode']['length'] = self.episode_length
            info['episode']['duration'] = time.time() - self.start_time

            if hasattr(self.unwrapped, 'get_normalized_score'):
                info['episode']['normalized_return'] = (
                    self.unwrapped.get_normalized_score(info['episode']['return']) * 100.0
                )

        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


class FrameStackWrapper(gymnasium.Wrapper):
    """Environment wrapper to stack observations."""

    def __init__(self, env, num_stack):
        super().__init__(env)

        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)

        low = np.concatenate([self.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def get_observation(self):
        assert len(self.frames) == self.num_stack
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs):
        ob, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(ob)
        if 'goal' in info:
            info['goal'] = np.concatenate([info['goal']] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(ob)
        return self.get_observation(), reward, terminated, truncated, info

def _apply_sparse_rewards(dataset):
    if dataset is None:
        return None
    sparse_rewards = (dataset['rewards'] != 0.0).astype(np.float32) * -1.0
    return dataset.copy(add_or_replace=dict(rewards=sparse_rewards))


def make_env_and_datasets(
    env_name,
    frame_stack=None,
    action_clip_eps=1e-5,
    ogbench_dataset_dir=None,
    dataset_path=None,
    dataset_only=False,
    cur_env=None,
    sparse=False,
):
    """Make offline RL environment and datasets.

    Args:
        env_name: Name of the environment or dataset.
        frame_stack: Number of frames to stack.
        action_clip_eps: Epsilon for action clipping.
        ogbench_dataset_dir: Optional custom OGBench dataset directory.
        dataset_path: Optional explicit OGBench dataset shard path.
        dataset_only: Reload only the dataset while reusing the current env.
        cur_env: Current env wrapper when `dataset_only` is True.
        sparse: Convert OGBench rewards to the QAM sparse {-1, 0} protocol.

    Returns:
        A tuple of the environment, evaluation environment, training dataset, and validation dataset.
    """

    if 'singletask' in env_name:
        # OGBench.
        if ogbench_dataset_dir is not None or dataset_path is not None:
            if dataset_only:
                train_dataset, val_dataset = make_ogbench_env_and_datasets(
                    env_name,
                    dataset_dir=ogbench_dataset_dir or '~/.ogbench/data',
                    dataset_path=dataset_path,
                    compact_dataset=False,
                    dataset_only=True,
                    cur_env=cur_env,
                )
                env = cur_env
                eval_env = cur_env
            else:
                env, eval_env, train_dataset, val_dataset = make_ogbench_env_and_datasets(
                    env_name,
                    dataset_dir=ogbench_dataset_dir or '~/.ogbench/data',
                    dataset_path=dataset_path,
                    compact_dataset=False,
                )
        else:
            env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
            eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)

        train_dataset = Dataset.create(**train_dataset)
        val_dataset = Dataset.create(**val_dataset)
        if sparse:
            train_dataset = _apply_sparse_rewards(train_dataset)
            val_dataset = _apply_sparse_rewards(val_dataset)
        if not dataset_only:
            env = EpisodeMonitor(env, filter_regexes=['.*privileged.*', '.*proprio.*'])
            eval_env = EpisodeMonitor(eval_env, filter_regexes=['.*privileged.*', '.*proprio.*'])
    elif 'antmaze' in env_name and ('diverse' in env_name or 'play' in env_name or 'umaze' in env_name):
        # D4RL AntMaze.
        from envs import d4rl_utils

        env = d4rl_utils.make_env(env_name)
        eval_env = d4rl_utils.make_env(env_name)
        dataset = d4rl_utils.get_dataset(env, env_name)
        train_dataset, val_dataset = dataset, None
    elif 'pen' in env_name or 'hammer' in env_name or 'relocate' in env_name or 'door' in env_name:
        # D4RL Adroit.
        import d4rl.hand_manipulation_suite  # noqa
        from envs import d4rl_utils

        env = d4rl_utils.make_env(env_name)
        eval_env = d4rl_utils.make_env(env_name)
        dataset = d4rl_utils.get_dataset(env, env_name)
        train_dataset, val_dataset = dataset, None
    else:
        raise ValueError(f'Unsupported environment: {env_name}')

    if dataset_only:
        return env, eval_env, train_dataset, val_dataset

    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
        eval_env = FrameStackWrapper(eval_env, frame_stack)

    env.reset()
    eval_env.reset()

    # Clip dataset actions.
    if action_clip_eps is not None:
        train_dataset = train_dataset.copy(
            add_or_replace=dict(actions=np.clip(train_dataset['actions'], -1 + action_clip_eps, 1 - action_clip_eps))
        )
        if val_dataset is not None:
            val_dataset = val_dataset.copy(
                add_or_replace=dict(actions=np.clip(val_dataset['actions'], -1 + action_clip_eps, 1 - action_clip_eps))
            )

    return env, eval_env, train_dataset, val_dataset
