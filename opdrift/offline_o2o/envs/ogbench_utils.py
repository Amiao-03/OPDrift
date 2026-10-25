"""OGBench helpers for loading custom large-dataset directories."""

import os

import gymnasium
import numpy as np
import ogbench


class DatasetLoadError(RuntimeError):
    """Raised when an OGBench dataset shard cannot be read safely."""


def load_dataset(
    dataset_path,
    ob_dtype=np.float32,
    action_dtype=np.float32,
    compact_dataset=False,
    add_info=False,
):
    """Load one OGBench dataset shard from an explicit path."""
    try:
        with np.load(dataset_path, allow_pickle=False) as file:
            dataset = dict()
            for key in ['observations', 'actions', 'terminals']:
                if key == 'observations':
                    dtype = ob_dtype
                elif key == 'actions':
                    dtype = action_dtype
                else:
                    dtype = np.float32
                dataset[key] = file[key][...].astype(dtype, copy=False)

            info_keys = []
            if add_info:
                for key in ['qpos', 'qvel', 'button_states']:
                    if key in file:
                        dataset[key] = file[key][...]
                        info_keys.append(key)
    except Exception as exc:
        raise DatasetLoadError(f'failed to load {dataset_path}: {exc}') from exc

    if compact_dataset:
        dataset['valids'] = 1.0 - dataset['terminals']
        new_terminals = np.concatenate([dataset['terminals'][1:], [1.0]])
        dataset['terminals'] = np.minimum(dataset['terminals'] + new_terminals, 1.0).astype(np.float32)
    else:
        ob_mask = (1.0 - dataset['terminals']).astype(bool)
        next_ob_mask = np.concatenate([[False], ob_mask[:-1]])
        dataset['next_observations'] = dataset['observations'][next_ob_mask]
        dataset['observations'] = dataset['observations'][ob_mask]
        dataset['actions'] = dataset['actions'][ob_mask]
        new_terminals = np.concatenate([dataset['terminals'][1:], [1.0]])
        dataset['terminals'] = new_terminals[ob_mask].astype(np.float32)

        if add_info:
            for key in info_keys:
                dataset[key] = dataset[key][ob_mask]

    return dataset


def make_ogbench_env_and_datasets(
    dataset_name,
    dataset_dir='~/.ogbench/data',
    dataset_path=None,
    compact_dataset=False,
    env_only=False,
    dataset_only=False,
    cur_env=None,
    add_info=False,
    **env_kwargs,
):
    """Make an OGBench env while loading datasets from explicit shard paths."""
    splits = dataset_name.split('-')
    dataset_add_info = add_info
    env = cur_env
    eval_env = cur_env
    if 'singletask' in splits:
        pos = splits.index('singletask')
        env_name = '-'.join(splits[: pos - 1] + splits[pos:])
        if not dataset_only:
            env = gymnasium.make(env_name, **env_kwargs)
            eval_env = gymnasium.make(env_name, **env_kwargs)
        dataset_name = '-'.join(splits[:pos] + splits[-1:])
        dataset_add_info = True
    elif 'oraclerep' in splits:
        env_name = '-'.join(splits[:-3] + splits[-1:])
        if not dataset_only:
            env = gymnasium.make(env_name, use_oracle_rep=True, **env_kwargs)
            eval_env = gymnasium.make(env_name, use_oracle_rep=True, **env_kwargs)
        dataset_name = '-'.join(splits[:-2] + splits[-1:])
        dataset_add_info = True
    else:
        env_name = '-'.join(splits[:-2] + splits[-1:])
        if not dataset_only:
            env = gymnasium.make(env_name, **env_kwargs)
            eval_env = gymnasium.make(env_name, **env_kwargs)

    if env_only:
        return env

    if dataset_path is None:
        dataset_dir = os.path.expanduser(dataset_dir)
        ogbench.download_datasets([dataset_name], dataset_dir)
        train_dataset_path = os.path.join(dataset_dir, f'{dataset_name}.npz')
        val_dataset_path = os.path.join(dataset_dir, f'{dataset_name}-val.npz')
    else:
        train_dataset_path = dataset_path
        val_dataset_path = dataset_path.replace('.npz', '-val.npz')

    ob_dtype = np.uint8 if ('visual' in env_name or 'powderworld' in env_name) else np.float32
    action_dtype = np.int32 if 'powderworld' in env_name else np.float32
    train_dataset = load_dataset(
        train_dataset_path,
        ob_dtype=ob_dtype,
        action_dtype=action_dtype,
        compact_dataset=compact_dataset,
        add_info=dataset_add_info,
    )
    val_dataset = load_dataset(
        val_dataset_path,
        ob_dtype=ob_dtype,
        action_dtype=action_dtype,
        compact_dataset=compact_dataset,
        add_info=dataset_add_info,
    )

    if 'singletask' in splits:
        from ogbench.relabel_utils import relabel_dataset

        relabel_dataset(env_name, env, train_dataset)
        relabel_dataset(env_name, env, val_dataset)

    if 'oraclerep' in splits:
        from ogbench.relabel_utils import add_oracle_reps

        add_oracle_reps(env_name, env, train_dataset)
        add_oracle_reps(env_name, env, val_dataset)

    if not add_info:
        for key in ['qpos', 'qvel', 'button_states']:
            if key in train_dataset:
                del train_dataset[key]
            if key in val_dataset:
                del val_dataset[key]

    if dataset_only:
        return train_dataset, val_dataset
    return env, eval_env, train_dataset, val_dataset
