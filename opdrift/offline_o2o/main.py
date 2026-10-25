import os
import platform

import glob
import json
import random
import time

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from envs.ogbench_utils import DatasetLoadError
from tasks import apply_offline_task, list_offline_tasks
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('offline_task', None, f'Named OfflineTask preset. Known: {", ".join(list_offline_tasks())}.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_integer('start_step', None, 'Initial global step for resumed training/logging.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_integer('balanced_sampling', 0, 'Whether to use balanced sampling for online fine-tuning.')
flags.DEFINE_string('ogbench_dataset_dir', None, 'Optional large OGBench dataset directory.')
flags.DEFINE_integer('dataset_replace_interval', 0, 'Rotate large OGBench dataset shards every N steps.')
flags.DEFINE_bool('sparse', False, 'Apply the QAM sparse {-1, 0} reward protocol to OGBench datasets.')

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)


def main(_):
    config = FLAGS.agent
    offline_task = apply_offline_task(FLAGS, config)
    if FLAGS.dataset_replace_interval and FLAGS.online_steps > 0 and not FLAGS.balanced_sampling:
        raise ValueError(
            'dataset_replace_interval currently supports offline-only runs or '
            'online runs with balanced_sampling enabled.'
        )

    def list_ready_dataset_shards(dataset_dir):
        ready = []
        for path in sorted(glob.glob(os.path.join(dataset_dir, '*.npz'))):
            if path.endswith('-val.npz'):
                continue
            val_path = path.replace('.npz', '-val.npz')
            if not os.path.exists(val_path):
                continue
            try:
                with np.load(path):
                    pass
                with np.load(val_path):
                    pass
            except Exception:
                continue
            ready.append(path)
        return ready

    def load_dataset_shard_with_fallback(dataset_dir, dataset_paths, start_idx, *, dataset_only=False, cur_env=None):
        if not dataset_paths:
            raise FileNotFoundError(f'No complete dataset shard pairs found in {dataset_dir}')

        last_error = None
        for offset in range(len(dataset_paths)):
            dataset_idx = (start_idx + offset) % len(dataset_paths)
            dataset_path = dataset_paths[dataset_idx]
            try:
                result = make_env_and_datasets(
                    FLAGS.env_name,
                    frame_stack=FLAGS.frame_stack,
                    ogbench_dataset_dir=FLAGS.ogbench_dataset_dir,
                    dataset_path=dataset_path,
                    dataset_only=dataset_only,
                    cur_env=cur_env,
                    sparse=FLAGS.sparse,
                )
                return dataset_idx, dataset_path, result
            except DatasetLoadError as exc:
                last_error = exc
                print(f'Skipping unreadable dataset shard: {dataset_path} ({exc})', flush=True)

        raise RuntimeError(f'No readable dataset shard pairs found in {dataset_dir}; last_error={last_error}')

    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(project='fql', group=FLAGS.run_group, name=exp_name)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    if offline_task is not None:
        print(f'Using OfflineTask {offline_task.name}: {FLAGS.env_name}')
    dataset_paths = None
    dataset_idx = 0
    if FLAGS.ogbench_dataset_dir is not None:
        dataset_dir = os.path.expanduser(FLAGS.ogbench_dataset_dir)
        dataset_paths = list_ready_dataset_shards(dataset_dir)
        if not dataset_paths:
            raise FileNotFoundError(f'No complete dataset shard pairs found in {dataset_dir}')
        dataset_idx, initial_dataset_path, result = load_dataset_shard_with_fallback(
            dataset_dir, dataset_paths, dataset_idx
        )
        env, eval_env, train_dataset, val_dataset = result
        print(
            f'Using custom OGBench dataset dir {dataset_dir} ({len(dataset_paths)} shards); '
            f'initial shard: {initial_dataset_path}'
        )
    else:
        env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
            FLAGS.env_name,
            frame_stack=FLAGS.frame_stack,
            ogbench_dataset_dir=FLAGS.ogbench_dataset_dir,
            sparse=FLAGS.sparse,
        )
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets.
    offline_dataset = train_dataset
    if FLAGS.balanced_sampling:
        # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
        example_transition = {k: v[0] for k, v in offline_dataset.items()}
        replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
        train_dataset = offline_dataset
    elif FLAGS.online_steps > 0:
        # Use the training dataset as the replay buffer.
        train_dataset = ReplayBuffer.create_from_initial_dataset(
            dict(offline_dataset), size=max(FLAGS.buffer_size, offline_dataset.size + 1)
        )
        replay_buffer = train_dataset
    else:
        train_dataset = offline_dataset
        replay_buffer = None
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, replay_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack
            if config['agent_name'] == 'rebrac' or (
                config['agent_name'] == 'opdrift' and config.get('critic_action_reg_coef', 0.0) != 0.0
            ):
                dataset.return_next_actions = True

    # Create agent.
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)
    start_step = FLAGS.start_step
    if start_step is None:
        start_step = FLAGS.restore_epoch if FLAGS.restore_path is not None and FLAGS.restore_epoch is not None else 0

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    step = 0
    done = True
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    for i in tqdm.tqdm(
        range(start_step + 1, FLAGS.offline_steps + FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True
    ):
        if i <= FLAGS.offline_steps:
            # Offline RL.
            if dataset_paths is not None and FLAGS.dataset_replace_interval > 0 and i % FLAGS.dataset_replace_interval == 0:
                dataset_paths = list_ready_dataset_shards(dataset_dir)
                if not dataset_paths:
                    raise FileNotFoundError(f'No complete dataset shard pairs found in {dataset_dir}')
                dataset_idx = (dataset_idx + 1) % len(dataset_paths)
                dataset_idx, dataset_path, result = load_dataset_shard_with_fallback(
                    dataset_dir,
                    dataset_paths,
                    dataset_idx,
                    dataset_only=True,
                    cur_env=env,
                )
                _, _, train_dataset, val_dataset = result
                print(f'Using new dataset shard: {dataset_path}', flush=True)
                for dataset in [train_dataset, val_dataset]:
                    if dataset is not None:
                        dataset.p_aug = FLAGS.p_aug
                        dataset.frame_stack = FLAGS.frame_stack
                        if config['agent_name'] == 'rebrac' or (
                            config['agent_name'] == 'opdrift' and config.get('critic_action_reg_coef', 0.0) != 0.0
                        ):
                            dataset.return_next_actions = True
            batch = train_dataset.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)
        else:
            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()

            action = agent.sample_actions(observations=ob, temperature=1, seed=key)
            action = np.array(action)

            next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            replay_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=action,
                    rewards=reward,
                    terminals=float(done),
                    masks=1.0 - terminated,
                    next_observations=next_ob,
                )
            )
            ob = next_ob

            if done:
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            # Update agent.
            if FLAGS.balanced_sampling:
                # Half-and-half sampling from the training dataset and the replay buffer.
                dataset_batch = train_dataset.sample(config['batch_size'] // 2)
                replay_batch = replay_buffer.sample(config['batch_size'] // 2)
                batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
            else:
                batch = replay_buffer.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0):
            renders = []
            eval_metrics = {}
            eval_info, trajs, cur_renders = evaluate(
                agent=agent,
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            renders.extend(cur_renders)
            for k, v in eval_info.items():
                eval_metrics[f'evaluation/{k}'] = v

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if FLAGS.save_interval > 0 and i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
