import csv
import json
import os
import random

import jax
import numpy as np
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from tasks import apply_offline_task, list_offline_tasks
from utils.datasets import Dataset
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent


FLAGS = flags.FLAGS

flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment name.')
flags.DEFINE_string('offline_task', None, f'Named OfflineTask preset. Known: {", ".join(list_offline_tasks())}.')
flags.DEFINE_string('restore_path', None, 'Checkpoint directory or glob.')
flags.DEFINE_integer('restore_epoch', None, 'Checkpoint epoch.')
flags.DEFINE_integer('offline_steps', 1000000, 'Unused; present for OfflineTask compatibility.')
flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_string('out', None, 'Optional CSV path for evaluation metrics.')
flags.DEFINE_string('ogbench_dataset_dir', None, 'Optional large OGBench dataset directory.')
flags.DEFINE_bool('sparse', False, 'Apply the QAM sparse {-1, 0} reward protocol to OGBench datasets.')

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)


def main(_):
    config = FLAGS.agent
    offline_task = apply_offline_task(FLAGS, config)
    if offline_task is not None:
        print(f'Using OfflineTask {offline_task.name}: {FLAGS.env_name}')

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    _, eval_env, train_dataset, _ = make_env_and_datasets(
        FLAGS.env_name,
        ogbench_dataset_dir=FLAGS.ogbench_dataset_dir,
        sparse=FLAGS.sparse,
    )
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )
    agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    eval_info, _, _ = evaluate(
        agent=agent,
        env=eval_env,
        config=config,
        num_eval_episodes=FLAGS.eval_episodes,
        num_video_episodes=0,
        video_frame_skip=3,
    )
    metrics = {f'evaluation/{k}': float(v) for k, v in eval_info.items()}
    metrics['step'] = int(FLAGS.restore_epoch)
    print(json.dumps(metrics, sort_keys=True, indent=2))

    if FLAGS.out is not None:
        os.makedirs(os.path.dirname(FLAGS.out), exist_ok=True)
        exists = os.path.exists(FLAGS.out)
        with open(FLAGS.out, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=sorted(metrics))
            if not exists:
                writer.writeheader()
            writer.writerow(metrics)


if __name__ == '__main__':
    app.run(main)
