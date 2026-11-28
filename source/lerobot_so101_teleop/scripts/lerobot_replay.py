import argparse
import time

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Isaac Lab SO-101 Teleop agent.")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")

parser.add_argument(
    "--mimic_recording", type=str, default=None, help="hdf5 file of the dataset."
)
parser.add_argument("--seed", type=int, default=101, help="Environment seed")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# always enable cameras to record video
args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import torch
import time


import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import lerobot_so101_teleop.tasks  # noqa: F401
from lerobot_so101_teleop.utils.keyboard import KeyboardControl

from isaaclab.utils.datasets import HDF5DatasetFileHandler


def main():
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )

    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args_cli.mimic_recording)
    episode_count = dataset_file_handler.get_num_episodes()
    episode_names = list(dataset_file_handler.get_episode_names())

    # create environment
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    # reset environment
    env.reset()

    # Allocate action tensor
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)

    # simulate environment
    print(f"Found {episode_count} episodes in dataset")

    # Loop through episodes infinitely
    episode_idx = 0
    while simulation_app.is_running():
        print(f"\n=== Replaying episode {episode_idx} ===")

        # 1. Load episode data
        episode_data = dataset_file_handler.load_episode(
            episode_names[episode_idx], env.unwrapped.device
        )

        # 2. Reset environment to episode's initial state
        initial_state = episode_data.get_initial_state()
        env_indices = torch.tensor([0], device=env.unwrapped.device)  # Reset env 0
        env.unwrapped.reset_to(initial_state, env_indices, is_relative=True)

        # 3. Replay actions from the episode
        step_count = 0
        while simulation_app.is_running():
            # Get next action from episode
            next_action = episode_data.get_next_action()

            if next_action is None:
                print(f"Episode {episode_idx} finished after {step_count} steps")
                break  # Episode finished

            # Put action in the right format (1, action_dim)
            actions[0] = next_action

            # Step the environment (no inference mode - not needed for replay)
            obs, _, _, _, _ = env.step(actions)
            step_count += 1

        # Move to next episode, wrap around to 0 at the end
        episode_idx = (episode_idx + 1) % episode_count

    env.close()


if __name__ == "__main__":

    main()

    while True:
        simulation_app.update()

    simulation_app.close()
