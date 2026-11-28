
import argparse
import os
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
parser.add_argument("--port", type=str, default=os.getenv("TELEOP_PORT", "/dev/ttyACM0"), help="Port of the robot.")
parser.add_argument("--robot_id", type=str, default=os.getenv("TELEOP_ID", "leader_arm_1"), help="ID of the robot.")
parser.add_argument(
    "--repo_id", type=str, default=None, help="Repository ID to store the dataset."
)
parser.add_argument(
    "--repo_root", type=str, default=None, help="Repository root to store the dataset."
)
parser.add_argument(
    "--save_mp4", action="store_true", default=False, help="Save depth and RGB as mp4 videos."
)
parser.add_argument(
    "--depth", action="store_true", default=False, help="Save depth as mp4 video."
)
parser.add_argument(
    "--instance_id_seg", action="store_true", default=False, help="Save instance id segmentation as mp4 video."
)
parser.add_argument("--task_name", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=101, help="Environment seed")
parser.add_argument(
    "--mimic_record", action="store_true", default=False, help="Use mimic recorder."
)
parser.add_argument(
    "--mimic_output_path",
    type=str,
    default=None,
    help="hdf5 file path to store the dataset.",
)
parser.add_argument(
    "--mimic_output_file",
    type=str,
    default="user_demo",
    help="hdf5 file name to store the dataset.",
)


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
from isaaclab.managers import DatasetExportMode
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from carb.eventdispatcher import get_eventdispatcher, Event


import lerobot_so101_teleop.tasks  # noqa: F401
from lerobot_so101_teleop.utils.keyboard import KeyboardControl
from lerobot_so101_teleop.utils.lerobot_interface import LeRobotSO101Interface
from lerobot_so101_teleop.utils.lerobot_recorder import LeRobotRecorder


STOP_RECORDING_EVENT: str = "lerobot_so101_teleop.stop_recording"
START_RECORDING_EVENT: str = "lerobot_so101_teleop.start_recording"
CANCEL_RECORDING_EVENT: str = "lerobot_so101_teleop.cancel_recording"


def init_mimic_recorder(env_cfg: dict):
    if args_cli.mimic_record:
        env_cfg.recorders: ActionStateRecorderManagerCfg = (
            ActionStateRecorderManagerCfg()
        )
        env_cfg.recorders.dataset_export_dir_path = args_cli.mimic_output_path
        env_cfg.recorders.dataset_filename = args_cli.mimic_output_file
        env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        print(f"[INFO:MIMIC]: Initialized mimic recorder.")

    return env_cfg


def main():

    keyboard_control = KeyboardControl()

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg = init_mimic_recorder(env_cfg)
    # create environment
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    print(f"[INFO]: Click 'R' to reset the world")
    print(f"[INFO]: Click 'S' to start/stop recording; 'R' will also stop recording")

    def start_recording(event: Event):
        env.unwrapped.recorder_manager.reset([0])
        env.unwrapped.recorder_manager.record_post_reset([0])
        print(f"[INFO:MIMIC]: Recording started.")

    def cancel_recording(event: Event):
        env.unwrapped.recorder_manager.reset([0])
        print(f"[INFO:MIMIC]: Recording cancelled.")

    def save_episode(event: Event):
        env.unwrapped.recorder_manager.set_success_to_episodes(
            [0], torch.tensor([[True]], dtype=torch.bool, device=env.unwrapped.device)
        )
        env.unwrapped.recorder_manager.export_episodes([0])
        print("Recording completed and marked as successful.")

    if args_cli.mimic_record:
        stop_recording_sub = get_eventdispatcher().observe_event(
            observer_name="stop_recording_observer",
            event_name=STOP_RECORDING_EVENT,
            on_event=save_episode,
        )

        start_recording_sub = get_eventdispatcher().observe_event(
            observer_name="start_recording_observer",
            event_name=START_RECORDING_EVENT,
            on_event=start_recording,
        )

        cancel_recording_sub = get_eventdispatcher().observe_event(
            observer_name="cancel_recording_observer",
            event_name=CANCEL_RECORDING_EVENT,
            on_event=cancel_recording,
        )
        print(f"[INFO:MIMIC]: Initialized mimic recorder events.")

    # reset environment
    env.reset()

    # cameras
    cameras = {}
    for obj in env.unwrapped.scene.keys():
        if obj.startswith("camera_"):
            camera_cfg = getattr(env.unwrapped.scene.cfg, obj)
            cameras[obj.replace("camera_", "")] = {
                "height": camera_cfg.height,
                "width": camera_cfg.width,
            }
            print(f"[INFO]: Found Camera: {obj.replace('camera_', '')}")
    if len(cameras) == 0:
        print(f"[Info]: No cameras found - videos will not be recorded")

    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device,
        port=args_cli.port,
        id=args_cli.robot_id,
        cameras=cameras,
        fps=30,
        kind="leader",
    )
    robot_iface.init_device()
    robot_iface.connect()

    # Allocate action tensor
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)

    # simulate environment

    # Recording dataset
    if all([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
        recording_mode = True
    else:
        recording_mode = False

    if recording_mode:
        recorder = LeRobotRecorder(
            task_name=args_cli.task_name,
            repo_id=args_cli.repo_id,
            dataset_root=args_cli.repo_root,
            fps=30,
            device=env.unwrapped.device,
            cameras=cameras,
            save_mp4=args_cli.save_mp4,
            depth=args_cli.depth,
            instance_id_seg=args_cli.instance_id_seg,
        )
        try:
            recorder.init_dataset()
        except ValueError:
            print(f"[ERROR]: Failed to initialize dataset. folder already exists")
            env.close()
            simulation_app.close()

    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            real_action = robot_iface.robot.get_action()
            real_action, mapped_action = robot_iface.real_to_sim_obs_processor(
                real_action
            )
            actions[:] = mapped_action

            obs, _, _, _, _ = env.step(actions)

            if keyboard_control.reset_world:
                keyboard_control.reset_world = False
                env.reset()
                continue

            if recording_mode and keyboard_control.recording:
                visual_obs = obs.get("visual", None)
                if visual_obs is None:
                    print("[WARNING]: No 'visual' observation group - recording requires a task with cameras")
                    keyboard_control.recording = False
                    continue
                # Extract joint positions from policy observation dict
                joint_pos_obs = obs["policy"]["joint_pos_obs"][0]
                visual_obs = obs["visual"]
                real_obs, visual_buffers, depth_buffers, instance_id_seg_buffers  = robot_iface.sim_to_real_dataset_processor(
                    joint_pos_obs, visual_obs
                )
                recorder.push_frame_to_buffer(
                    real_action, 
                    real_obs, 
                    visual_buffers, 
                    depth_buffers, 
                    instance_id_seg_buffers
                )

    env.close()


if __name__ == "__main__":

    main()

    while True:
        simulation_app.update()

    simulation_app.close()
