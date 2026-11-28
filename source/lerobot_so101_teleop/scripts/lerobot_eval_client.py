import argparse
import atexit
import json
import random
import time
from tqdm import tqdm

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Isaac Lab SO-101 Eval Client (remote GR00T inference server).")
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
parser.add_argument("--seed", type=int, default=1984, help="Environment seed")
parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
parser.add_argument(
    "--rename_map",
    type=str,
    required=False,
    default=None,
    help=(
        'JSON mapping for renaming camera keys to match policy/feature config: key is simulation feature name, value is policy feature name '
        'e.g. \'{"sim_name1": "policy_name1", "sim_name2": "policy_name2"}\'. '
    ),
)
parser.add_argument("--policy_host", type=str, default="localhost", help="GR00T policy server host")
parser.add_argument("--policy_port", type=int, default=5555, help="GR00T policy server port")
parser.add_argument("--action_horizon", type=int, default=16, help="Number of action steps to execute per server query")
parser.add_argument(
    "--lang_instruction",
    type=str,
    default="Pick up the vial and place it in the rack",
    help="Language instruction for the policy",
)
parser.add_argument("--rerun", action="store_true", default=False, help="Enable Rerun visualization")
parser.add_argument(
    "--results_dir",
    type=str,
    default="eval_results",
    help="Directory where evaluation results are saved.",
)
parser.add_argument(
    "--run_name",
    type=str,
    default=None,
    help="Name of this evaluation run. Defaults to <task>_<timestamp>.",
)
parser.add_argument(
    "--model_id",
    type=str,
    default=None,
    help="Optional policy checkpoint/model identifier stored in the run metadata.",
)
parser.add_argument(
    "--notes",
    type=str,
    default=None,
    help="Optional free-form notes stored in the run metadata.",
)
parser.add_argument(
    "--no_save_results",
    action="store_true",
    default=False,
    help="Disable writing evaluation results to disk.",
)
parser.add_argument(
    "--warmup_steps",
    type=int,
    default=10,
    help="Number of initial steps that use the fixed initial action.",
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
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import lerobot_so101_teleop.tasks  # noqa: F401
from lerobot_so101_teleop.utils.eval_results import EvalResultsRecorder, utc_now_iso
from lerobot_so101_teleop.utils.keyboard import KeyboardControl
from lerobot_so101_teleop.utils.lerobot_interface import (
    LeRobotSO101Interface,
    GR00TRemotePolicy,
)


def extract_subtask_terms(obs: dict) -> dict:
    """Extract scalar subtask observations for the result log."""
    try:
        terms = obs.get("subtask_terms", {})
    except AttributeError:
        return {}

    result = {}
    for key, value in terms.items():
        try:
            result[key] = float(value.reshape(-1)[0].item())
        except Exception:
            try:
                result[key] = float(value)
            except Exception:
                result[key] = None
    return result


def sim_time_seconds(env, steps: int):
    """Return simulated episode time in seconds, or None if unavailable."""
    try:
        return float(steps) * float(env.unwrapped.step_dt)
    except Exception:
        return None


def extract_eval_success_config(env) -> dict:
    """Read the actual success/reset settings from the environment config."""
    try:
        cfg = env.unwrapped.cfg
        term_params = cfg.terminations.success.params
        event_params = cfg.events.reset_vials_setup.params
        return {
            "success_termination": "vial_placed_on_rack_termination",
            "min_lift_height": term_params.get("min_lift_height"),
            "rack_placement_prob": event_params.get("rack_placement_prob"),
            "episode_length_s": getattr(cfg, "episode_length_s", None),
        }
    except Exception:
        return {}


def extract_placed_vials(env) -> list[str]:
    """Return the names of vials flagged as placed by the success term."""
    try:
        from lerobot_so101_teleop.mdp.terms import vial_placed_on_rack

        flags = vial_placed_on_rack._vial_placed_flags
        try:
            vials = env.unwrapped.cfg.terminations.success.params["vials"]
        except Exception:
            vials = ["vial_1", "vial_2", "vial_3"]
        return [name for idx, name in enumerate(vials) if bool(flags[0, idx].item())]
    except Exception:
        return []


def main():
    keyboard_control = KeyboardControl()

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric
    )
    env_cfg.seed = args_cli.seed

    # Seed all RNGs for reproducible episode resets
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    torch.cuda.manual_seed_all(args_cli.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    print(f"[INFO]: Click 'R' to reset the world")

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

    # lerobot interface (provides sim↔real coordinate transforms)
    rename_map = json.loads(args_cli.rename_map) if args_cli.rename_map else None
    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device,
        port=None,
        id="leader_arm_1",
        cameras=cameras,
        fps=30,
        kind="follower",
        rename_map=rename_map,
    )
    print(f"[INFO]: Initializing device with Rerun visualization: {args_cli.rerun}")
    robot_iface.init_device(visualize=args_cli.rerun)

    # remote GR00T policy
    policy = GR00TRemotePolicy(
        robot_iface=robot_iface,
        host=args_cli.policy_host,
        port=args_cli.policy_port,
        action_horizon=args_cli.action_horizon,
        lang_instruction=args_cli.lang_instruction,
    )
    policy.connect()

    # evaluation result recorder
    recorder = EvalResultsRecorder(
        results_dir=args_cli.results_dir,
        run_name=args_cli.run_name,
        enabled=not args_cli.no_save_results,
        task=args_cli.task,
        seed=args_cli.seed,
        num_episodes_requested=args_cli.num_episodes,
        policy_host=args_cli.policy_host,
        policy_port=args_cli.policy_port,
        action_horizon=args_cli.action_horizon,
        lang_instruction=args_cli.lang_instruction,
        rename_map=rename_map,
        warmup_steps=args_cli.warmup_steps,
        model_id=args_cli.model_id,
        notes=args_cli.notes,
        eval_config=extract_eval_success_config(env),
    )
    atexit.register(lambda: recorder.finish(status="interrupted"))
    if recorder.enabled:
        print(f"[INFO]: Saving evaluation results to: {recorder.run_dir}")

    # reset environment
    obs, _ = env.reset()
    policy.reset()

    # simulate environment
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    initial_action = torch.tensor(
        [-0.2736, -0.6109, -0.0745, 1.5148, -1.6034, -0.1465],
        device=env.unwrapped.device,
    )

    step = 0
    num_episodes = 0
    num_successes = 0
    success_rate = 0.0

    pbar = None
    episode_started_at = utc_now_iso()
    episode_wall_start = time.monotonic()

    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():

            if step == 0:
                pbar = tqdm(
                    total=env.unwrapped.max_episode_length,
                    desc=f"Rollout (ep {num_episodes + 1}, success: {success_rate:.1f}%)",
                    unit="step",
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
                )

            if step < args_cli.warmup_steps:  # warmup, not critical but helps
                actions[:] = initial_action

            else:
                joint_positions = obs["policy"]["joint_pos_obs"][0].clone()
                actions[:] = policy.get_action(joint_positions, obs["visual"], log=True)

            subtask_last = extract_subtask_terms(obs)
            placed_vials_last = extract_placed_vials(env)
            obs, rewards, terminated, truncated, info = env.step(actions)

            step += 1

            # Update progress bar
            if pbar is not None:
                pbar.update(1)

            # Check for episode termination
            is_terminated = terminated.item() if terminated.numel() == 1 else terminated.any().item()
            is_truncated = truncated.item() if truncated.numel() == 1 else truncated.any().item()

            if is_terminated or is_truncated:
                if pbar is not None:
                    pbar.close()
                    pbar = None

                num_episodes += 1
                is_success = is_terminated and not is_truncated

                if is_success:
                    num_successes += 1

                success_rate = (num_successes / num_episodes) * 100
                placed_vials_at_end = sorted(
                    set(placed_vials_last) | set(extract_placed_vials(env))
                )

                recorder.record_episode(
                    {
                        "episode": num_episodes,
                        "status": (
                            "success"
                            if is_success
                            else ("timeout" if is_truncated else "terminated")
                        ),
                        "success": is_success,
                        "counted": True,
                        "terminated": is_terminated,
                        "truncated": is_truncated,
                        "env_steps": step,
                        "policy_steps": max(0, step - args_cli.warmup_steps),
                        "duration_s": time.monotonic() - episode_wall_start,
                        "sim_time_s": sim_time_seconds(env, step),
                        "started_at": episode_started_at,
                        "ended_at": utc_now_iso(),
                        "subtask": subtask_last,
                        "placed_vials": placed_vials_at_end,
                        "note": None,
                    }
                )

                if num_episodes >= args_cli.num_episodes:
                    print(f"[INFO]: Evaluated {num_episodes} episodes")
                    print(f"[INFO]: Success Rate: {num_successes}/{num_episodes} ({success_rate:.1f}%)")
                    recorder.finish(status="completed")
                    if recorder.enabled:
                        print(f"[INFO]: Evaluation results saved to: {recorder.run_dir}")
                    env.close()
                    simulation_app.close()
                    break

                # Reset for next episode
                obs, _ = env.reset()
                policy.reset()
                step = 0
                episode_started_at = utc_now_iso()
                episode_wall_start = time.monotonic()

                continue

            # Manual reset with 'R' key
            if keyboard_control.reset_world:
                keyboard_control.reset_world = False
                if pbar is not None:
                    pbar.close()
                    pbar = None

                print(f"[MANUAL RESET] Episode interrupted at step {step}")
                placed_vials_at_end = sorted(
                    set(placed_vials_last) | set(extract_placed_vials(env))
                )
                recorder.record_episode(
                    {
                        "episode": None,
                        "status": "manual_reset",
                        "success": False,
                        "counted": False,
                        "terminated": False,
                        "truncated": False,
                        "env_steps": step,
                        "policy_steps": max(0, step - args_cli.warmup_steps),
                        "duration_s": time.monotonic() - episode_wall_start,
                        "sim_time_s": sim_time_seconds(env, step),
                        "started_at": episode_started_at,
                        "ended_at": utc_now_iso(),
                        "subtask": subtask_last,
                        "placed_vials": placed_vials_at_end,
                        "note": "Manual reset with R; excluded from success rate.",
                    }
                )
                obs, _ = env.reset()
                policy.reset()
                step = 0
                episode_started_at = utc_now_iso()
                episode_wall_start = time.monotonic()
                continue

            if num_episodes >= args_cli.num_episodes:
                # Close progress bar if still open
                if pbar is not None:
                    pbar.close()
                    pbar = None
                print(f"[INFO]: Evaluated {num_episodes} episodes")
                print(f"[INFO]: Success Rate: {num_successes}/{num_episodes} ({success_rate:.1f}%)")
                recorder.finish(status="completed")
                if recorder.enabled:
                    print(f"[INFO]: Evaluation results saved to: {recorder.run_dir}")
                env.close()
                simulation_app.close()

    env.close()


if __name__ == "__main__":

    main()

    while True:
        simulation_app.update()

    simulation_app.close()
