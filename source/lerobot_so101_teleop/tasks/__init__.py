# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing task implementations for the extension."""

##
# Register Gym environments.
##

from isaaclab_tasks.utils import import_packages

# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils", ".mdp"]
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)



import gymnasium as gym


##
# Register Gym environments.
##
gym.register(
    id="Lerobot-So101-Teleop-Base",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.so101_env_cfg:SO101TeleopEnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Teleop-Task",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.task_env_cfg:SO101TaskEnvCfg",
    },
)


gym.register(
    id="Lerobot-So101-Teleop-Vials-To-Tray-Left",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vials_to_tray_left_env_cfg:VialsToTrayLeftEnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Teleop-Vials-To-Tray-Left-Eval",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vials_to_tray_left_env_cfg:VialsToTrayLeftEvalEnvCfg",
    },
)


gym.register(
    id="Lerobot-So101-Teleop-Vials-To-Rack-Left",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vials_to_rack_env_cfg:VialsToRackLeftEnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vials_to_rack_env_cfg:VialsToRackLeftEvalEnvCfg",
    },
)

gym.register(
    id="Lerobot-So101-Teleop-Vials-To-Rack-Left-Eval-Low-DR",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.vials_to_rack_env_cfg:VialsToRackLeftEvalLowDREnvCfg",
    },
)

# gym.register(
#     id="Lerobot-So101-Teleop-Centrifuge-Vials",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.centrifuge_vials_env_cfg:CentrifugeVialsEnvCfg",
#     },
# )

# gym.register(
#     id="Lerobot-So101-Teleop-Centrifuge-Vials-Tray",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.centrifuge_vials_env_cfg:CentrifugeVials_TrayEnvCfg",
#     },
# )

# gym.register(
#     id="Lerobot-So101-Teleop-Centrifuge-Vials-Tray-To-Tray",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.centrifuge_vials_env_cfg:CentrifugeVials_TrayToTrayEnvCfg",
#     },
# )


# gym.register(
#     id="Lerobot-So101-Teleop-Centrifuge-Vials-Tray-Eval",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "env_cfg_entry_point": f"{__name__}.centrifuge_vials_env_cfg:CentrifugeVials_TrayEnvEvalCfg",
#     },
# )