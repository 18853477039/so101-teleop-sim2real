import os
import numpy as np


import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg, ArticulationCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm

from lerobot_so101_teleop import assets
from lerobot_so101_teleop.assets.so101 import S0101_CONTACT_GRASP_CFG
from lerobot_so101_teleop.mdp import (
    reset_root_state_uniform,
    reset_vials_tray,
    any_vial_grasped,
    vial_placed_on_tray,
    vial_placed_on_tray_termination,
    time_out
)

from .task_env_cfg import SO101TaskSceneCfg, SO101TaskEnvCfg, TaskEventCfg, TaskObservationsCfg

assets_path = os.path.dirname(os.path.abspath(assets.__file__))


manipulation_object_base = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/ManipulationObject",
    spawn=sim_utils.UsdFileCfg(usd_path=""),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.06),
    ),
)

vial = manipulation_object_base.replace()
vial.spawn.usd_path = f"{assets_path}/usd/Vial_opaque.usda"
vial.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.02)
vial.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(angular_damping=100.0)

tray = manipulation_object_base.replace()
tray.prim_path = "{ENV_REGEX_NS}/Tray"
tray.spawn.usd_path = f"{assets_path}/usd/tray.usda"
tray.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.2)

VIAL_SPAWN_Z = 0.08

@configclass
class VialsToTrayLeftSceneCfg(SO101TaskSceneCfg):

    # Override robot with contact sensors enabled
    robot: ArticulationCfg = S0101_CONTACT_GRASP_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    vial_1 = vial.replace()
    vial_1.prim_path = "{ENV_REGEX_NS}/Vial_1"
    vial_1.init_state.pos = (0.23, -0.08, VIAL_SPAWN_Z)
    vial_1.init_state.rot = euler_angles_to_quat(np.array([0, 90, 0]), degrees=True)

    vial_2 = vial.replace()
    vial_2.prim_path = "{ENV_REGEX_NS}/Vial_2"
    vial_2.init_state.pos = (0.23, 0, VIAL_SPAWN_Z)
    vial_2.init_state.rot = euler_angles_to_quat(np.array([0, 90, 0]), degrees=True)

    vial_3 = vial.replace()
    vial_3.prim_path = "{ENV_REGEX_NS}/Vial_3"
    vial_3.init_state.pos = (0.23, -0.16, VIAL_SPAWN_Z)
    vial_3.init_state.rot = euler_angles_to_quat(np.array([0, 90, 0]), degrees=True)

    tray_left = tray.replace()
    tray_left.prim_path = "{ENV_REGEX_NS}/Tray_Left"
    tray_left.init_state.rot = euler_angles_to_quat(np.array([0, 0, 90]), degrees=True)
    tray_left.init_state.pos = (0.28, 0.08, 0.06)

    # Contact sensor on gripper jaw to detect vial grasping
    contact_grasp = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/jaw",
        update_period=0.0,
        history_length=1,
        debug_vis=False,
        filter_prim_paths_expr=[
            "{ENV_REGEX_NS}/Vial_1",
            "{ENV_REGEX_NS}/Vial_2",
            "{ENV_REGEX_NS}/Vial_3",
        ],
    )




@configclass
class VialsToTrayLeftEventCfg(TaskEventCfg):
    """Configuration for events."""

    reset_tray_left_transform = EventTerm(
        func=reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.02, 0.03),
                "yaw": (-0.3, 0.3),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("tray_left"),
        },
    )

    reset_vials_setup = EventTerm(
        func=reset_vials_tray,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "tray_name": "tray_left",
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "roll": (-0.3, 0.3),
                "yaw": (-0.5, 0.5),
            },
            "z_separation": 0.03,
        },
    )


@configclass
class VialsToTrayLeftObservationsCfg(TaskObservationsCfg):
    """Configuration for observations."""

    @configclass
    class SubtaskCfg(ObsGroup):
        """Observations for subtask tracking."""

        vial_grasped = ObsTerm(
            func=any_vial_grasped,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "vials": ["vial_1", "vial_2", "vial_3"],
                "min_height": 0.055,  # 5.5 cm - check debug output for actual resting height
                "warmup_steps": 30,
                "force_threshold": 2, #N
            },
        )

        vial_placed = ObsTerm(
            func=vial_placed_on_tray,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "vials": ["vial_1", "vial_2", "vial_3"],
                "tray_name": "tray_left",
                "max_vial_z": 0.12,  # vial placed if z < 12cm (tray surface ~9cm)
                "warmup_steps": 30,  # can't happen in first 30 steps
                "grasp_history_window": 20,  # must have been grasped in last 20 steps
                "force_threshold": 2,  # N
                # Tray local dimensions from tray.usda extent
                "tray_local_x_min": 0.0,
                "tray_local_x_max": 0.2,
                "tray_local_y_min": 0.0,
                "tray_local_y_max": 0.16,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()



@configclass
class VialsToTrayLeftEnvCfg(SO101TaskEnvCfg):
    """Configuration for the vials to tray environment."""

    scene: VialsToTrayLeftSceneCfg = VialsToTrayLeftSceneCfg()
    events: VialsToTrayLeftEventCfg = VialsToTrayLeftEventCfg()
    observations: VialsToTrayLeftObservationsCfg = VialsToTrayLeftObservationsCfg()



@configclass
class VialsToTrayLeftTerminationsCfg:
    """Termination terms for the vials to tray evaluation task."""

    time_out = DoneTerm(
        func=time_out,
        time_out=True,
    )

    success = DoneTerm(
        func=vial_placed_on_tray_termination,
        time_out=False,  # This is a success termination, not a timeout
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
            "vials": ["vial_1", "vial_2", "vial_3"],
            "tray_name": "tray_left",
            "max_vial_z": 0.12,  # vial placed if z < 12cm (tray surface ~9cm)
            "warmup_steps": 30,
            "grasp_history_window": 20,
            "force_threshold": 2,  # N
            "tray_local_x_min": 0.0,
            "tray_local_x_max": 0.2,
            "tray_local_y_min": 0.0,
            "tray_local_y_max": 0.16,
        },
    )


@configclass
class VialsToTrayLeftEvalEnvCfg(VialsToTrayLeftEnvCfg):
    scene: VialsToTrayLeftSceneCfg = VialsToTrayLeftSceneCfg()
    terminations: VialsToTrayLeftTerminationsCfg = VialsToTrayLeftTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 400 / 60.0