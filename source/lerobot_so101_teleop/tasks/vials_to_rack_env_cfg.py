import os
import numpy as np


import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg, ArticulationCfg, AssetBaseCfg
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
    reset_vials_rack,
    randomize_robot_color,
    any_vial_grasped,
    vial_placed_on_rack,
    vial_placed_on_rack_termination,
    time_out
)

from .so101_env_cfg import EventCfg
from .task_env_cfg import SO101TaskSceneCfg, SO101TaskEnvCfg, TaskEventCfg, TaskObservationsCfg
from .vials_to_tray_left_env_cfg import manipulation_object_base, vial

assets_path = os.path.dirname(os.path.abspath(assets.__file__))




rack = manipulation_object_base.replace()
rack.prim_path = "{ENV_REGEX_NS}/VialRack"
rack.spawn.usd_path = f"{assets_path}/usd/Vial_rack_simple.usda"
rack.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.2)

vial.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.02)
vial.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(angular_damping=100.0)
VIAL_SPAWN_Z = 0.05

@configclass
class VialsToRackLeftSceneCfg(SO101TaskSceneCfg):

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

    rack_left = rack.replace()
    rack_left.prim_path = "{ENV_REGEX_NS}/Rack_Left"
    rack_left.init_state.pos = (0.18, 0.08, 0.06)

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

    sky_light = AssetBaseCfg(
        prim_path="/World/sky_light",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            visible_in_primary_ray=False,
        ),
    )




@configclass
class VialsToRackLeftLowDRSceneCfg(VialsToRackLeftSceneCfg):
    """Scene with HDRI dome light disabled."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sky_light.intensity = 0.0

@configclass
class VialsToRackLeftEventCfg(TaskEventCfg):
    """Configuration for events."""

    reset_vials_setup = EventTerm(
        func=reset_vials_rack,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack": "rack_left",
            "rack_pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "yaw": (-0.5, 0.5),
            },
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "roll": (-0.3, 0.3),
                "yaw": (0.0, 0.0),
            },
            "fixed_vial_z": 0.05,
        },
    )


@configclass
class VialsToRackLeftEventLowDRCfg(EventCfg):
    """Low domain randomization: only robot reset, fixed orange color, and vials setup. No lighting, mat, or camera randomization."""

    reset_set_robot_visual_material = EventTerm(
        func=randomize_robot_color,
        mode="reset",
        params={
            "color_names": ["orange"],
        },
    )
    reset_vials_setup = EventTerm(
        func=reset_vials_rack,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack": "rack_left",
            "rack_pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "yaw": (-0.5, 0.5),
            },
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "roll": (-0.3, 0.3),
                "yaw": (0.0, 0.0),
            },
            "fixed_vial_z": 0.05,
        },
    )


@configclass
class VialsToRackLeftEvalEventCfg(VialsToRackLeftEventCfg):
    """Eval events: no vial is pre-placed in the rack at reset."""

    reset_vials_setup = EventTerm(
        func=reset_vials_rack,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack": "rack_left",
            "rack_pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "yaw": (-0.5, 0.5),
            },
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "roll": (-0.3, 0.3),
                "yaw": (0.0, 0.0),
            },
            "fixed_vial_z": 0.05,
            "rack_placement_prob": 0.0,
        },
    )


@configclass
class VialsToRackLeftEvalEventLowDRCfg(VialsToRackLeftEventLowDRCfg):
    """Low-DR eval events: no vial is pre-placed in the rack at reset."""

    reset_vials_setup = EventTerm(
        func=reset_vials_rack,
        mode="reset",
        params={
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack": "rack_left",
            "rack_pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "yaw": (-0.5, 0.5),
            },
            "pose_range": {
                "x": (-0.04, 0.04),
                "y": (-0.01, 0.01),
                "roll": (-0.3, 0.3),
                "yaw": (0.0, 0.0),
            },
            "fixed_vial_z": 0.05,
            "rack_placement_prob": 0.0,
        },
    )


@configclass
class VialsToRackLeftObservationsCfg(TaskObservationsCfg):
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
            func=vial_placed_on_rack,
            params={
                "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
                "vials": ["vial_1", "vial_2", "vial_3"],
                "rack_name": "rack_left",
                "warmup_steps": 30,
                "grasp_history_window": 20,
                "force_threshold": 2,  # N
                # The vial must have been lifted while grasped; pushing alone is not enough
                "min_lift_height": 0.10,  # 10 cm world Z
                # Rack local dimensions from Vial_rack_simple.usda extent
                "rack_local_x_min": 0.0,
                "rack_local_x_max": 0.12,
                "rack_local_y_min": 0.0,
                "rack_local_y_max": 0.12,
                # Slot entry at local z=0.1; vial center must be below this
                "rack_local_z_max": 0.1,
                # abs(vial_up_z) must exceed this (vial is vertical, not on its side)
                "vertical_threshold": 0.7,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    subtask_terms: SubtaskCfg = SubtaskCfg()



@configclass
class VialsToRackLeftEnvCfg(SO101TaskEnvCfg):
    """Configuration for the vials to tray environment."""

    scene: VialsToRackLeftSceneCfg = VialsToRackLeftSceneCfg()
    events: VialsToRackLeftEventCfg = VialsToRackLeftEventCfg()
    observations: VialsToRackLeftObservationsCfg = VialsToRackLeftObservationsCfg()



@configclass
class VialsToRackLeftTerminationsCfg:
    """Termination terms for the vials to tray evaluation task."""

    time_out = DoneTerm(
        func=time_out,
        time_out=True,
    )

    success = DoneTerm(
        func=vial_placed_on_rack_termination,
        time_out=False,
        params={
            "contact_sensor_cfg": SceneEntityCfg("contact_grasp"),
            "vials": ["vial_1", "vial_2", "vial_3"],
            "rack_name": "rack_left",
            "warmup_steps": 30,
            "grasp_history_window": 20,
            "force_threshold": 2,  # N
            "min_lift_height": 0.10,  # 10 cm world Z
            "rack_local_x_min": 0.0,
            "rack_local_x_max": 0.12,
            "rack_local_y_min": 0.0,
            "rack_local_y_max": 0.12,
            "rack_local_z_max": 0.1,
            "vertical_threshold": 0.7,
        },
    )


@configclass
class VialsToRackLeftEvalEnvCfg(VialsToRackLeftEnvCfg):
    scene: VialsToRackLeftSceneCfg = VialsToRackLeftSceneCfg()
    events: VialsToRackLeftEvalEventCfg = VialsToRackLeftEvalEventCfg()
    terminations: VialsToRackLeftTerminationsCfg = VialsToRackLeftTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 450 / 60.0


@configclass
class VialsToRackLeftEvalLowDREnvCfg(VialsToRackLeftEvalEnvCfg):
    """Eval config with low domain randomization: no lighting or robot color changes on reset."""

    scene: VialsToRackLeftLowDRSceneCfg = VialsToRackLeftLowDRSceneCfg()
    events: VialsToRackLeftEvalEventLowDRCfg = VialsToRackLeftEvalEventLowDRCfg()
