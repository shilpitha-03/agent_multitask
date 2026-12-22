"""Digital twin of the real SO101 sharpener/cube setup (dataset shilpitha-03/so101_sharpener_cube_lang).

Scene: assets/scenes/so101_sharpener_cube (built by scripts/build_so101_sharpener_cube_scene.py from the user's
photos). Frame: robot base at the env origin facing +x. One wrist camera, portrait 480x640, like the real robot.
"""

import math
import os

import isaaclab.sim as sim_utils
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from leisaac.assets.robots.lerobot import SO101_FOLLOWER_USD_JOINT_LIMLITS
from leisaac.utils.constant import ASSETS_ROOT
from leisaac.utils.env_utils import delete_attribute
from leisaac.utils.general_assets import parse_usd_and_create_subassets

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)
from . import mdp

WRIST_CAMERAS = {
    "v1": {"pos": (-0.00894, 0.06209, -0.04392), "rot": (-0.0497, -0.21707, -0.66657, 0.7114), "focal": 16.148},
    "v2": {"pos": (-0.01894, 0.05459, -0.04412), "rot": (0.02372, -0.26042, -0.66069, 0.70364), "focal": 17.437},
    # v3: Shilpitha's hand-eye calibration (ChArUco, 2026-10) in the gripper frame for joint map v3 (use with
    # SO101_JOINTS=v3). Isaac renders a wider centred pinhole (770x916, f = 500 px); the observation
    # term warps it to 480x640 with her lens model (strong barrel distortion), see wrist_camera_v3.npz and
    # sim/tools/make_v3_remap.py.
    "v3": {"pos": (-0.00549, 0.06853, -0.00317), "rot": (-0.15172, -0.17069, -0.6752, 0.70139), "focal": 13.6071,
           "width": 770, "height": 916,
           "remap": f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/wrist_camera_v3.npz"},
}
# v3b: v3 with only the camera position refined ([4.94, 12.2, 7.61] mm) on the real fixed-jaw silhouette and the
# grasp-tip object reprojection (even episodes): held-out objects 32 -> 18 px, jaw IoU 0.59 -> 0.84
# (so101-sim/ (calibration workspace, not published) validation/camera_v3b_fit.py, outputs/real2sim_validation/camera_v3b_fit.json).
WRIST_CAMERAS["v3b"] = dict(WRIST_CAMERAS["v3"], pos=(-0.00054, 0.08073, 0.00444))
# v3c (opt-in): v3b with the lens table rebuilt by sim/tools/make_v3c_remap.py. The v3 table
# tears at distorted radius 0.60 (full inverse inside, radial-only extension outside, 14 px jump); v3c keeps the
# inner region bit-identical and continues the full inverse outward (max step 2.15 px).
WRIST_CAMERAS["v3c"] = dict(WRIST_CAMERAS["v3b"], remap=f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/wrist_camera_v3c.npz")
WRIST_CAMERA_VERSION = os.environ.get("SO101_WRIST_CAMERA", "v1")
WRIST_CAMERA = WRIST_CAMERAS[WRIST_CAMERA_VERSION]
from .joint_map import JOINT_LIMITS_RAD, JOINTS as JOINT_NAMES, leader_normalized_to_real, real_to_sim, sim_to_real

from .appearance_profile import APPEARANCE
from .mat_profile import MAT_VERSION
from .placement import OBJECTS_VERSION

# SO101_MAT=v2 (twin v4): the mat follows the measured warp of the real board (mat_profile.py); v1 = flat (default)
# SO101_OBJECTS=v2 (twin v5): measured cup sizes and spacing, 2 g polystyrene cubes; v1 = as built (default)
SCENE_USD_PATH = (f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/scene" + ("" if MAT_VERSION == "v1" else f"_mat_{MAT_VERSION}")
                  + ("" if OBJECTS_VERSION == "v1" else f"_obj_{OBJECTS_VERSION}") + ".usd")

TASKS = [  # (instruction, object, container) exactly as in the real dataset
    ("Pick up the red cube and place it in the brown cup.", "red_cube", "brown_cup"),
    ("Pick up the yellow cube and place it in the brown cup.", "yellow_cube", "brown_cup"),
    ("Pick up the pencil sharpener and place it in the red cup.", "sharpener", "red_cup"),
]
# Real rest pose (so_follower degrees) every demonstration starts and ends in.
REST_POSE_REAL = (-5.85, 0.48, -0.7, 59.21, -0.31, 99.0)
# Feetech STS3215 position servo, as identified for the MuJoCo menagerie SO101 (kp 998 N m/rad, kv 2.73,
# 2.94 N m stall torque, armature 0.028, friction 0.052). The stock LeIsaac gains (17.8 / 0.6) are far softer
# than the real arm, so replayed demos lagged and missed grasps.
STS3215 = ImplicitActuatorCfg(
    joint_names_expr=[".*"], stiffness=998.22, damping=2.731, effort_limit_sim=2.94, velocity_limit_sim=10.0,
    armature=0.028, friction=0.052,
)
# Colour cast of the real wrist USB camera (fitted in the MuJoCo twin): white canvas -> mint.
WRIST_CAMERA_GAIN = (0.86, 1.151, 1.022)


@configclass
class SharpenerCubeSceneCfg(SingleArmTaskSceneCfg):
    scene: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene", spawn=sim_utils.UsdFileCfg(usd_path=SCENE_USD_PATH)
    )

    # Real wrist camera: landscape sensor mounted rotated 90 deg -> portrait 480x640, 66 deg across the short side.
    # Pose relative to the gripper link and field of view fitted against 160 real wrist frames in the MuJoCo twin
    # (so101-sim refine_camera.py, "camera_mount" in joint_offsets.json; overlap IoU 0.22 -> 0.44).
    # v2 (Phase 1 validation, opt-in with SO101_WRIST_CAMERA=v2): v1 projects the real objects ~60 px too high at
    # the survey pose. Refitted on grasp-tip <-> detected-object pairs (even episodes) plus the fixed jaw's silhouette;
    # held-out (odd episodes) median error 63 -> 19 px, jaw IoU 0.60 -> 0.66, back wall stationary across poses.
    # See so101-sim/ (calibration workspace, not published) validation/camera_joint_fit.py and outputs/real2sim_validation/camera_fit.json.
    wrist: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wrist_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=WRIST_CAMERA["pos"], rot=WRIST_CAMERA["rot"], convention="opengl"
        ),  # xyzw
        data_types=["rgb", "distance_to_image_plane"],  # depth drives the near-focus blur
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=WRIST_CAMERA["focal"], horizontal_aperture=20.955, clipping_range=(0.005, 5.0), lock_camera=True
        ),
        width=WRIST_CAMERA.get("width", 480),
        height=WRIST_CAMERA.get("height", 640),
        update_period=1 / 30.0,
    )

    # Room light falling into the open-backed canvas box: soft dome + a broad overhead panel. Intensities matched
    # to real wrist frames (wall vs mat brightness), see checks/tune_lights.py.
    light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Light",
        spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=1600.0),
    )
    ceiling_light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CeilingLight",
        spawn=sim_utils.DiskLightCfg(color=(1.0, 0.98, 0.95), intensity=2000.0, radius=0.25),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.0, 0.58)),
    )

    def __post_init__(self):
        super().__post_init__()
        delete_attribute(self, "front")


@configclass
class ObservationsCfg(SingleArmObservationsCfg):
    def __post_init__(self):
        super().__post_init__()
        delete_attribute(self.policy, "front")
        self.policy.wrist = ObsTerm(
            func=mdp.camera_rgb_with_cast,
            # colour cast + fixed-focus blur below 20 cm (real frames are smooth right under the jaws), fitted at
            # real poses with checks/tune_mat_blur.py
            params={"sensor_cfg": SceneEntityCfg("wrist"), "gain": WRIST_CAMERA_GAIN, "near_sigma": 2.0,
                    "remap": WRIST_CAMERA.get("remap")},
        )


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    success = DoneTerm(
        func=mdp.object_in_container,
        params={
            "object_cfg": SceneEntityCfg("red_cube"),
            "container_cfg": SceneEntityCfg("brown_cup"),
            "x_range": (-0.03, 0.03),
            "y_range": (-0.03, 0.03),
            "height_threshold": 0.045,
        },
    )


@configclass
class EventCfg:
    robot_color = EventTerm(
        func=mdp.set_material_color,
        mode="startup",
        params={"path_suffix": "Robot/Looks/material_a_3d_printed", "color": (0.78, 0.75, 0.64)},
    )
    joint_limits = EventTerm(func=mdp.set_joint_limits, mode="startup", params={"limits": JOINT_LIMITS_RAD})
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    place_objects = EventTerm(
        func=mdp.place_objects_realistic,  # see placement.py: real-demo band half the time, wider band otherwise
        mode="reset",
        params={"real_fraction": 0.5, "cup_jitter": 0.015},
    )
    # domain randomisation of lights, colours and camera exposure around the calibrated look (None = clean twin)
    appearance = EventTerm(func=mdp.randomize_appearance, mode="reset")


@configclass
class SharpenerCubeEnvCfg(SingleArmTaskEnvCfg):
    scene: SharpenerCubeSceneCfg = SharpenerCubeSceneCfg(env_spacing=4.0)
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    robot_name: str = "so_follower"  # LeRobot robot_type of the real dataset (recorded episodes must match)

    task_index: int = 0
    """Which of TASKS this env records (sets the instruction and the success check)."""
    task_description: str = TASKS[0][0]

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 40.0
        # real data is 30 Hz: one env step = one dataset frame; physics at 120 Hz for small-object contacts
        self.sim.dt = 1 / 120
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.scene.robot.actuators = {"sts3215": STS3215}
        self.dynamic_reset_gripper_effort_limit = False  # real servo torque limit instead of LeIsaac's heuristic
        self.viewer.eye = (-0.35, -0.45, 0.45)
        self.viewer.lookat = (0.25, 0.0, 0.05)

        # The stock USD's base frame sits 3.4 cm below and slightly off the menagerie base frame used for the scene
        # layout (fitted from forward kinematics of both models), and it faces -y: yaw +90 deg to face +x.
        self.scene.robot.init_state.pos = (0.01526, -0.02032, -0.03375)
        self.scene.robot.init_state.rot = (0.0, 0.0, 0.7071068, 0.7071068)  # xyzw
        # start in the real rest pose (clipped into the stock USD limits, which Isaac checks before the
        # startup event widens them)
        rest = real_to_sim(REST_POSE_REAL)
        self.scene.robot.init_state.joint_pos = {
            n: float(min(max(v, math.radians(SO101_FOLLOWER_USD_JOINT_LIMLITS[n][0])),
                         math.radians(SO101_FOLLOWER_USD_JOINT_LIMLITS[n][1])))
            for n, v in zip(JOINT_NAMES, rest)
        }
        parse_usd_and_create_subassets(SCENE_USD_PATH, self)
        # SO101_APPEARANCE=v2 (visual-fidelity stage): corrected nominal lights and scene materials, see
        # appearance_profile.py; v1 (default) keeps the look above unchanged
        if APPEARANCE is not None:
            dome, ceil = APPEARANCE["lights"]["dome"], APPEARANCE["lights"]["ceiling"]
            self.scene.light.spawn.intensity = float(dome["intensity"])
            self.scene.ceiling_light.spawn.intensity = float(ceil["intensity"])
            self.scene.ceiling_light.spawn.radius = float(ceil["radius"])
            self.scene.ceiling_light.init_state.pos = tuple(ceil["pos"])
            if "rot_xyzw" in ceil:  # Isaac Lab 3 quaternion order
                self.scene.ceiling_light.init_state.rot = tuple(ceil["rot_xyzw"])
            self.events.scene_materials = EventTerm(
                func=mdp.set_scene_materials, mode="startup",
                params={"materials": APPEARANCE.get("materials", {}), "textures": APPEARANCE.get("textures", {})})
            if "robot_color" in APPEARANCE:  # printed parts (the fixed jaw is in every wrist frame)
                self.events.robot_color.params["color"] = tuple(APPEARANCE["robot_color"])
        self.set_task(self.task_index)

    def use_teleop_device(self, teleop_device) -> None:
        super().use_teleop_device(teleop_device)
        # joint actions are absolute; Isaac Lab would add the default (rest) pose on top
        for term in (self.actions.arm_action, self.actions.gripper_action):
            if hasattr(term, "use_default_offset"):
                term.use_default_offset = False

    # --- real-robot units: leader teleop in and LeRobot frames out use the real so_follower degrees -------------
    def preprocess_device_action(self, action, teleop_device) -> torch.Tensor:
        if action.get("so101_leader") is None:
            return super().preprocess_device_action(action, teleop_device)
        q = real_to_sim(leader_normalized_to_real(action["joint_state"]))
        return torch.tensor(q, dtype=torch.float32, device=teleop_device.env.device).repeat(teleop_device.env.num_envs, 1)

    def build_lerobot_frame(self, episode_data, dataset_cfg) -> dict:
        frame = super().build_lerobot_frame(episode_data, dataset_cfg)
        obs = episode_data._data["obs"]
        frame["observation.state"] = sim_to_real(obs["joint_pos"][-1])
        if dataset_cfg.action_align:
            frame["action"] = sim_to_real(episode_data._data["actions"][-1])
        return frame

    def set_task(self, index: int) -> None:
        self.task_index = index
        self.task_description, obj, cup = TASKS[index]
        self.terminations.success.params["object_cfg"] = SceneEntityCfg(obj)
        self.terminations.success.params["container_cfg"] = SceneEntityCfg(cup)


@configclass
class SharpenerCubeYellowEnvCfg(SharpenerCubeEnvCfg):
    task_index: int = 1


@configclass
class SharpenerCubeSharpenerEnvCfg(SharpenerCubeEnvCfg):
    task_index: int = 2
