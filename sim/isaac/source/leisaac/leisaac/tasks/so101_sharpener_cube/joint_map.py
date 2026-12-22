"""Real SO101 units (so_follower use_degrees: degrees, gripper 0..100) <-> LeIsaac USD joint radians.

Same map as the MuJoCo twin (so101-sim/ (calibration workspace, not published) so101_sim/calibration.py) plus the small zero offsets between
the menagerie MJCF and the LeIsaac USD (both so101_new_calib), fitted from forward kinematics.
Constants live in assets/scenes/so101_sharpener_cube/real_robot.json.
"""

import json
import math
import os

import numpy as np
import torch
from leisaac.utils.constant import ASSETS_ROOT

_C = json.load(open(f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/real_robot.json"))
JOINTS = _C["joints"] + ["gripper"]
_SIGN = np.array(_C["sign"])
_SIM_OFF = np.array(_C["sim_offset_deg"])
_MID = np.array(_C["follower_mid_shift_deg"])
_ISAAC_OFF = np.array(_C["isaac_offset_rad"])
_G0, _G1 = _C["grip_closed"], _C["grip_open"]
# v3 (opt-in, SO101_JOINTS=v3): Shilpitha's measured joint zeros, q_urdf = deg - offset (Phase 1 follow-up)
JOINTS_VERSION = os.environ.get("SO101_JOINTS", "v1")
_V3_OFF = np.array(_C["v3_urdf_offset_deg"])
JOINT_LIMITS_RAD = _C["joint_limits_rad"]
if JOINTS_VERSION == "v3":  # the real rest pose needs shoulder_lift -106 deg in v3 units (v1: -102)
    JOINT_LIMITS_RAD = dict(JOINT_LIMITS_RAD, shoulder_lift=[-1.9, 1.9])


def real_to_sim(deg) -> np.ndarray:
    """(..., 6) real units -> (..., 6) Isaac joint radians."""
    deg = np.asarray(deg, dtype=np.float64)
    out = np.empty_like(deg)
    if JOINTS_VERSION == "v3":
        out[..., :5] = np.deg2rad(deg[..., :5] - _V3_OFF) - _ISAAC_OFF
    else:
        out[..., :5] = np.deg2rad(_SIGN * (deg[..., :5] + _MID) + _SIM_OFF) - _ISAAC_OFF
    out[..., 5] = _G0 + np.clip(deg[..., 5], 0, 100) / 100 * (_G1 - _G0)
    return out


def sim_to_real(q) -> np.ndarray:
    """(..., 6) Isaac joint radians -> (..., 6) real units."""
    q = q.detach().cpu().numpy() if isinstance(q, torch.Tensor) else np.asarray(q, dtype=np.float64)
    out = np.empty_like(q, dtype=np.float64)
    if JOINTS_VERSION == "v3":
        out[..., :5] = np.rad2deg(q[..., :5] + _ISAAC_OFF) + _V3_OFF
    else:
        out[..., :5] = (np.rad2deg(q[..., :5] + _ISAAC_OFF) - _SIM_OFF) * _SIGN - _MID
    out[..., 5] = (q[..., 5] - _G0) / (_G1 - _G0) * 100
    return out.astype(np.float32)


def leader_normalized_to_real(joint_state: dict[str, float]) -> np.ndarray:
    """LeIsaac's SO101Leader reads RANGE_M100_100 (gripper RANGE_0_100); convert to LeRobot degrees with the
    leader calibration ranges (lerobot DEGREES mode: (raw - mid) * 360 / 4095)."""
    out = np.zeros(6)
    for i, j in enumerate(JOINTS[:5]):
        lo, hi = _C["leader_range"][j]
        out[i] = joint_state[j] * (hi - lo) / 200 * 360 / 4095
    out[5] = joint_state["gripper"]
    return out
