"""Camera geometry: image rotation <-> raw pixels, back-projection, ray/plane intersection.

Frames and units
  * raw image: the 640x480 frame the intrinsics were calibrated on (u right, v down, px)
  * rotated image: what Claude sees (rotation_for_claude), size swapped for +-90
  * camera: OpenCV (x right, y down, z forward), metres
  * base: robot base_link, metres; T_base_cam = FK(q) @ T_gripper_camera
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- rotation
_CV_ROT = {90: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_COUNTERCLOCKWISE,
           270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, -180: cv2.ROTATE_180}


def _norm_rot(rotation: int) -> int:
    r = int(rotation) % 360
    if r not in (0, 90, 180, 270):
        raise ValueError(f"rotation must be a multiple of 90, got {rotation}")
    return r   # 270 == -90 (counter-clockwise)


def rotate_image(img: np.ndarray, rotation: int) -> np.ndarray:
    """Same operation as LeRobot's camera `rotation` (90 = clockwise, -90 = counter-clockwise)."""
    r = _norm_rot(rotation)
    return img.copy() if r == 0 else cv2.rotate(img, _CV_ROT[r if r != 270 else -90])


def rotated_size(raw_wh: tuple[int, int], rotation: int) -> tuple[int, int]:
    w, h = raw_wh
    return (h, w) if _norm_rot(rotation) in (90, 270) else (w, h)


def raw_to_rot(uv, rotation: int, raw_wh: tuple[int, int]) -> np.ndarray:
    """Raw pixel(s) -> pixel(s) in the rotated image. uv: (..., 2)."""
    uv = np.asarray(uv, float)
    u, v = uv[..., 0], uv[..., 1]
    W, H = raw_wh
    r = _norm_rot(rotation)
    if r == 0:
        out = (u, v)
    elif r == 270:                      # counter-clockwise
        out = (v, W - 1 - u)
    elif r == 90:                       # clockwise
        out = (H - 1 - v, u)
    else:
        out = (W - 1 - u, H - 1 - v)
    return np.stack(out, axis=-1)


def rot_to_raw(uv, rotation: int, raw_wh: tuple[int, int]) -> np.ndarray:
    """Pixel(s) in the rotated image -> raw pixel(s). Exact inverse of raw_to_rot."""
    uv = np.asarray(uv, float)
    ur, vr = uv[..., 0], uv[..., 1]
    W, H = raw_wh
    r = _norm_rot(rotation)
    if r == 0:
        out = (ur, vr)
    elif r == 270:
        out = (W - 1 - vr, ur)
    elif r == 90:
        out = (vr, H - 1 - ur)
    else:
        out = (W - 1 - ur, H - 1 - vr)
    return np.stack(out, axis=-1)


# ---------------------------------------------------------------- camera model
class CameraModel:
    """Calibrated wrist camera: intrinsics K, D (raw frame) and hand-eye T_ee_cam."""

    def __init__(self, K, D, T_ee_cam, raw_wh=(640, 480)):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.D = np.asarray(D, float).ravel()
        self.T_ee_cam = np.asarray(T_ee_cam, float).reshape(4, 4)
        self.raw_wh = tuple(int(x) for x in raw_wh)

    @classmethod
    def from_config(cls, cfg: dict) -> "CameraModel":
        c = cfg["calibration"]
        return cls(np.load(c["intrinsics"]), np.load(c["distortion"]), np.load(c["hand_eye"]),
                   (cfg["camera"]["width"], cfg["camera"]["height"]))

    def T_base_cam(self, T_base_ee: np.ndarray) -> np.ndarray:
        return np.asarray(T_base_ee, float) @ self.T_ee_cam

    def rays(self, uv_raw, T_base_cam):
        """Undistorted rays through raw pixels. Returns (origin (3,), directions (N,3)) in base.
        Directions have z_cam = 1 (not normalised), like pick_place.Perception.ray_to_plane."""
        uv = np.asarray(uv_raw, np.float64).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(uv, self.K, self.D).reshape(-1, 2)
        d_cam = np.c_[xy, np.ones(len(xy))]
        return T_base_cam[:3, 3].copy(), (T_base_cam[:3, :3] @ d_cam.T).T

    def intersect_plane(self, uv_raw, T_base_cam, z_plane: float) -> np.ndarray:
        """Intersect rays through raw pixels with the horizontal plane z = z_plane (base frame).
        Returns (N,3); rows are NaN where the ray points up or the plane is behind the camera."""
        o, d = self.rays(uv_raw, T_base_cam)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z_plane - o[2]) / d[:, 2]
        P = o + s[:, None] * d
        P[(d[:, 2] > -1e-3) | ~(s > 0)] = np.nan
        return P

    def project(self, P_base, T_base_cam) -> np.ndarray:
        """Base-frame points (N,3) -> raw pixels (N,2), with lens distortion."""
        T_cam_base = np.linalg.inv(T_base_cam)
        rvec, _ = cv2.Rodrigues(T_cam_base[:3, :3])
        uv, _ = cv2.projectPoints(np.asarray(P_base, np.float64).reshape(-1, 1, 3), rvec,
                                  T_cam_base[:3, 3], self.K, self.D)
        return uv.reshape(-1, 2)


# ---------------------------------------------------------------- kinematics
class CalibrationMismatch(RuntimeError):
    pass


def load_kinematics(cfg: dict):
    """SO101Kinematics from the user's so101_kinematics.py (offsets live there), on the
    kinematics-only URDF copy, EE = gripper_frame_link, tip offset 0 (= hand-eye frame).
    Refuses if the joint offsets changed since the hand-eye calibration."""
    c = cfg["calibration"]
    kdir = str(c["kinematics_dir"])
    if kdir not in sys.path:
        sys.path.insert(0, kdir)
    import so101_kinematics as SK  # noqa: E402

    man_path = Path(c["manifest"])
    if man_path.is_file():
        man = json.loads(man_path.read_text())
        ref = np.array(man["joint_offsets_deg_at_calibration"])
        if np.max(np.abs(ref - SK.JOINT_OFFSETS_DEG)) > 1e-6:
            raise CalibrationMismatch(
                f"JOINT_OFFSETS_DEG in {SK.__file__} = {SK.JOINT_OFFSETS_DEG} differ from the offsets at "
                f"hand-eye calibration {ref}: T_gripper_camera is stale. Recalibrate or restore the offsets.")
        if c.get("ee_frame", "gripper_frame_link") != man["ee_frame"]:
            raise CalibrationMismatch(f"ee_frame {c.get('ee_frame')} != calibrated frame {man['ee_frame']}")
    return SK.SO101Kinematics(urdf_path=str(c["urdf"]), tcp_frame=c.get("ee_frame", "gripper_frame_link"),
                              tip_offset_m=0.0)
