"""The Isaac twin's numpy modules (joint map, kinematics, placement constants), loaded from the Windows repo
without Isaac, plus the calibrated wrist-camera model in the twin's env frame.

The camera is the twin's TiledCamera: attached to the gripper body with the offset in sharpener_cube_env_cfg.py
(OpenGL convention: looks along -Z, +Y up), pinhole 480x640 portrait, focal 16.148 mm, aperture 20.955 mm.
"""

import importlib.util
from pathlib import Path
import json
import sys
import types

import numpy as np

TASK_DIR = str(Path(__file__).resolve().parents[1] / "isaac/source/leisaac/leisaac/tasks/so101_sharpener_cube") + "/"
FRAMES_JSON = str(Path(__file__).resolve().parent / "so101_frames.json")  # joint frames of the LeIsaac SO101 USD
ASSETS = str(Path(__file__).resolve().parents[1] / "isaac/assets")

for _name in ("leisaac", "leisaac.utils"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_c = types.ModuleType("leisaac.utils.constant")
_c.ASSETS_ROOT = ASSETS
sys.modules.setdefault(_c.__name__, _c)
_pkg = types.ModuleType("tw")
_pkg.__path__ = [TASK_DIR]
sys.modules.setdefault("tw", _pkg)


def _load(name):
    if f"tw.{name}" in sys.modules:
        return sys.modules[f"tw.{name}"]
    spec = importlib.util.spec_from_file_location(f"tw.{name}", TASK_DIR + f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


joint_map = _load("joint_map")
kinematics = _load("kinematics")
placement = _load("placement")
mat_profile = _load("mat_profile")  # twin v4: SO101_MAT=v2 = measured mat warp (v1 flat)


def to_mat(cam, state, uv, z_above):
    """Pixel rays intersected with the mat surface raised by z_above (an object's centre height): the twin's mat
    profile (flat for SO101_MAT=v1, then identical to cam.to_plane). Fixed-point iteration on x."""
    p = cam.to_plane(state, uv, z_above)
    if mat_profile.MAT_VERSION == "v1":
        return p
    for _ in range(4):
        z = z_above + mat_profile.lift(np.nan_to_num(p[:, 0]))
        c, d = cam.rays(state, uv)
        p = c + ((z - c[2]) / d[:, 2])[:, None] * d
    return p


def make_kin():
    K = kinematics.SO101Kinematics.__new__(kinematics.SO101Kinematics)
    K.frames = [(np.array(p), np.array(R)) for p, R in json.load(open(FRAMES_JSON))]
    K.R_root = kinematics._rz(kinematics.ROBOT_YAW)
    return K


def quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


CAM_POS = np.array([-0.00894, 0.06209, -0.04392])  # in the gripper body frame (sharpener_cube_env_cfg.py)
CAM_ROT = quat_xyzw_to_R((-0.0497, -0.21707, -0.66657, 0.7114))
W, H = 480, 640
FX = FY = 16.148 / 20.955 * W
CX, CY = W / 2, H / 2


def rotvec_to_R(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


class WristCamera:
    """mount: optional correction {"dpos": gripper-frame metres, "drot": camera-frame rotation vector (rad),
    "fscale": focal multiplier, "k1": radial distortion on normalised coords}. None = the twin's current camera."""

    def __init__(self, kin=None, mount=None):
        self.kin = kin or make_kin()
        mount = mount or {}
        self.cam_pos = CAM_POS + np.asarray(mount.get("dpos", np.zeros(3)), float)
        self.cam_rot = CAM_ROT @ rotvec_to_R(mount.get("drot", np.zeros(3)))
        self.fx = self.fy = FX * float(mount.get("fscale", 1.0))
        self.k1 = float(mount.get("k1", 0.0))

    def pose(self, state_real_deg):
        """Camera position and rotation (columns: right, up, back) in the env frame for a real-degree state."""
        q = joint_map.real_to_sim(np.append(np.asarray(state_real_deg, float)[:5], 50.0))[:5]
        p, R = self.kin.fk(q)  # jaw tip and gripper rotation
        p_g = p - R @ kinematics.TIP_OFFSET  # gripper body origin
        return p_g + R @ self.cam_pos, R @ self.cam_rot

    def rays(self, state, uv):
        """Unit rays in the env frame through pixels uv (N, 2) (u right, v down)."""
        c, R = self.pose(state)
        uv = np.atleast_2d(uv).astype(float)
        xd, yd = (uv[:, 0] - CX) / self.fx, -(uv[:, 1] - CY) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(20):  # undistort: xd = x (1 + k1 r^2)
            s = 1 + self.k1 * (x * x + y * y)
            x, y = xd / s, yd / s
        d = np.stack([x, y, -np.ones(len(uv))], 1)
        d = d @ R.T
        return c, d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_plane(self, state, uv, z):
        """Intersections of pixel rays with the horizontal plane at height z (env frame)."""
        c, d = self.rays(state, uv)
        s = (z - c[2]) / d[:, 2]
        return c + s[:, None] * d

    def project(self, state, pts):
        """Pixels of env-frame points (N, 3); NaN behind the camera."""
        c, R = self.pose(state)
        p = (np.atleast_2d(pts) - c) @ R  # camera frame
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = p[:, 0] / -p[:, 2], p[:, 1] / -p[:, 2]
            s = 1 + self.k1 * (x * x + y * y)
            u = CX + self.fx * x * s
            v = CY - self.fy * y * s
        bad = p[:, 2] >= 0
        u[bad] = v[bad] = np.nan
        return np.stack([u, v], 1)


class WristCameraV3:
    """Camera v3 (Phase 1 follow-up): Shilpitha's ChArUco intrinsics (OpenCV k1 k2 p1 p2 k3, landscape 640x480 sensor,
    dataset frames rotated 90 deg CCW to portrait) and her hand-eye pose, in the twin gripper frame for joint map v3.
    Same interface as WristCamera (pose / rays / to_plane / project; portrait pixels u right, v down).
    Use with SO101_JOINTS=v3 (asserted), since the hand-eye pose is relative to her joint zeros."""

    ASSETS_DIR = __import__("pathlib").Path(__file__).resolve().parents[1] / "assets" / "wrist_intrinsics_shilpitha"

    def __init__(self, kin=None, variant="v3"):
        import cv2  # noqa: F401
        assert joint_map.JOINTS_VERSION == "v3", "camera v3 needs SO101_JOINTS=v3"
        self.kin = kin or make_kin()
        c = json.load(open(self.ASSETS_DIR / "camera_v3_twin_frame.json"))
        self.cam_pos, self.cam_rot = np.array(c["pos"]), np.array(c["R_gl"])
        if variant == "v3b":  # position refined on the jaw silhouette + objects (validation/camera_v3b_fit.py)
            fit = self.ASSETS_DIR.parents[1] / "outputs" / "real2sim_validation" / "camera_v3b_fit.json"
            self.cam_pos = np.array(json.load(open(fit))["v3b"]["pos"])
        self.K = np.load(self.ASSETS_DIR / "camera_matrix.npy")
        self.D = np.load(self.ASSETS_DIR / "dist_coeffs.npy")
        self.fx = self.fy = float(self.K[0, 0])
        # the radial polynomial folds back at r ~ 0.95 (normalised); beyond it projection is meaningless. The image
        # corners lie past the fold (her calibration had no board data there), so rays there are approximate.
        k1, k2, _, _, k3 = self.D.ravel()[:5]
        r = np.linspace(0, 3, 30001)
        rd = r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)
        self.r_max = float(r[np.argmax(np.diff(rd) < 0)])

    pose = WristCamera.pose

    def _cam_dirs(self, uv):
        import cv2
        uv = np.atleast_2d(uv).astype(float)
        land = np.stack([639.0 - uv[:, 1], uv[:, 0]], 1).reshape(-1, 1, 2)
        n = cv2.undistortPoints(land, self.K, self.D).reshape(-1, 2)  # OpenCV landscape: x right, y down
        return np.stack([n[:, 1], n[:, 0], -np.ones(len(n))], 1)  # portrait OpenGL: x right, y up, z back

    def rays(self, state, uv):
        c, R = self.pose(state)
        d = self._cam_dirs(uv) @ R.T
        return c, d / np.linalg.norm(d, axis=1, keepdims=True)

    to_plane = WristCamera.to_plane

    def project(self, state, pts):
        import cv2
        c, R = self.pose(state)
        p = (np.atleast_2d(pts) - c) @ R  # portrait OpenGL camera frame
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.hypot(p[:, 0], p[:, 1]) / -p[:, 2]
        bad = (p[:, 2] >= 0) | ~(r <= self.r_max)
        # portrait GL -> OpenCV landscape camera: x_l = Y_gl, y_l = X_gl, z_l = -Z_gl
        pl = np.stack([p[:, 1], p[:, 0], -p[:, 2]], 1)
        pl[bad] = [0, 0, 1]
        land, _ = cv2.projectPoints(pl.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)
        land = land.reshape(-1, 2)
        uv = np.stack([land[:, 1], 639.0 - land[:, 0]], 1)
        uv[bad] = np.nan
        return uv
