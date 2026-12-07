"""Geometry tests. No robot, no camera, no API."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from skills.geometry import (CalibrationMismatch, CameraModel, load_kinematics, raw_to_rot, rot_to_raw,
                             rotate_image, rotated_size)
from skills.settings import load_config

CFG = load_config()
HE = Path(CFG["calibration"]["classical_dir"])
SAMPLES = HE / "data/handeye_samples.npz"


def look_at(cam_pos, target, up=(0, 0, 1)):
    """OpenCV camera pose in base (x right, y down, z forward) looking at target."""
    cam_pos, target = np.asarray(cam_pos, float), np.asarray(target, float)
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, y, z]), cam_pos
    return T


def look_down_pose(cam_pos, yaw=0.3, tilt=0.35):
    """Camera above cam_pos looking down, tilted forward (+x rotated by yaw) by `tilt` rad."""
    cam_pos = np.asarray(cam_pos, float)
    d = cam_pos[2] * np.tan(tilt)
    target = cam_pos + [d * np.cos(yaw), d * np.sin(yaw), -cam_pos[2]]
    return look_at(cam_pos, target)


# ------------------------------------------------------------------ rotation
@pytest.mark.parametrize("rotation", [0, 90, -90, 180, 270])
def test_rotation_mapping_matches_cv2_rotate(rotation):
    W, H = 640, 480
    pts = np.array([[0, 0], [639, 0], [0, 479], [639, 479], [123, 77], [400, 300]])
    for u, v in pts:
        img = np.zeros((H, W), np.uint8)
        img[v, u] = 255
        rot = rotate_image(img, rotation)
        assert (rot.shape[1], rot.shape[0]) == rotated_size((W, H), rotation)
        vr, ur = np.argwhere(rot == 255)[0]
        np.testing.assert_array_equal(raw_to_rot([u, v], rotation, (W, H)), [ur, vr])
        np.testing.assert_array_equal(rot_to_raw([ur, vr], rotation, (W, H)), [u, v])


def test_rotation_minus90_is_lerobot_rotate_270():
    # LeRobot: rotation -90 == Cv2Rotation.ROTATE_270 -> cv2.ROTATE_90_COUNTERCLOCKWISE
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(rotate_image(img, -90), cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))


# ------------------------------------------------------------------ plane intersection
def test_plane_intersection_synthetic_no_distortion():
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    cam = CameraModel(K, np.zeros(5), np.eye(4))
    T = look_down_pose([0.15, -0.02, 0.30])
    P = np.array([[0.25, 0.05, 0.025], [0.20, -0.06, 0.025]])
    uv = cam.project(P, T)
    assert np.all((uv >= 0) & (uv < [640, 480]))
    back = cam.intersect_plane(uv, T, 0.025)
    np.testing.assert_allclose(back, P, atol=1e-9)


def test_plane_intersection_with_real_distortion():
    c = CFG["calibration"]
    cam = CameraModel(np.load(c["intrinsics"]), np.load(c["distortion"]), np.eye(4))
    T = look_down_pose([0.15, 0.0, 0.25])
    P = np.array([[0.22, 0.03, 0.025]])
    back = cam.intersect_plane(cam.project(P, T), T, 0.025)
    np.testing.assert_allclose(back, P, atol=2e-4)       # undistortPoints is iterative


def test_ray_pointing_up_misses():
    cam = CameraModel(np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]]), np.zeros(5), np.eye(4))
    T = np.eye(4)
    T[:3, 3] = [0, 0, 0.3]                               # optical axis = +z base: looks up
    assert np.isnan(cam.intersect_plane([[320, 240]], T, 0.0)).all()


def test_matches_classical_ray_to_plane():
    """Same numbers as pick_place.Perception.ray_to_plane (the classical pipeline)."""
    import sys
    sys.path.insert(0, str(HE))
    PP = pytest.importorskip("pick_place")
    c = CFG["calibration"]
    K, D = np.load(c["intrinsics"]), np.load(c["distortion"])
    perc = PP.Perception.__new__(PP.Perception)
    perc.K, perc.D, perc.table_z = K, D, 0.0
    cam = CameraModel(K, D, np.eye(4))
    T = look_down_pose([0.12, 0.04, 0.28], yaw=-0.5, tilt=0.5)
    for uv in ([100.0, 50.0], [320.0, 240.0], [600.5, 400.25]):
        np.testing.assert_allclose(cam.intersect_plane([uv], T, 0.025)[0], perc.ray_to_plane(uv, T, 0.025),
                                   atol=1e-12)


# ------------------------------------------------------------------ real calibration data
@pytest.fixture(scope="module")
def kin():
    return load_kinematics(CFG)


@pytest.mark.skipif(not SAMPLES.is_file(), reason="hand-eye samples not available")
def test_fk_reproduces_handeye_samples(kin):
    d = np.load(SAMPLES, allow_pickle=True)
    for q, T in zip(d["joints_lerobot_deg"], d["T_base_gripper"]):
        np.testing.assert_allclose(kin.fk(q), T, atol=1e-9)


@pytest.mark.skipif(not SAMPLES.is_file(), reason="hand-eye samples not available")
def test_full_chain_on_handeye_board(kin):
    """Real data, full locate() chain: the board origin's pixel (from the stored ChArUco pose)
    -> FK(q) @ T_gripper_camera -> plane intersection. The board was fixed, so every sample must
    give the same base-frame point. Error here = hand-eye + FK + intrinsics, no Claude."""
    d = np.load(SAMPLES, allow_pickle=True)
    cam = CameraModel.from_config(CFG)
    Tb = np.array([G @ cam.T_ee_cam @ C for G, C in zip(d["T_base_gripper"], d["T_camera_charuco"])])
    ref = Tb[:, :3, 3].mean(axis=0)
    errs = []
    for q, C in zip(d["joints_lerobot_deg"], d["T_camera_charuco"]):
        rvec, _ = cv2.Rodrigues(C[:3, :3])
        uv, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, C[:3, 3], cam.K, cam.D)
        P = cam.intersect_plane(uv.reshape(1, 2), cam.T_base_cam(kin.fk(q)), ref[2])[0]
        errs.append(np.linalg.norm(P[:2] - ref[:2]) * 1000)
    errs = np.array(errs)
    print(f"board origin re-located from {len(errs)} views: mean {errs.mean():.1f} mm, max {errs.max():.1f} mm")
    assert errs.mean() < 6.0 and errs.max() < 15.0


def test_offset_change_is_refused(tmp_path):
    man = json.loads(Path(CFG["calibration"]["manifest"]).read_text())
    man["joint_offsets_deg_at_calibration"][1] += 1.0
    f = tmp_path / "m.json"
    f.write_text(json.dumps(man))
    cfg = {**CFG, "calibration": {**CFG["calibration"], "manifest": f}}
    with pytest.raises(CalibrationMismatch):
        load_kinematics(cfg)


def test_kinematic_urdf_matches_original(kin):
    import so101_kinematics as SK
    orig = SK.SO101Kinematics(urdf_path=str(SK.DEFAULT_URDF))
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.uniform([-100, 20, -170, -80, -150], [100, 190, 0, 80, 150])
        np.testing.assert_allclose(kin.fk(q), orig.fk(q), atol=1e-12)
