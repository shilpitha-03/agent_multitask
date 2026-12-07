"""tools/pick_cube.py planning + execution logic on a saved capture, with a fake arm. No robot, no API."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from skills.geometry import CameraModel, load_kinematics, rotate_image
from skills.perception import Detection, locate
from skills.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "logs/pick/20261205_174357_yellow_cube"
pytestmark = pytest.mark.skipif(not (CAP / "detection.json").is_file(), reason="saved pick capture not available")

CFG = load_config()


@pytest.fixture(scope="module")
def env():
    kin = load_kinematics(CFG)
    sys.path.insert(0, str(CFG["calibration"]["classical_dir"]))
    sys.path.insert(0, str(ROOT / "tools"))
    import pick_cube as PC
    import pick_place as PP
    meta = json.loads((CAP / "capture.json").read_text())
    q6 = np.r_[meta["q_deg"], meta["gripper"]]
    det = Detection.from_dict(json.loads((CAP / "detection.json").read_text())["detection"])
    return PC, PP, kin, q6, det


def planner_for(PC, PP, kin, tz, **over):
    a = type("A", (), dict(dict(approach_mm=60.0, lift_mm=60.0, grasp_z_offset_mm=0.0, gripper_open=None,
                                gripper_closed=None, max_tilt_deg=None, speed=20.0, miss_below=None), **over))()
    pa = PC.planner_args(PP, 25.0, tz, a)
    return PP.Planner(kin, pa), pa


class FakeArm:
    """Records moves; the jaw stops at `object_jaw` when closing on an object (None = empty)."""

    def __init__(self, q6, object_jaw=None):
        self.q, self.object_jaw, self.moves, self.holds = np.array(q6, float), object_jaw, [], 0

    def q6(self):
        return self.q.copy()

    def move(self, path, speed, stop=None, **kw):
        self.moves.append([np.array(p, float) for p in path])
        self.q = np.array(path[-1], float)
        if self.object_jaw is not None and self.q[5] < self.object_jaw:
            self.q[5] = self.object_jaw                     # jaw blocked by the cube
        return True

    def wait_still(self, *a, **k):
        return 0.0

    def hold(self):
        self.holds += 1

    def disconnect(self):
        pass


class FakeStop:
    def __init__(self, answers=()):
        self.answers, self.flag, self.reason = list(answers), False, ""

    def clear(self):
        pass

    def requested(self):
        return False

    def prompt(self, msg, valid=None):
        return self.answers.pop(0)


def locate_at(det, q6, kin, tz):
    cam = CameraModel.from_config(CFG)
    rot = rotate_image(np.zeros((480, 640, 3), np.uint8), CFG["camera"]["rotation_for_claude"])
    return locate(det, q6[:5], cam, kin, CFG["camera"]["rotation_for_claude"], 0.025, tz / 1000, image_rot=rot)


@pytest.mark.parametrize("tz", [0.0, -3.4, -7.0])
def test_hover_reaches_target_and_returns(env, tz):
    PC, PP, kin, q6, det = env
    planner, pa = planner_for(PC, PP, kin, tz)
    loc = locate_at(det, q6, kin, tz)
    target = np.array([loc["xyz"][0], loc["xyz"][1], (tz + 25 + 10) / 1000])
    steps, problems, info = PC.plan_hover(planner, kin, pa, q6, target, loc["yaw"], 40.0)
    assert not problems
    T = kin.fk(steps[-1][1][-1][:5])
    np.testing.assert_allclose(T[:3, 3], target, atol=1e-3)           # IK within 1 mm
    assert PP.tilt_from_vertical_deg(T) < 5.5                           # planner allows tilt + 5 deg
    assert all(p[5] == pa.gripper_closed for p in steps[-1][1])         # jaws closed while hovering
    arm, row = FakeArm(q6), {}
    assert PC.run_steps(arm, FakeStop(), steps, 20, pa, row, kin) == "done"
    assert row["tcp_err_mm"] == [0.0, 0.0, 0.0]                          # fake arm tracks perfectly
    assert PC.run_steps(arm, FakeStop(), info["back"], 20, pa, {}, kin) == "done"
    np.testing.assert_allclose(arm.q6(), q6)                            # back at the look pose


def test_hover_target_moves_with_table_z(env):
    PC, PP, kin, q6, det = env
    xy = {tz: np.array(locate_at(det, q6, kin, tz)["xyz"][:2]) * 1000 for tz in (0.0, -7.0)}
    assert 4.0 < np.linalg.norm(xy[-7.0] - xy[0.0]) < 10.0              # ~1 mm per mm at this view


def test_paths_never_jump(env):
    """Every step starts where the previous one ended (joint distance per waypoint < 25 deg)."""
    PC, PP, kin, q6, det = env
    planner, pa = planner_for(PC, PP, kin, 0.0)
    loc = locate_at(det, q6, kin, 0.0)
    steps, problems, info = PC.plan_pick(PP, planner, kin, pa, q6, loc["xyz"][:2], loc["yaw"], 40.0)
    assert not problems
    prev = q6
    for desc, path, kind in steps + PC.put_back_steps(info, q6):
        for i, q in enumerate(path):
            # the approach (and its mirror, the first waypoint back to the look pose) is one joint move
            if kind != "approach" and not (desc == "Back to the look pose" and i == 0):
                assert np.max(np.abs(np.asarray(q[:5]) - prev[:5])) < 25, kind
            prev = np.asarray(q)
    np.testing.assert_allclose(prev, q6)


@pytest.mark.parametrize("object_jaw,expect", [(20.0, "lifted"), (None, "missed")])
def test_pause_then_close(env, object_jaw, expect):
    PC, PP, kin, q6, det = env
    planner, pa = planner_for(PC, PP, kin, 0.0)
    loc = locate_at(det, q6, kin, 0.0)
    steps, _, _ = PC.plan_pick(PP, planner, kin, pa, q6, loc["xyz"][:2], loc["yaw"], 40.0)
    arm, row = FakeArm(q6, object_jaw), {}
    res = PC.run_steps(arm, FakeStop([""]), steps, 20, pa, row, kin, pause_before_close=True)
    assert res == expect
    assert row["grip_after_close"] == (20.0 if object_jaw else pa.gripper_closed)
    assert "tcp_err_mm" in row and "target_mm" in row


def test_pause_then_back_up(env):
    PC, PP, kin, q6, det = env
    planner, pa = planner_for(PC, PP, kin, 0.0)
    loc = locate_at(det, q6, kin, 0.0)
    steps, _, info = PC.plan_pick(PP, planner, kin, pa, q6, loc["xyz"][:2], loc["yaw"], 40.0)
    arm = FakeArm(q6)
    assert PC.run_steps(arm, FakeStop(["u"]), steps, 20, pa, {}, kin, pause_before_close=True) == "aborted at grasp"
    np.testing.assert_allclose(arm.q6()[:5], info["pre_q"])            # back above the cube, jaws still open
    assert arm.q6()[5] == pa.gripper_open
    assert all(min(p[5] for p in m) == pa.gripper_open for m in arm.moves[1:])   # never closed


@pytest.mark.parametrize("jaw,miss_below,expect", [(3.6, None, "missed"), (3.6, 3.1, "lifted"), (2.7, 3.1, "missed")])
def test_miss_threshold(env, jaw, miss_below, expect):
    """A squeezed soft cube (3.6) counts as missed with the default 5, held with --miss-below 3.1."""
    PC, PP, kin, q6, det = env
    planner, pa = planner_for(PC, PP, kin, 0.0, miss_below=miss_below)
    loc = locate_at(det, q6, kin, 0.0)
    steps, _, _ = PC.plan_pick(PP, planner, kin, pa, q6, loc["xyz"][:2], loc["yaw"], 40.0)
    assert PC.run_steps(FakeArm(q6, jaw), FakeStop(), steps, 20, pa, {}, kin) == expect


# ------------------------------------------------------------------ full main() with the close-up look
class FakeCamera:
    """First grab = the saved look-pose frame; later grabs (close-up) = a blank frame."""
    grabs = 0

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def grab(self):
        FakeCamera.grabs += 1
        import cv2
        return cv2.imread(str(CAP / "raw.png")) if FakeCamera.grabs == 1 else np.zeros((480, 640, 3), np.uint8)


class ProjectingDetector:
    """Claude stand-in: answers with the projection of a world point into the arm's CURRENT view.
    1st call = the saved look-pose answer; later calls = `true_xy` (m) seen from where the arm is."""

    def __init__(self, arm, kin, det0, true_xy):
        self.arm, self.kin, self.det0, self.true_xy, self.calls = arm, kin, det0, np.asarray(true_xy), 0

    def detect(self, rot, query, desc=""):
        from skills.geometry import raw_to_rot
        self.calls += 1
        if self.calls == 1:
            return self.det0
        cam = CameraModel.from_config(CFG)
        Tbc = cam.T_base_cam(self.kin.fk(self.arm.q6()[:5]))
        uv = raw_to_rot(cam.project(np.array([[*self.true_xy, 0.025]]), Tbc)[0], -90, (640, 480))
        return Detection(query, True, [float(uv[0]), float(uv[1])], [uv[0] - 30, uv[1] - 30, uv[0] + 30, uv[1] + 30], 0.0, 0.9)


def run_main(env, monkeypatch, tmp_path, shift_mm, answers, extra=()):
    PC, PP, kin, q6, det = env
    import skills.arm, skills.hardware
    arm = FakeArm(q6, object_jaw=12.0)
    loc0 = locate_at(det, q6, kin, 0.0)
    true_xy = np.array(loc0["xyz"][:2]) + np.array(shift_mm) / 1000
    dets = {}
    monkeypatch.setattr(skills.arm, "attach_follower", lambda *a, **k: (arm, "fake arm"))
    monkeypatch.setattr(skills.hardware, "Camera", FakeCamera)
    monkeypatch.setattr(PC, "make_detector", lambda cfg: dets.setdefault("d", ProjectingDetector(arm, kin, det, true_xy)))
    monkeypatch.setattr(PC, "Stop", lambda: FakeStop(list(answers)))
    cfg = dict(CFG, logging=dict(CFG["logging"], dir=tmp_path))
    monkeypatch.setattr(PC, "load_config", lambda *a: cfg)
    FakeCamera.grabs = 0
    monkeypatch.setattr(sys, "argv", ["pick_cube.py", "--query", "yellow cube", "--no-stream", *extra])
    PC.main()
    row = json.loads(next(tmp_path.glob("pick/*/result.json")).read_text())[0]
    return arm, row, true_xy, kin


def grasp_xy(arm, kin):
    """Cube centre implied by the TCP at the moment the gripper closed (fixed jaw offset 18.5 mm)."""
    for i, m in enumerate(arm.moves):
        if i > 0 and len(m) == 1 and m[0][5] < 5:
            T = kin.fk(m[0][:5])
            jaw = T[:3, :3] @ np.array([-1.0, 0, 0])
            jaw[2] = 0
            return (T[:3, 3] + jaw / np.linalg.norm(jaw) * 0.0185)[:2]
    raise AssertionError("no close move")


def test_closeup_corrects_a_20mm_error(env, monkeypatch, tmp_path):
    arm, row, true_xy, kin = run_main(env, monkeypatch, tmp_path, (0, -20), ["go", "p"])
    assert row["outcome"] == "picked, put back"
    assert abs(row["correction_mm"] - 20) < 1.5
    np.testing.assert_allclose(grasp_xy(arm, kin), true_xy, atol=1.5e-3)   # grasped where the close-up saw it
    np.testing.assert_allclose(arm.q6()[:5], env[3][:5], atol=1e-6)       # back at the look pose


def test_closeup_too_large_goes_back(env, monkeypatch, tmp_path):
    arm, row, _, _ = run_main(env, monkeypatch, tmp_path, (0, -60), ["go"])
    assert row["outcome"] == "close-up: correction too large"
    assert all(min(p[5] for p in m) > 5 for m in arm.moves)                # never closed
    np.testing.assert_allclose(arm.q6()[:5], env[3][:5], atol=1e-6)


def test_hover_uses_closeup(env, monkeypatch, tmp_path):
    arm, row, true_xy, kin = run_main(env, monkeypatch, tmp_path, (5, -20), ["go", ""], ["--hover-only", "--hover-mm", "15"])
    assert row["outcome"] == "hovered"
    assert abs(row["correction_mm"] - np.hypot(5, 20)) < 1.5
    hover = next(m for m in arm.moves if np.isclose(kin.fk(m[-1][:5])[2, 3], 0.040, atol=1e-3))
    np.testing.assert_allclose(kin.fk(hover[-1][:5])[:2, 3], true_xy, atol=1.5e-3)


# ------------------------------------------------------------------ live camera page
def test_camera_window_gets_fixed_size_frames_and_grab_is_fresh():
    import time
    from skills.stream import CameraStream

    class FakeCap:
        def __init__(self):
            self.n = 0

        def read(self):
            import time
            time.sleep(0.005)
            self.n += 1
            f = np.zeros((480, 640, 3), np.uint8)
            f[:, :, 1] = self.n % 256                       # frame counter in the green channel
            return True, f

    class Sink:                                              # stands in for ffplay's stdin
        def __init__(self):
            self.frames = []

        def write(self, b):
            self.frames.append(len(b))

    cap, sink = FakeCap(), Sink()
    with CameraStream({"width": 640, "height": 480}, rotation=-90, capture=cap, sink=sink) as s:
        n0 = cap.n
        f = s.grab()
        assert f.shape == (480, 640, 3) and int(f[0, 0, 1]) >= (n0 + 3) % 256   # exposed after the call
        s.set_status("testing")
        before = s.compose().shape
        s.show(np.zeros((640, 480, 3), np.uint8))
        img = s.compose()
        assert img.shape == before == (640 + 34, 480 + 6 + 480, 3)              # fixed size for raw video
        time.sleep(0.3)
        w, h = s.out_wh
        assert sink.frames and all(n == w * h * 3 for n in sink.frames)
