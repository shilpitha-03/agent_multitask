"""skills/api.py with a fake arm, fake camera and fake Claude (no robot, no camera, no API).

Scene: the saved look-pose capture of logs/pick/20261205_174357_yellow_cube (the yellow cube),
cups at made-up but reachable positions."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from skills import api, motion
from skills.geometry import CameraModel, load_kinematics, raw_to_rot
from skills.perception import Detection
from skills.session import DryArm, Session, SkillError, SkillStopped
from skills.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "logs/pick/20261205_174357_yellow_cube"
pytestmark = pytest.mark.skipif(not (CAP / "detection.json").is_file(), reason="saved pick capture not available")

CFG = load_config()
BROWN = {"xy_mm": [110.0, 170.0], "rim_height_mm": 70.0}
RED = {"xy_mm": [120.0, -170.0], "rim_height_mm": 80.0}


class FakeArm:
    """Records moves; the jaw stops at object_jaw when closing on an object (None = closes on nothing).
    stop_on_move=k: the k-th move() raises pick_place.Stopped (as Enter / Ctrl+C would)."""

    def __init__(self, q6, object_jaw=12.0, stop_on_move=None, sag=None):
        self.q, self.object_jaw, self.moves, self.holds, self.sent = np.array(q6, float), object_jaw, [], 0, 0
        self.stop_on_move, self.sag, self.last_cmd = stop_on_move, sag, None

    def q6(self):
        """Measured joints: the commanded ones, plus sag(q) (a stretched-out arm hangs lower)."""
        return self.q.copy() + (self.sag(self.q) if self.sag is not None else 0)

    def move(self, path, speed, stop=None, **kw):
        if self.stop_on_move is not None and len(self.moves) == self.stop_on_move:
            import pick_place as PP
            self.hold()
            raise PP.Stopped("Enter pressed", 0)
        self.moves.append([np.array(p, float) for p in path])
        self.sent += len(path)
        self.q = np.array(path[-1], float)
        self.last_cmd = self.q.copy()
        if self.object_jaw is not None and self.q[5] < self.object_jaw:
            self.q[5] = self.object_jaw
        return True

    def wait_still(self, *a, **k):
        return 0.0

    def hold(self):
        self.holds += 1

    def disconnect(self):
        pass


class FakeConsole:
    flag, reason = False, ""

    def clear(self):
        pass

    def requested(self):
        return False

    def prompt(self, msg, valid=None):
        raise AssertionError("skills must never prompt")


class FakeClaude:
    """detect(): from the look pose = the saved answer; elsewhere = the true cube position projected into
    the arm's current view. ask(): canned verify / scene answers."""

    def __init__(self, session_ref, det0, true_xy, q_look, verify="yes"):
        self.s, self.det0, self.true_xy, self.verify, self.calls = session_ref, det0, np.asarray(true_xy), verify, 0
        self.q_look = np.asarray(q_look)
        self.cfg = {"image_format": "png"}
        self.cups_true = {}                     # name -> (xy_mm, rim_mm); default: where poses.yaml records it

    def cup_truth(self, name):
        s = self.s[0]
        if name in self.cups_true:
            return self.cups_true[name]
        c = s.containers()[name]
        return c["xy_mm"], c["rim_height_mm"]

    def project_cup(self, name):
        """The cup's opening centre in the CURRENT (rotated) camera image, or None if out of view."""
        s = self.s[0]
        q = getattr(s.arm, "measured_q6", s.arm.q6)()
        xy, rim = self.cup_truth(name)
        cam = CameraModel.from_config(CFG)
        P = np.array([xy[0] / 1000, xy[1] / 1000, rim / 1000])
        T = cam.T_base_cam(s.kin.fk(q[:5]))
        if (np.linalg.inv(T) @ np.r_[P, 1])[2] <= 0.02:          # behind the camera (projectPoints mirrors it)
            return None
        uv_raw = cam.project(P[None], T)[0]
        if not (0 <= uv_raw[0] < 640 and 0 <= uv_raw[1] < 480):
            return None
        back = cam.intersect_plane(uv_raw[None], T, P[2]).reshape(-1)[:2]
        if np.hypot(*(back - P[:2])) > 0.002:                     # lens distortion folded it into view
            return None
        return raw_to_rot(uv_raw, -90, (640, 480))

    def detect(self, rot, query, desc=""):
        self.calls += 1
        s = self.s[0]
        q = getattr(s.arm, "measured_q6", s.arm.q6)()
        cname, _ = api._find_container(s.containers(), query)
        if cname is not None:                                    # a cup: seen where it really is, if in view
            uv = self.project_cup(cname)
            if uv is None:
                return Detection(query, False, notes="not in view")
            return Detection(query, True, [float(uv[0]), float(uv[1])],
                             [uv[0] - 60, uv[1] - 60, uv[0] + 60, uv[1] + 60], None, 0.9)
        if np.allclose(q[:5], self.q_look[:5], atol=0.5):      # the saved view: the saved answer
            return self.det0
        cam = CameraModel.from_config(CFG)
        top = 0.012 if "sharpener" in query else 0.025               # the object's top face
        uv = raw_to_rot(cam.project(np.array([[*self.true_xy, top]]), cam.T_base_cam(s.kin.fk(q[:5])))[0], -90,
                        (640, 480))
        return Detection(query, True, [float(uv[0]), float(uv[1])], [uv[0] - 30, uv[1] - 30, uv[0] + 30, uv[1] + 30],
                         0.0, 0.9)

    def ask(self, image, system, prompt, schema, validate=None):
        self.calls += 1
        meta = {"error": None, "usage": {}, "latency_s": 0.0}
        if "inside" in prompt.lower():
            return {"answer": self.verify, "confidence": 0.9, "notes": "fake"}, meta
        names = schema["properties"]["items"]["items"]["properties"]["name"]["enum"]
        cups = set(self.s[0].containers())
        items = []
        for n in names:
            if n in cups:
                uv = self.project_cup(n)
                items.append({"name": n, "visible": uv is not None, "where": "table",
                              "center_px": [float(uv[0]), float(uv[1])] if uv is not None else [0, 0],
                              "confidence": 0.8})
            else:
                items.append({"name": n, "visible": n == "yellow cube", "where": "table",
                              "center_px": [240.0, 320.0] if n == "yellow cube" else [0, 0], "confidence": 0.8})
        d = {"items": items, "notes": "fake scene"}
        assert validate is None or validate(d) is None
        return d, meta


@pytest.fixture
def make(tmp_path):
    kin = load_kinematics(CFG)
    sys.path.insert(0, str(CFG["calibration"]["classical_dir"]))
    import pick_place as PP
    meta = json.loads((CAP / "capture.json").read_text())
    q6 = np.r_[meta["q_deg"], meta["gripper"]]
    det0 = Detection.from_dict(json.loads((CAP / "detection.json").read_text())["detection"])
    frame0 = cv2.imread(str(CAP / "raw.png"))
    poses = {"home_look": {"joints_deg": q6[:5].tolist(), "gripper": float(q6[5])},
             "scene": {"joints_deg": (q6[:5] + [25, -10, 5, 0, 0]).tolist(), "gripper": 3.0},
             "cups": {"brown cup": BROWN, "red cup": RED}}
    (tmp_path / "poses.yaml").write_text(yaml.safe_dump(poses))

    def _make(object_jaw=12.0, shift_mm=(0, 0), dry=False, stop_on_move=None, verify="yes", sag=None, cups_seen=True,
              **cfg_over):
        # the tests' cups come from their poses.yaml (not the real config's measured values)
        conts = {n: dict(c, xy_mm=None, rim_height_mm=None, outer_diameter_mm=None, inner_diameter_mm=None)
                 for n, c in CFG["containers"].items()}
        cfg_over.setdefault("containers", conts)
        cfg = dict(CFG, poses_file=tmp_path / "poses.yaml", logging={"dir": tmp_path}, **cfg_over)
        arm = DryArm(q6) if dry else FakeArm(q6, object_jaw, stop_on_move, sag)
        cam = CameraModel.from_config(cfg)
        cam0 = CameraModel.from_config(CFG)
        from skills.perception import locate
        loc0 = locate(det0, q6[:5], cam0, kin, -90, 0.025, 0.0)
        true_xy = np.asarray(loc0["xyz"][:2]) + np.asarray(shift_mm) / 1000.0
        ref = []

        def grab():                                    # the saved frame from the look pose, else blank
            q = getattr(arm, "measured_q6", arm.q6)()
            return frame0 if np.allclose(q[:5], q6[:5], atol=0.5) else np.zeros((480, 640, 3), np.uint8)
        s = Session(cfg, arm, grab, FakeClaude(ref, det0, true_xy, q6, verify), FakeConsole(), tmp_path / "run", kin, cam,
                    PP, dry_run=dry)
        ref.append(s)
        api.bind(s)
        if cups_seen:                                  # as if scene_report(move=True) had just seen the cups
            for name, c in s.containers().items():
                if c.get("xy_mm") is not None:
                    s.cups_seen[name] = (list(c["xy_mm"]), time.time(), "scene")
        return s, true_xy
    return _make


def object_centre_at_release(s, step_path):
    """Held object's centre implied by the TCP at the end of the 'lower' step."""
    T = s.kin.fk(np.asarray(step_path[-1][:5]))
    jaw = T[:3, :3] @ np.array([-1.0, 0, 0])
    jaw[2] = 0
    return T[:3, 3] + jaw / np.linalg.norm(jaw) * 0.0125          # half the cube, fixed jaw offset 0


def transfers_clear(s, path, drop, obstacles=()):
    """Every sideways segment (both ends already raised to the travel height) keeps the clearance;
    the straight rises / descents at the ends are vertical by construction. Returns their count."""
    low = [s.kin.fk(np.asarray(q[:5]))[2, 3] - drop for q in path]
    n = 0
    for (a, b), za, zb in zip(zip(path, path[1:]), low, low[1:]):
        if za >= 0.06 - 1e-3 and zb >= 0.06 - 1e-3:
            assert not motion.segment_clear(s.kin, a, b, 0.0, 0.06 - 1e-3, obstacles, drop)
            n += 1
    return n


def test_pick_place_verify(make, capsys):
    s, true_xy = make(shift_mm=(0, -15))
    assert api.look("home_look")["pose"] == "home_look"
    assert api.pick("yellow cube") == "picked"
    out = capsys.readouterr().out
    assert "close-up correction" in out and "[pick] picked the yellow cube" in out
    assert api.is_holding() is True
    assert api.destination_for("the yellow cube") == "brown cup"
    n_moves = len(s.arm.moves)
    assert api.place_in("cardboard holder") == "placed"
    assert s.held is None and api.is_holding() is False
    # the object was released over the cup centre, 15 mm above the rim
    lower = s.arm.moves[n_moves + 1]
    c = object_centre_at_release(s, lower)
    np.testing.assert_allclose(c[:2] * 1000, BROWN["xy_mm"], atol=2.0)
    assert abs((c[2] - 0.0125) * 1000 - (BROWN["rim_height_mm"] + CFG["containers"]["brown cup"]["release_clear_mm"])) < 2.0
    assert s.arm.moves[n_moves + 2][0][5] == CFG["gripper"]["open_over_cup"]     # opened wider over the cup
    # the carry stayed 60 mm above the table and 20 mm above the other cup's rim (held cube hangs 17.5 mm below)
    carry = [np.asarray(s.arm.moves[n_moves - 1][-1])] + s.arm.moves[n_moves]
    assert transfers_clear(s, carry, 0.0175, s.obstacles()[1:]) >= 1
    r = api.verify_in("brown cup", "yellow cube")
    assert r["inside"] is True and Path(r["image"]).is_file()
    assert s.vision_calls == 4                          # locate, close-up (cube), close-up (cup), verify
    assert (s.run_dir / "skills.jsonl").is_file()


def test_missed_pick_goes_back_up(make):
    s, _ = make(object_jaw=None)
    assert api.pick("yellow cube") == "missed"
    assert s.held is None
    z_close = min(s.kin.fk(m[-1][:5])[2, 3] for m in s.arm.moves)
    assert s.kin.fk(s.arm.q6()[:5])[2, 3] > z_close + 0.05          # lifted back up after the miss
    assert api.place_in("brown cup") == "not holding"


def test_stop_raises_and_holds(make):
    s, _ = make(stop_on_move=1)
    with pytest.raises(SkillStopped):
        api.pick("yellow cube")
    assert s.arm.holds >= 1 and s.held is None


def test_dry_run_sends_nothing_real(make):
    s, _ = make(dry=True)
    assert api.pick("yellow cube") == "picked"                      # no close-up in a dry run
    assert api.place_in("brown cup") == "placed"
    np.testing.assert_allclose(s.arm.measured_q6(), s.arm.real)    # the real arm 'never moved'
    assert s.arm.moves and s.vision_calls == 1


def test_place_refuses_unrecorded_cup(make, tmp_path):
    s, _ = make()
    assert api.pick("yellow cube") == "picked"
    p = yaml.safe_load((tmp_path / "poses.yaml").read_text())
    del p["cups"]["red cup"]
    (tmp_path / "poses.yaml").write_text(yaml.safe_dump(p))
    assert "rim height is unknown" in api.place_in("red cup")


def test_look_rises_between_low_poses(make):
    s, _ = make()
    q0 = s.arm.q6()
    api.look("scene")
    path = [q0] + s.arm.moves[-1]
    assert s.kin.fk(q0[:5])[2, 3] < 0.06                            # a low look pose: it must rise first
    assert transfers_clear(s, path, 0.0) >= 1
    np.testing.assert_allclose(s.arm.q6()[:5], yaml.safe_load(open(s.cfg["poses_file"]))["scene"]["joints_deg"])


def test_scene_report_and_budget(make):
    s, _ = make()
    s.max_vision_calls = 2
    r = api.scene_report()
    assert r["objects"]["yellow cube"]["where"] == "table" and r["objects"]["yellow cube"]["xyz_mm"] is not None
    assert r["objects"]["red cube"]["visible"] is False and r["holding"] is False
    assert "brown cup" in s.cups_seen
    api.locate("yellow cube")
    with pytest.raises(SkillError, match="vision budget"):
        api.locate("yellow cube")


def test_unknown_names_and_missing_sizes(make):
    make()
    with pytest.raises(SkillError, match="unknown object"):
        api.pick("blue ball")
    assert api.destination_for("sharpener") == "red cup"


def test_sharpener_pick_dry(make):
    """35 x 20 x 12 mm: grip across the 20 mm side, TCP 8.8 mm up (jaw tips 2.5 mm above the table),
    two Claude looks must agree (double_call), yaw = long axis + 90 deg."""
    s, _ = make(dry=True)
    assert api.pick("sharpener") == "picked"
    assert s.vision_calls == 2                                     # double_call check
    close = next(m for m in s.arm.moves if len(m) == 1 and m[0][5] < 5)[0]
    T = s.kin.fk(close[:5])
    assert abs(T[2, 3] * 1000 - 8.8) < 0.5
    assert s.held["width"] == 20 and abs(s.held["grasp_z"] - 8.8) < 1e-6


def test_skill_cli_parsing():
    sys.path.insert(0, str(ROOT / "tools"))
    import skill
    name, args, kw = skill.parse_call('place_in(destination_for("yellow cube"))')
    assert name == "place_in" and callable(args[0])
    assert skill.parse_call("scene_report(move=True)") == ("scene_report", [], {"move": True})
    for bad in ['__import__("os")', 'pick(open("x"))', "look", 'pick("a"); go_rest()']:
        with pytest.raises((ValueError, SyntaxError)):
            skill.parse_call(bad)


def test_cups_at_the_edge_of_reach(make, tmp_path):
    """Dec 5 hardware run: cups taped ~362 mm out, rims ~78 mm high. The place must still plan (carry
    in 30 mm above the rim, up to 45 deg tilt), and a hand-recorded verify pose ~12 mm over the rim
    must be reachable after the place."""
    p = yaml.safe_load((tmp_path / "poses.yaml").read_text())
    p["cups"] = {"brown cup": {"xy_mm": [361.7, 54.7], "rim_height_mm": 77.6},
                 "red cup": {"xy_mm": [361.4, -21.6], "rim_height_mm": 79.3}}
    p["verify_brown_cup"] = {"joints_deg": [-6.64, 145.01, -147.16, 78.55, -1.54], "gripper": 4.2}
    (tmp_path / "poses.yaml").write_text(yaml.safe_dump(p))
    s, _ = make()
    assert api.pick("yellow cube") == "picked"
    assert api.place_in("brown cup") == "placed"
    assert api.verify_in("brown cup", "yellow cube")["inside"] is True
    tcp = s.kin.fk(s.arm.q6()[:5])[:3, 3] * 1000                 # looking from just above the cup
    assert np.hypot(*(tcp[:2] - [361.7, 54.7])) < 25 and tcp[2] > 77.6


EDGE_CUPS = {"brown cup": {"xy_mm": [361.7, 54.7], "rim_height_mm": 77.6},
             "red cup": {"xy_mm": [361.4, -21.6], "rim_height_mm": 79.3}}
VERIFY_BROWN = [-6.64, 145.01, -147.16, 78.55, -1.54]


def _edge_setup(tmp_path):
    p = yaml.safe_load((tmp_path / "poses.yaml").read_text())
    p["cups"] = EDGE_CUPS
    p["verify_brown_cup"] = {"joints_deg": VERIFY_BROWN, "gripper": 4.2}
    p["rest"] = {"joints_deg": p["home_look"]["joints_deg"], "gripper": 4.2}
    (tmp_path / "poses.yaml").write_text(yaml.safe_dump(p))
    return p


_KIN = load_kinematics(CFG)


def stretch_sag(q):
    """The shoulder sags ~2 deg when the gripper is more than 300 mm out, as measured on Dec 6
    (12 mm low at the verify pose)."""
    d = np.zeros(6)
    if _KIN.fk(np.asarray(q[:5], float))[0, 3] > 0.30:
        d[1] = +2.0
    return d


def test_sagged_arm_is_not_stuck_at_the_cup(make, tmp_path):
    """Dec 6 run: after verify_in the sagging arm sat 12 mm low over the brown cup and every move
    (look, search, go_rest) was refused. Leaving must always be possible."""
    _edge_setup(tmp_path)
    s, _ = make(sag=stretch_sag)
    api.look("verify_brown_cup")
    tcp = s.kin.fk(s.arm.q6()[:5])[:3, 3] * 1000
    assert tcp[2] < 90                                              # really sagging below the recorded 96.5
    for pose in ("home_look", "scene", "verify_brown_cup", "rest"):
        api.look(pose)


def test_place_corrects_for_sag(make, tmp_path, capsys):
    _edge_setup(tmp_path)
    s, _ = make(sag=stretch_sag)
    assert api.pick("yellow cube") == "picked"
    n = len(s.arm.moves)
    assert api.place_in("brown cup") == "placed"
    out = capsys.readouterr().out
    lower = next(m for m in s.arm.moves[n:] if len(m) == 1 and m[0][5] == CFG["gripper"]["open_over_cup"])
    q_real = lower[0] + stretch_sag(lower[0])                       # where the sagging arm really is
    c = object_centre_at_release(s, [q_real])
    assert "correcting the aim" in out
    np.testing.assert_allclose(c[:2] * 1000, EDGE_CUPS["brown cup"]["xy_mm"], atol=4.0)   # where it really lets go
    assert (c[2] - 0.0125) * 1000 > EDGE_CUPS["brown cup"]["rim_height_mm"] + 15


def test_unsure_detection_searches_the_other_poses(make, capsys):
    """Dec 6: from home_look the sharpener was out of view and Claude offered an eraser at confidence
    0.6. Below the sharpener's min_confidence that counts as not found, so pick() searches on (scene)."""
    s, _ = make()
    s.detector.det0.confidence = 0.6
    assert api.pick("sharpener") == "picked"
    out = capsys.readouterr().out
    assert "unsure it is the" in out and "at scene" in out and "found the pencil sharpener from scene" in out


# ------------------------------------------------------------------ cups can stand anywhere (Dec 8)
def _release_pose(s, n):
    """The arm pose (6) at which the object was let go over the cup, after move n."""
    return next(m for m in s.arm.moves[n:] if len(m) == 1 and m[0][5] == CFG["gripper"]["open_over_cup"])[0]


def test_config_cups_are_50mm_high():
    for name in ("brown cup", "red cup"):
        assert CFG["containers"][name]["rim_height_mm"] == 50
    assert CFG["containers"]["brown cup"]["outer_diameter_mm"] == 80


def test_place_aims_at_where_the_close_up_sees_the_cup(make, capsys):
    """The cup was nudged 25 mm after the scene look: the close-up from above it finds it, and the
    object is released over where it really is."""
    s, _ = make()
    true_xy = [BROWN["xy_mm"][0], BROWN["xy_mm"][1] + 25.0]
    s.detector.cups_true["brown cup"] = (true_xy, BROWN["rim_height_mm"])
    assert api.pick("yellow cube") == "picked"
    n = len(s.arm.moves)
    assert api.place_in("brown cup") == "placed"
    out = capsys.readouterr().out
    assert "close-up look: the brown cup" in out and "25 mm from the earlier estimate" in out
    c = object_centre_at_release(s, [_release_pose(s, n)])
    np.testing.assert_allclose(c[:2] * 1000, true_xy, atol=3.0)
    assert s.cups_seen["brown cup"][2] == "closeup"


def test_close_up_far_from_the_sighting_holds_then_retries(make, capsys):
    """A stale sighting 60 mm off: the close-up disagrees by more than max_correction_mm, so it holds
    above the cup; place_in() again aims at the close-up sighting."""
    s, _ = make()
    s.cups_seen["brown cup"] = ([BROWN["xy_mm"][0] + 60.0, BROWN["xy_mm"][1]], time.time(), "scene")
    assert api.pick("yellow cube") == "picked"
    r = api.place_in("brown cup")
    assert r.startswith("refused: the close-up look puts the brown cup") and "holding above it" in r
    assert s.held is not None
    n = len(s.arm.moves)
    assert api.place_in("brown cup") == "placed"
    c = object_centre_at_release(s, [_release_pose(s, n)])
    np.testing.assert_allclose(c[:2] * 1000, BROWN["xy_mm"], atol=3.0)


def test_place_in_searches_for_a_cup_it_has_not_seen(make, tmp_path, capsys):
    p = yaml.safe_load((tmp_path / "poses.yaml").read_text())
    real = yaml.safe_load((ROOT / "poses.yaml").read_text())
    for k in ("search_left", "search_right"):                     # the recorded high views (182 mm up)
        p[k] = real[k]
    (tmp_path / "poses.yaml").write_text(yaml.safe_dump(p))
    s, _ = make(cups_seen=False)
    assert api.pick("yellow cube", into="red cup") == "picked"
    assert "not checked before picking whether the red cup can be reached" in capsys.readouterr().out
    n = len(s.arm.moves)
    assert api.place_in("red cup") == "placed"
    out = capsys.readouterr().out
    assert "found by search from search_right" in out
    c = object_centre_at_release(s, [_release_pose(s, n)])
    np.testing.assert_allclose(c[:2] * 1000, RED["xy_mm"], atol=3.0)


def test_pick_refuses_when_the_cup_is_out_of_reach(make):
    """The brown cup was seen 420 mm out: the cube is not picked up and the arm does not move."""
    s, _ = make()
    s.cups_seen["brown cup"] = ([420.0, 60.0], time.time(), "scene")
    r = api.pick("yellow cube")
    assert r.startswith("refused: cannot reach the brown cup at (420, 60) mm")
    assert "closer to the robot" in r and "was not picked up" in r
    assert s.held is None and s.arm.moves == []


def test_pick_into_the_other_cup(make):
    """into= overrides the routing: an unreachable brown cup does not matter for the red cup."""
    s, _ = make()
    s.cups_seen["brown cup"] = ([420.0, 60.0], time.time(), "scene")
    assert api.pick("yellow cube", into="red cup") == "picked"


def test_place_refuses_an_unreachable_cup_while_holding(make):
    """The cup was moved out of reach after the pick: nothing moves, the arm keeps holding the object."""
    s, _ = make()
    assert api.pick("yellow cube") == "picked"
    s.cups_seen["brown cup"] = ([420.0, 60.0], time.time(), "scene")
    n, q = len(s.arm.moves), s.arm.q6().copy()
    r = api.place_in("brown cup")
    assert r.startswith("refused: cannot reach the brown cup") and "closer to the robot" in r
    assert len(s.arm.moves) == n and s.held is not None
    np.testing.assert_allclose(s.arm.q6(), q)


def test_pick_refuses_an_object_against_a_cup(make):
    s, true_xy = make()
    s.cups_seen["brown cup"] = ([true_xy[0] * 1000 + 35.0, true_xy[1] * 1000], time.time(), "scene")
    r = api.pick("yellow cube")
    assert r.startswith("refused: the yellow cube is") and "inside the cup" in r     # 35 mm < 40 mm cup radius
    assert s.held is None and s.arm.moves == []


def test_pick_against_a_cup_legacy_rule_when_switched_off(make):
    s, true_xy = make()
    s.beh.jaw_clearance_check = False                     # the fixed ~70 mm rule, as before
    s.cups_seen["brown cup"] = ([true_xy[0] * 1000 + 50.0, true_xy[1] * 1000], time.time(), "scene")
    r = api.pick("yellow cube")
    assert r.startswith("refused: the yellow cube is") and "inside or against the cup" in r
    assert s.held is None and s.arm.moves == []


def test_verify_looks_from_just_above_the_cup(make):
    s, _ = make()
    assert api.pick("yellow cube") == "picked"
    assert api.place_in("brown cup") == "placed"
    api.look("home_look")                                         # wander off first
    assert api.verify_in("brown cup", "yellow cube")["inside"] is True
    tcp = s.kin.fk(s.arm.q6()[:5])[:3, 3] * 1000
    assert np.hypot(*(tcp[:2] - BROWN["xy_mm"])) < 25 and tcp[2] > BROWN["rim_height_mm"] + 30
