"""Session: everything the skills share, created once per process (tools/skill.py, run_agent.py).

Holds the config, the arm (pick_place.Arm attached without sag, or a DryArm), the camera (the
live window's stream or a plain Camera), kinematics, camera model, detector, the ONE console
(stdin reader), the run's log folder, the held object, the locate cache and the vision-call
budget. skills.api.bind(session) makes the skills use it.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml


class SkillError(Exception):
    """A skill could not run (hardware fault, missing configuration, budget used up).
    The arm keeps holding wherever it is."""


class SkillStopped(Exception):
    """You pressed Enter / Ctrl+C (or the arm was blocked) during a motion. The arm is holding."""


class DryArm:
    """--dry-run arm: starts from the REAL joints (read-only bus read, torque untouched), then keeps a
    virtual joint state. move() only records and prints; nothing is ever sent to the servos."""
    dry = True

    def __init__(self, q6_real):
        self.real = np.asarray(q6_real, float).copy()
        self.q = self.real.copy()
        self.last_cmd = None
        self.moves = []

    def q6(self):
        return self.q.copy()

    def measured_q6(self):
        """The real arm's joints (it never moves in a dry run): used for perception."""
        return self.real.copy()

    def send(self, q6):
        self.q = np.asarray(q6, float).copy()
        self.last_cmd = self.q.copy()

    def move(self, q6_path, speed_deg_s, stop=None, **_):
        path = [np.asarray(q, float) for q in q6_path]
        self.moves.append(path)
        if path:
            self.send(path[-1])
        return True

    def hold(self):
        pass

    def wait_still(self, stop=None, **_):
        return 0.0

    def disconnect(self):
        pass


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")[:40] or "x"


class Session:
    def __init__(self, cfg, arm, grab, detector, console, run_dir, kin, cam, PP, dry_run=False, stream=None):
        self.cfg, self.arm, self._grab, self.detector, self.console = cfg, arm, grab, detector, console
        self.kin, self.cam, self.PP, self.dry_run, self.stream = kin, cam, PP, dry_run, stream
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.held = None                     # {"name", "spec", "grasp_above_bottom_mm", ...} while holding
        self.gripper_cmd = None              # "open" / "close": the last gripper command of a skill
        self.locate_cache = None             # {"name", "q6", "t", "result"}
        self.cups_seen = {}                  # name -> (xy_mm, time, how) from scene_report / locate / close-up
        self.vision_calls = 0
        self.max_vision_calls = int((cfg.get("agent") or {}).get("max_vision_calls", 25))
        self.n_image = 0
        m = cfg.get("motion") or {}
        self.motion = SimpleNamespace(
            speed=float(m.get("speed_deg_s", 20)), rise_mm=float(m.get("rise_mm", 40)),
            approach_mm=float(m.get("approach_mm", 60)), lift_mm=float(m.get("lift_mm", 60)),
            travel_clear_mm=float(m.get("travel_clear_mm", 60)), closeup=bool(m.get("closeup", True)),
            max_correction_mm=float(m.get("max_correction_mm", 40)), max_disagree_mm=float(m.get("max_disagree_mm", 10)))
        c = cfg.get("cups") or {}
        self.cups_cfg = SimpleNamespace(max_age_s=float(c.get("max_sighting_age_s", 600)),
                                        closeup=bool(c.get("closeup", True)),
                                        max_correction_mm=float(c.get("max_correction_mm", 40)))
        # config behaviour: switches (docs/BEHAVIOUR_SWITCHES.md). Missing = off = the behaviour before.
        b = cfg.get("behaviour") or {}
        self.beh = SimpleNamespace(
            pick_ik_seeds=bool(b.get("pick_ik_seeds", False)),
            pick_from_sighting=bool(b.get("pick_from_sighting", False)),
            sighting_max_age_s=float(b.get("sighting_max_age_s", 300)),
            prefer_small_wrist_turn=bool(b.get("prefer_small_wrist_turn", False)),
            jaw_clearance_check=bool(b.get("jaw_clearance_check", False)),
            narrow_open_when_tight=bool(b.get("narrow_open_when_tight", False)),
            narrow_extra_mm=float(b.get("narrow_extra_mm", 20)))
        self.objects_seen = {}               # name -> {"xyz", "yaw", "t", "how"}: objects last seen on the table
        self.table_z_mm = float(cfg["workspace"]["table_z_mm"])
        self.rotation = cfg["camera"]["rotation_for_claude"]

    # ------------------------------------------------------------------ construction
    @classmethod
    def open(cls, cfg, dry_run=False, window=True, console=None, label="skills", viewer=True):
        """Real hardware. dry_run: read-only joint read + camera, no command is ever sent.
        window: run the shared camera stream (live view + captures). viewer: show it in the ffplay window;
        False = the caller draws it (run_gui.py reads session.stream.snapshot())."""
        from skills.console import Console
        from skills.geometry import CameraModel, load_kinematics
        from skills.perception import make_detector
        kin = load_kinematics(cfg)
        cam = CameraModel.from_config(cfg)
        sys.path.insert(0, str(cfg["calibration"]["classical_dir"]))
        import pick_place as PP  # noqa: E402  (after load_kinematics: same so101_kinematics module)
        console = console or Console()
        r, c = cfg["robot"], cfg["camera"]
        stream = None
        if window:
            from skills.stream import open_stream
            stream = open_stream(c, c["rotation_for_claude"], window=viewer)

        def grab():
            if stream is not None:
                return stream.grab()
            from skills.hardware import Camera
            with Camera(c["device"], c["width"], c["height"], c.get("fourcc"), c.get("flush_frames", 8)) as camr:
                return camr.grab()
        try:
            if dry_run:
                from skills.hardware import read_joints
                q5, g, _ = read_joints(r["port"], r["id"], r["calibration_dir"])
                arm = DryArm(np.r_[q5, g])
                print("[DRY-RUN] joints read once (read-only, torque untouched); no command will be sent")
            else:
                from skills.arm import attach_follower
                arm, how = attach_follower(PP, r["port"], r["id"])
                print(how)
                arm.hold()
        except Exception:
            if stream is not None:
                stream.close()
            raise
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(cfg["logging"]["dir"]) / "skills" / f"{stamp}_{_slug(label)}"
        return cls(cfg, arm, grab, make_detector(cfg["vision"]), console, run_dir, kin, cam, PP, dry_run, stream)

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.arm.disconnect()                        # torque unchanged: the arm keeps holding

    # ------------------------------------------------------------------ helpers
    def status(self, text):
        if self.stream is not None:
            self.stream.set_status(text)

    def show(self, image_rot):
        if self.stream is not None:
            self.stream.show(image_rot)

    def q6(self):
        """Joints the planner starts from (virtual in a dry run)."""
        return self.arm.q6()

    def capture(self):
        """(raw frame, q6 of the REAL arm at the capture). Refuses if the arm moved meanwhile."""
        real = getattr(self.arm, "measured_q6", self.arm.q6)
        try:
            self.arm.wait_still(self.console, max_s=1.5)
        except self.PP.Stopped as e:
            raise SkillStopped(f"stopped ({e.reason}); the arm is holding where it is") from None
        qa = real()
        frame = self._grab()
        q = real()
        if np.max(np.abs(q[:5] - qa[:5])) > 0.5:
            raise SkillError("the arm moved during the capture")
        return frame, q

    def use_vision(self, n=1):
        if self.vision_calls + n > self.max_vision_calls:
            raise SkillError(f"vision budget used up ({self.vision_calls}/{self.max_vision_calls} Claude image calls "
                             "this run)")
        self.vision_calls += n

    def save_image(self, tag, img):
        self.n_image += 1
        f = self.run_dir / f"{self.n_image:03d}_{_slug(tag)}.png"
        cv2.imwrite(str(f), img)
        return str(f)

    def log(self, record: dict):
        with (self.run_dir / "skills.jsonl").open("a") as f:
            f.write(json.dumps(dict(record, t=round(time.time(), 2)), default=float) + "\n")

    def poses(self) -> dict:
        f = self.cfg.get("poses_file")
        if not f or not Path(f).is_file():
            return {}
        return yaml.safe_load(Path(f).read_text()) or {}

    def containers(self) -> dict:
        """config containers, with xy / rim height filled from poses.yaml 'cups:' when null."""
        cups = self.poses().get("cups") or {}
        out = {}
        for name, spec in (self.cfg.get("containers") or {}).items():
            s = dict(spec)
            rec = cups.get(name) or {}
            if s.get("xy_mm") is None and rec.get("xy_mm") is not None:
                s["xy_mm"] = rec["xy_mm"]
            if s.get("rim_height_mm") is None and rec.get("rim_height_mm") is not None:
                s["rim_height_mm"] = rec["rim_height_mm"]
            out[name] = s
        return out

    def cup_position(self, name):
        """Best-known (xy_mm, how, age_s) of a cup: the latest camera sighting ('scene' / 'locate' /
        'closeup'), else the recorded position ('recorded', age None), else (None, None, None)."""
        seen = self.cups_seen.get(name)
        if seen is not None:
            return [float(v) for v in seen[0][:2]], (seen[2] if len(seen) > 2 else "seen"), time.time() - seen[1]
        rec = (self.containers().get(name) or {}).get("xy_mm")
        if rec is not None:
            return [float(v) for v in rec[:2]], "recorded", None
        return None, None, None

    def object_sighting(self, name):
        """(sighting dict, age_s) of an object last seen on the table, if younger than
        behaviour.sighting_max_age_s; else (None, None)."""
        sg = self.objects_seen.get(name)
        if sg is None:
            return None, None
        age = time.time() - sg["t"]
        return (sg, age) if age <= self.beh.sighting_max_age_s else (None, None)

    def obstacles(self):
        """Cups as (name, xy m, radius m, rim z m) for the safe-path check, at their best-known position."""
        obs = []
        for name, s in self.containers().items():
            xy = self.cup_position(name)[0]
            if xy is None or s.get("rim_height_mm") is None:
                continue
            r = (s.get("outer_diameter_mm") or 80.0) / 2000.0
            obs.append((name, np.asarray(xy, float) / 1000.0, r,
                        (self.table_z_mm + float(s["rim_height_mm"])) / 1000.0))
        return obs

    def planner(self, size_mm, miss_below=None):
        """pick_place.Planner + its args for an object of width size_mm (along the jaw axis)."""
        from skills.motion import planner_args
        g = self.cfg.get("gripper") or {}
        m = self.motion
        ns = SimpleNamespace(approach_mm=m.approach_mm, lift_mm=m.lift_mm, grasp_z_offset_mm=0.0, speed=m.speed,
                             gripper_open=g.get("open"), gripper_closed=g.get("closed"), max_tilt_deg=None,
                             miss_below=miss_below)
        pa = planner_args(self.PP, size_mm, self.table_z_mm, ns)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):      # Planner prints its jaw set-up every time
            planner = self.PP.Planner(self.kin, pa)
        return planner, pa
