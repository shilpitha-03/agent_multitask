"""Policy runners: what the GUI's policy page drives. One runner = one policy on the robot.

To link a policy, write a PolicyRunner subclass (or use gui.lerobot_runner.LeRobotRunner) and name it
in policies.yaml (`runner: module:Class`, `checkpoint: ...`). docs/GUI_POLICIES.md has the details.

Threads: the page's policy thread calls connect / observe / reset / step / hold / disconnect, never
the GUI thread. load() runs in a second thread AT THE SAME TIME as observe() (so the camera keeps
showing while the weights load): load() must not touch the robot.
Images: dict camera name -> RGB uint8 array (H, W, 3), LeRobot's convention.
"""
from __future__ import annotations

import copy
import importlib
import os
import time
from pathlib import Path

import numpy as np
import yaml


class NotLinked(RuntimeError):
    pass


class PolicyRunner:
    """Base class. Override connect, load, observe, reset, step, hold and disconnect."""

    linked = True                  # False: the page shows the camera only and disables Start

    def __init__(self, spec: dict):
        self.spec = spec
        self.fps = float(spec.get("fps") or 30)

    def connect(self) -> str:
        """Open the robot and the cameras. Nothing may move. Returns one line for the log."""
        raise NotImplementedError

    def load(self) -> str:
        """Load the policy weights (slow). Must not touch the robot. Returns one line for the log."""
        raise NotImplementedError

    def observe(self) -> dict:
        """The camera images now, WITHOUT moving the arm (the page's live view between episodes)."""
        raise NotImplementedError

    def reset(self, task: str) -> None:
        """A new episode starts (clear the policy's action queue / history)."""

    def step(self, task: str) -> dict:
        """One control step: observe, run the policy, send ONE action. Returns the images it used."""
        raise NotImplementedError

    def hold(self) -> None:
        """Stop moving NOW: the arm holds where it is, torque ON. Called after every episode, on STOP and
        after an error. Never disable torque here (the arm would drop)."""

    def disconnect(self) -> None:
        """Close the robot and the cameras. Torque stays on (the arm keeps holding)."""

    can_go_home = False            # True: the page offers "Go to rest" (the runner implements go_home)

    def go_home(self, stop, log) -> str:
        """Move the arm slowly to the rest pose. `stop` (threading.Event) set = stop now and return;
        `log(text)` writes to the page's log. The caller holds the arm afterwards. Returns one line."""
        raise NotImplementedError("this runner cannot move the arm")


# ---------------------------------------------------------------- going to rest
HOME_SPEED_DEG_S = 20.0            # like config.yaml motion.speed_deg_s (the agent's speed)
HOME_CLEAR_MM = 60.0               # like motion.travel_clear_mm: the gripper point this high is clear of the table
HOME_NEAR_MM = 40.0                # lower than that only this close (horizontally) to the start or the rest point


def plan_home(q_now6, q_rest5, fk_xyz_mm, fps: float = 30.0, speed_deg_s: float = HOME_SPEED_DEG_S, via=()):
    """Joint path from q_now6 (5 joints + gripper, LeRobot degrees) to the rest pose's 5 joints, the gripper
    kept where it is (a held object stays held). fk_xyz_mm(q5) = the gripper point (x, y, z above the table, mm).
    The agent's rule: the gripper point travels at least 60 mm above the table, and may be lower only within
    40 mm (horizontally) of where it starts or of the rest point: rise first, come down last.
    Tries: all joints together; the shoulder lift first; lift + elbow first; then through each `via` pose
    (5 joints, e.g. the high "scene" pose). Returns (q6 waypoints at `fps`, description).
    Raises RuntimeError if no order keeps to the rule (nothing moves then)."""
    q0 = np.asarray(q_now6, float)
    q_end = np.asarray(q_rest5, float)
    grip = float(q0[5])
    step = speed_deg_s / max(fps, 1e-3)
    p0, p1 = np.asarray(fk_xyz_mm(q0[:5]), float), np.asarray(fk_xyz_mm(q_end), float)

    def floor(p):
        f = HOME_CLEAR_MM
        if np.hypot(*(p[:2] - p0[:2])) <= HOME_NEAR_MM:
            f = min(f, p0[2])
        if np.hypot(*(p[:2] - p1[:2])) <= HOME_NEAR_MM:
            f = min(f, p1[2])
        return f - 3.0

    def mask(m):
        return np.where(m, q_end, q0[:5])
    orders = [("all joints together", [q_end]),
              ("shoulder lift first, then the rest", [mask([0, 1, 0, 0, 0]), q_end]),
              ("shoulder lift and elbow first, then the rest", [mask([0, 1, 1, 0, 0]), q_end])]
    orders += [(f"through the {n} pose", [np.asarray(v, float), q_end]) for n, v in via]
    worst = []
    for name, targets in orders:
        path, a = [], q0[:5]
        for b in targets:
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
            path += [a + (b - a) * (i / n) for i in range(1, n + 1)]
            a = b
        margin, low = min((p[2] - floor(p), p[2]) for p in map(lambda q: np.asarray(fk_xyz_mm(q), float), path))
        if margin >= 0:
            return [np.r_[q, grip] for q in path], f"{name}: {len(path) / fps:.1f} s"
        worst.append(f"{name}: {low:.0f} mm above the table away from the start and rest points")
    raise RuntimeError(f"no safe path to rest from here (gripper point {p0[2]:.0f} mm above the table; it must "
                       f"travel at least {HOME_CLEAR_MM:.0f} mm up): " + "; ".join(worst))


def _open_cv2(device, width=None, height=None, fps=None):
    import cv2
    dev = int(device) if isinstance(device, int) or (isinstance(device, str) and device.isdigit()) else str(device)
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2) if os.name == "posix" else cv2.VideoCapture(dev)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {device} (is another program using it? fuser -v {device})")
    for prop, v in ((cv2.CAP_PROP_FRAME_WIDTH, width), (cv2.CAP_PROP_FRAME_HEIGHT, height), (cv2.CAP_PROP_FPS, fps)):
        if v:
            cap.set(prop, float(v))
    return cap


class CameraOnlyRunner(PolicyRunner):
    """No policy, no robot: shows the cameras (OpenCV). Used for every policy that is not linked yet."""

    linked = False

    def __init__(self, spec: dict, open_capture=None):
        super().__init__(spec)
        self._open = open_capture or _open_cv2
        self.caps: dict = {}
        self._fails = 0

    def connect(self) -> str:
        cams = self.spec.get("cameras") or {}
        if not cams:
            raise RuntimeError("no cameras configured (policies.yaml: cameras)")
        try:
            for name, c in cams.items():
                self.caps[name] = self._open(c.get("device"), c.get("width"), c.get("height"), c.get("fps"))
        except Exception:
            self.disconnect()
            raise
        return "camera only: " + ", ".join(f"{n} = {c.get('device')}" for n, c in cams.items())

    def load(self) -> str:
        raise NotLinked("this policy is not linked yet (policies.yaml: checkpoint)")

    def observe(self) -> dict:
        frames = {}
        for name, cap in self.caps.items():
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames[name] = np.ascontiguousarray(bgr[..., ::-1])
        if len(frames) < len(self.caps):
            self._fails += 1
            if self._fails >= 30:
                missing = sorted(set(self.caps) - set(frames))
                raise RuntimeError(f"no frames from camera(s) {', '.join(missing)}")
        else:
            self._fails = 0
        return frames

    def step(self, task: str) -> dict:
        raise NotLinked("this policy is not linked yet")

    def disconnect(self) -> None:
        for cap in self.caps.values():
            try:
                cap.release()
            except Exception:                    # noqa: BLE001
                pass
        self.caps = {}


class FakeCapture:
    """A moving test picture instead of a camera (run_gui.py --fake-camera): no hardware needed."""

    def __init__(self, name: str, width=None, height=None):
        self.name, self.w, self.h = name.rstrip("/").split("/")[-1][:28], int(width or 640), int(height or 480)
        self.t0 = time.time()

    def read(self):
        import cv2
        time.sleep(1 / 30)
        t = time.time() - self.t0
        x = np.linspace(0, 255, self.w, dtype=np.float32)
        img = np.empty((self.h, self.w, 3), np.uint8)
        img[..., 0] = (x[None, :] * 0.5).astype(np.uint8)
        img[..., 1] = np.linspace(40, 140, self.h, dtype=np.float32)[:, None].astype(np.uint8)
        img[..., 2] = 60
        bx = int((t * 120) % self.w)
        cv2.rectangle(img, (bx, self.h // 2 - 30), (bx + 60, self.h // 2 + 30), (0, 200, 255), -1)
        for i, line in enumerate(("FAKE CAMERA", self.name, time.strftime("%H:%M:%S"))):
            cv2.putText(img, line, (20, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        return True, img

    def release(self):
        pass


def open_fake(device, width=None, height=None, fps=None):
    return FakeCapture(str(device), width, height)


class DryRunRunner(CameraOnlyRunner):
    """run_gui.py --dry-run for a policy that is not linked (and every policy with --fake-camera): the
    cameras (real, or fake), NO robot, NO model. Start runs a pretend episode (the images, the timer, STOP,
    the log), so the page can be tested end to end. Nothing moves: the arm is never connected."""

    linked = True

    def load(self) -> str:
        time.sleep(0.5)
        return "dry run: no policy loaded; Start runs a pretend episode (the arm is not connected)"

    def reset(self, task: str) -> None:
        self.n = 0

    def step(self, task: str) -> dict:
        self.n += 1
        if self.n % max(int(self.fps), 1) == 1:
            print(f"dry run: step {self.n}, no action sent (pretend policy)")
        return self.observe()


# ---------------------------------------------------------------- policies.yaml
def load_policies(path, cfg: dict | None = None) -> list[dict]:
    """The home page's entries from policies.yaml: each vla entry gets the shared robot / cameras (null
    values filled from config.yaml) and the defaults merged in."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    cfg = cfg or {}
    rc, cc = cfg.get("robot") or {}, cfg.get("camera") or {}
    robot = dict(data.get("robot") or {})
    for k in ("port", "id", "calibration_dir"):
        if robot.get(k) is None and rc.get(k) is not None:
            robot[k] = rc[k]
    if robot.get("calibration_dir"):
        robot["calibration_dir"] = os.path.expanduser(str(robot["calibration_dir"]))
    cams = copy.deepcopy(data.get("cameras") or {"wrist": {}})
    for c in cams.values():
        if c.get("device") is None:
            c["device"] = cc.get("device")
        c.setdefault("width", cc.get("width"))
        c.setdefault("height", cc.get("height"))
    defaults = data.get("defaults") or {}
    out = []
    for p in data.get("policies") or []:
        p = dict(p)
        p.setdefault("kind", "vla")
        p.setdefault("title", p.get("key", "?"))
        p.setdefault("subtitle", "")
        p.setdefault("group", "")
        if p["kind"] == "vla":
            for k, v in defaults.items():
                p.setdefault(k, copy.deepcopy(v))
            p.setdefault("robot", copy.deepcopy(robot))
            p.setdefault("cameras", copy.deepcopy(cams))
        out.append(p)
    keys = [p.get("key") for p in out]
    if len(set(keys)) != len(keys) or None in keys:
        raise ValueError(f"policies.yaml: every policy needs a unique key (have {keys})")
    return out


def is_linked(spec: dict) -> bool:
    return spec.get("kind") == "vla" and bool(spec.get("checkpoint")) and bool(spec.get("runner"))


def make_runner(spec: dict) -> PolicyRunner:
    """The runner for a vla entry: its `runner` class once a checkpoint is set, else CameraOnlyRunner.
    spec["fake_camera"]: DryRunRunner on fake cameras. spec["dry_run"]: a policy that is not linked gets
    DryRunRunner; a linked one gets its runner with spec["dry_run"] = True (it must send no action)."""
    if spec.get("fake_camera"):
        return DryRunRunner(spec, open_capture=open_fake)
    if not is_linked(spec):
        return DryRunRunner(spec) if spec.get("dry_run") else CameraOnlyRunner(spec)
    mod, _, cls = str(spec["runner"]).partition(":")
    if not cls:
        raise ValueError(f"policies.yaml: runner must be 'module:Class' (got {spec['runner']!r})")
    return getattr(importlib.import_module(mod), cls)(spec)


def check(policies: list[dict]) -> list[str]:
    """run_gui.py --check: what is set up, without opening any hardware. One line per finding."""
    lines = []
    for p in policies:
        if p["kind"] == "claude":
            lines.append(f"[{p['key']}] {p['title']}: the code-as-policy agent (config.yaml)")
            continue
        head = f"[{p['key']}] {p['title']}: "
        if not is_linked(p):
            lines.append(head + "NOT LINKED (no checkpoint): camera only; --dry-run runs a pretend episode")
        else:
            mod, _, cls = str(p["runner"]).partition(":")
            try:
                getattr(importlib.import_module(mod), cls)
                ok = f"runner {p['runner']} imports"
            except Exception as e:               # noqa: BLE001
                ok = f"runner {p['runner']} FAILS TO IMPORT: {type(e).__name__}: {e}"
            ck = str(p["checkpoint"])
            where = ("local folder exists" if Path(ck).expanduser().exists() else
                     "local folder MISSING" if ck.startswith(("/", ".", "~")) else "Hugging Face repo id")
            lines.append(head + f"linked: {ck} ({where}); {ok}; device {p.get('device')}")
    vla = [p for p in policies if p["kind"] == "vla"]
    if vla:
        r, cams = vla[0].get("robot") or {}, vla[0].get("cameras") or {}
        port = r.get("port")
        lines.append(f"robot port: {port} ({'present' if port and Path(str(port)).exists() else 'NOT FOUND'})")
        for n, c in cams.items():
            d = c.get("device")
            here = isinstance(d, int) or (isinstance(d, str) and (d.isdigit() or Path(d).exists()))
            lines.append(f"camera {n}: {d} ({'present' if here else 'NOT FOUND'})")
    return lines


def rate(times: list[float]) -> float:
    """Steps per second over the recent step start times."""
    if len(times) < 2 or times[-1] <= times[0]:
        return 0.0
    return (len(times) - 1) / (times[-1] - times[0])


def now() -> float:
    return time.perf_counter()
