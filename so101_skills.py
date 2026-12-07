"""
SO-101 skill API for a CaP-X-style code-as-policy agent.

Rule (same as CaP-X ApiBase): every function returned by `functions()` is
shown to the LLM as  name(signature) + docstring. The docstrings ARE the
model's documentation, so keep them precise (units, frames, return types).

Wire the `_robot_*` hooks to your existing classical pipeline (A1 code):
FK/IK, joint moves, gripper. Nothing here assumes a specific LeRobot version.

Frames: base frame = SO-101 base link, metres. Table plane is z = TABLE_Z.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

# ----------------------------------------------------------------- config --
TABLE_Z = 0.0                      # table height in base frame (m)
WORKSPACE = dict(x=(0.10, 0.38), y=(-0.22, 0.22), z=(0.0, 0.25))  # hard clamp
OBJECT_HEIGHT = {"cube": 0.025, "pencil sharpener": 0.03}         # metres, measure yours
CONTAINERS = {                      # fixed drop poses (base frame), measure once
    "brown cup": np.array([0.20, -0.15, 0.10]),   # cardboard holder, cubes go here
    "red cup":   np.array([0.20,  0.15, 0.10]),   # sharpener goes here
}
LOOK_POSES = {                       # joint configs where the wrist cam sees the table
    "center": None, "left": None, "right": None, "near": None,  # TODO: record from teleop
}
HUE = {"red": [(0, 10), (170, 180)], "yellow": [(20, 35)]}         # OpenCV HSV hue ranges


@dataclass
class Calib:
    K_wrist: np.ndarray             # (3,3) wrist intrinsics
    T_ee_cam: np.ndarray            # (4,4) hand-eye result: camera pose in EE frame
    K_top: np.ndarray | None = None
    T_base_top: np.ndarray | None = None   # (4,4) top camera pose in base frame (ChArUco)


@dataclass
class SO101Skills:
    robot: Any                       # your robot handle (LeRobot SO101Follower or wrapper)
    detector: Callable[[np.ndarray, str], list[dict]]   # Grounding DINO: (rgb, text) -> [{box, score, label}]
    get_wrist_rgb: Callable[[], np.ndarray]
    calib: Calib
    get_top_rgb: Callable[[], np.ndarray] | None = None
    dry_run: bool = False            # True: log motions, don't move
    log: list[str] = field(default_factory=list)

    # ------------------------------------------------ exposed to the LLM --
    def functions(self) -> dict[str, Callable]:
        return {
            # task-level skills (prefer these)
            "search": self.search,
            "pick": self.pick,
            "place_in": self.place_in,
            "is_holding": self.is_holding,
            "scene_report": self.scene_report,
            # lower-level tools (for recovery / custom behaviour)
            "detect": self.detect,
            "locate": self.locate,
            "go_home": self.go_home,
            "go_look_pose": self.go_look_pose,
            "move_to": self.move_to,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
        }

    # ============================ task-level skills ======================
    def search(self, query: str, views: list[str] | None = None) -> dict | None:
        """Visit wrist-camera look poses until `query` is found on the table.

        Args:
            query: object description, e.g. "red cube", "yellow cube", "pencil sharpener".
            views: look-pose names to try in order. Default: all of
                ["center", "left", "right", "near"].

        Returns:
            Same dict as `locate()` for the best detection, or None if not found
            in any view. The arm is left at the view where it was found.
        """
        for v in views or list(LOOK_POSES):
            self.go_look_pose(v)
            hit = self.locate(query)
            if hit is not None:
                print(f"[search] found {query} from view '{v}' at {np.round(hit['xyz'], 3)}")
                return hit
        print(f"[search] {query} NOT found in views {views or list(LOOK_POSES)}")
        return None

    def pick(self, query: str, target: dict | None = None) -> bool:
        """Top-down grasp of one object, re-localising from close range first.

        Args:
            query: object description ("red cube", "pencil sharpener", ...).
            target: optional result of `search()`/`locate()`. If None, calls search().

        Returns:
            True if the gripper is holding something afterwards (see is_holding()),
            False otherwise. On failure the gripper is opened and the arm lifted.
        """
        target = target or self.search(query)
        if target is None:
            return False
        # coarse approach, then re-detect from 12 cm above for a precise fix
        self.move_to(target["xyz"] + [0, 0, 0.12], yaw=target["yaw"])
        refined = self.locate(query) or target
        xyz, yaw = refined["xyz"], refined["yaw"]
        self.open_gripper()
        self.move_to(xyz + [0, 0, 0.05], yaw=yaw)
        self.move_to(xyz + [0, 0, 0.005], yaw=yaw)
        self.close_gripper()
        self.move_to(xyz + [0, 0, 0.10], yaw=yaw)
        ok = self.is_holding()
        if not ok:
            self.open_gripper()
        print(f"[pick] {query}: {'holding' if ok else 'FAILED (gripper empty)'}")
        return ok

    def place_in(self, container: str) -> bool:
        """Carry the held object over a container and release it.

        Args:
            container: one of "brown cup" (cubes) or "red cup" (pencil sharpener).

        Returns:
            True if the object was released over the container. Does not check
            that it landed inside; use scene_report() for that.
        """
        if container not in CONTAINERS:
            raise ValueError(f"unknown container {container!r}; options {list(CONTAINERS)}")
        if not self.is_holding():
            print("[place_in] not holding anything")
            return False
        drop = CONTAINERS[container]
        self.move_to(drop + [0, 0, 0.05])
        self.move_to(drop)
        self.open_gripper()
        self.move_to(drop + [0, 0, 0.06])
        print(f"[place_in] released over {container}")
        return True

    def is_holding(self) -> bool:
        """Return True if the gripper is closed on an object.

        Uses gripper position after closing: fully closed means it missed.
        """
        return self._robot_gripper_opening() > 0.08   # TODO: tune (normalised 0..1)

    def scene_report(self) -> str:
        """Text summary of what the cameras currently see (top camera if present,
        else wrist camera). Use it to check progress, e.g. whether an object is
        still on the table after a pick.

        Returns:
            Multi-line string like "red cube: on table at (0.25, 0.03)".
        """
        lines = []
        for q in ["red cube", "yellow cube", "pencil sharpener"]:
            hit = self.locate(q, camera="top" if self.get_top_rgb else "wrist")
            lines.append(f"{q}: " + (f"on table at {np.round(hit['xyz'][:2], 3)} (score {hit['score']:.2f})"
                                     if hit else "not visible"))
        lines.append(f"gripper holding: {self.is_holding()}")
        return "\n".join(lines)

    # ============================ perception tools =======================
    def detect(self, query: str, camera: str = "wrist") -> list[dict]:
        """Open-vocabulary detection (Grounding DINO) with a colour check.

        Args:
            query: e.g. "red cube". Colour words are verified with HSV inside the box,
                because Grounding DINO is unreliable at telling colours apart.
            camera: "wrist" or "top".

        Returns:
            List of {"box": [x0, y0, x1, y1] pixels, "center": (u, v), "score": float},
            sorted by score, highest first. Empty list if nothing found.
        """
        rgb = self.get_wrist_rgb() if camera == "wrist" else self.get_top_rgb()
        color = next((c for c in HUE if c in query), None)
        noun = query.replace(color, "").strip() if color else query
        dets = self.detector(rgb, noun)
        out = []
        for d in dets:
            x0, y0, x1, y1 = map(int, d["box"])
            if color and not self._color_ok(rgb[y0:y1, x0:x1], color):
                continue
            out.append({"box": [x0, y0, x1, y1], "center": ((x0 + x1) / 2, (y0 + y1) / 2),
                        "score": float(d["score"])})
        return sorted(out, key=lambda d: -d["score"])

    def locate(self, query: str, camera: str = "wrist") -> dict | None:
        """3D position of an object on the table from one monocular image.

        Back-projects the detection centre and intersects the ray with the plane
        z = TABLE_Z + object_height / 2 (works because objects rest on the table).

        Args:
            query: object description.
            camera: "wrist" or "top".

        Returns:
            {"xyz": (3,) np.ndarray base frame metres, "yaw": float radians
             (grasp rotation about z), "score": float} or None if not detected.
        """
        dets = self.detect(query, camera)
        if not dets:
            return None
        d = dets[0]
        K, T = (self.calib.K_wrist, self._robot_fk() @ self.calib.T_ee_cam) if camera == "wrist" \
            else (self.calib.K_top, self.calib.T_base_top)
        h = TABLE_Z + next((v for k, v in OBJECT_HEIGHT.items() if k in query), 0.02) / 2
        xyz = _pixel_to_plane(d["center"], K, T, h)
        rgb = self.get_wrist_rgb() if camera == "wrist" else self.get_top_rgb()
        yaw = _yaw_in_box(rgb, d["box"], T)
        return {"xyz": xyz, "yaw": yaw, "score": d["score"]}

    # ============================ motion tools ===========================
    def go_home(self) -> None:
        """Move to the rest/home joint configuration."""
        self._robot_home()

    def go_look_pose(self, name: str = "center") -> None:
        """Move to a stored pose where the wrist camera looks down at the table.

        Args:
            name: one of "center", "left", "right", "near".
        """
        self._robot_move_joints(LOOK_POSES[name])

    def move_to(self, xyz, yaw: float = 0.0) -> None:
        """Move the gripper tip to `xyz` (base frame, metres), pointing straight
        down, rotated by `yaw` radians about z. Targets are clamped to the
        workspace; the SO-101 is 5-DOF, so only top-down poses are supported.
        """
        p = np.asarray(xyz, float).copy()
        for i, ax in enumerate("xyz"):
            lo, hi = WORKSPACE[ax]
            if not lo <= p[i] <= hi:
                print(f"[move_to] WARNING {ax}={p[i]:.3f} clamped to [{lo}, {hi}]")
                p[i] = np.clip(p[i], lo, hi)
        self.log.append(f"move_to {np.round(p, 3)} yaw={yaw:.2f}")
        if not self.dry_run:
            self._robot_move_pose(p, yaw)

    def open_gripper(self) -> None:
        """Open the gripper fully."""
        if not self.dry_run:
            self._robot_gripper(1.0)

    def close_gripper(self) -> None:
        """Close the gripper (stops on contact)."""
        if not self.dry_run:
            self._robot_gripper(0.0)

    # =================== hooks: wire to your classical pipeline ===========
    def _robot_fk(self) -> np.ndarray:            # (4,4) base->EE from current joints
        raise NotImplementedError
    def _robot_move_pose(self, xyz, yaw) -> None:  # IK + blocking joint move, top-down
        raise NotImplementedError
    def _robot_move_joints(self, q) -> None:
        raise NotImplementedError
    def _robot_home(self) -> None:
        raise NotImplementedError
    def _robot_gripper(self, frac: float) -> None:  # 0 closed .. 1 open, blocking
        raise NotImplementedError
    def _robot_gripper_opening(self) -> float:      # measured opening, 0..1
        raise NotImplementedError

    def _color_ok(self, crop: np.ndarray, color: str, min_frac: float = 0.25) -> bool:
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        sat = hsv[..., 1] > 80
        mask = np.zeros(sat.shape, bool)
        for lo, hi in HUE[color]:
            mask |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        return (mask & sat).mean() >= min_frac


# ------------------------------------------------------------- geometry --
def _pixel_to_plane(uv, K, T_base_cam, z_plane) -> np.ndarray:
    ray = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    o, d = T_base_cam[:3, 3], T_base_cam[:3, :3] @ ray
    s = (z_plane - o[2]) / d[2]
    return o + s * d


def _yaw_in_box(rgb, box, T_base_cam) -> float:
    """Dominant in-plane angle of the object (minAreaRect on Otsu mask), mapped
    to the base frame via the camera's rotation about z."""
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    ang_img = np.deg2rad(cv2.minAreaRect(max(cnts, key=cv2.contourArea))[2])
    cam_yaw = np.arctan2(T_base_cam[1, 0], T_base_cam[0, 0])
    return float((ang_img + cam_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)  # cube symmetry
