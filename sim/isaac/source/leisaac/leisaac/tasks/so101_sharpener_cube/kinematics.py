"""Exact kinematics of the twin's SO101 (numpy): FK from the USD's revolute-joint frames, and an IK for scripted
grasps (jaw tip position + signed approach tilt, wrist roll lining the jaws up with an object).

Frames: env frame = robot base frame of the real setup (x forward, y left, z up, metres). The USD articulation is
placed at ROBOT_POS with yaw +90 deg (see sharpener_cube_env_cfg.py). Joint angles are sim radians in USD order
(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll).
"""

import math

import numpy as np

ROBOT_POS = np.array([0.01526, -0.02032, -0.03375])
ROBOT_YAW = math.pi / 2
TIP_OFFSET = np.array([0.012, -0.0002, -0.0981])  # jaw tip in the gripper frame (menagerie "gripperframe" site)
CLOSE_AXIS = np.array([1.0, 0.0, 0.0])  # jaw closing direction in the gripper frame (jaw hinge is about -y)
APPROACH_AXIS = np.array([0.0, 0.0, -1.0])  # gripper -> jaw tip
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# sim-radian limits the twin enforces (USD limits, shoulder_lift/wrist_flex widened to the real arm's range)
ARM_LIMITS = np.array([[-1.92, 1.92], [-1.8, 1.8], [-1.745, 1.571], [-2.2, 2.2], [-2.79, 2.79]])


def _quat_wxyz_to_mat(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _rz(q):
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class SO101Kinematics:
    def __init__(self, usd_path: str):
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(usd_path)
        frames = {}
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.RevoluteJoint):
                j = UsdPhysics.RevoluteJoint(prim)
                assert j.GetAxisAttr().Get() == "Z" and tuple(j.GetLocalPos1Attr().Get()) == (0, 0, 0)
                r = j.GetLocalRot0Attr().Get()
                frames[prim.GetName()] = (np.array(j.GetLocalPos0Attr().Get(), float),
                                          _quat_wxyz_to_mat(r.GetReal(), *r.GetImaginary()))
        self.frames = [frames[n] for n in ARM_JOINTS]
        self.R_root = _rz(ROBOT_YAW)

    def fk(self, q):
        """(tip position, gripper rotation) in the env frame."""
        R, p = self.R_root, ROBOT_POS.copy()
        for (p0, R0), qi in zip(self.frames, q[:5]):
            p = p + R @ p0
            R = R @ R0 @ _rz(qi)
        return p + R @ TIP_OFFSET, R

    @staticmethod
    def tilt_axis(tip, tilt):
        """Desired approach axis (gripper -> jaw tip): down, leaning `tilt` rad in the arm's vertical plane.
        Positive leans the jaw tip outward (away from the robot), negative back toward it. Human demos grasp at
        about -23 deg, carry at about +34 deg and release at about +29 deg."""
        radial = tip[:2] / max(np.linalg.norm(tip[:2]), 1e-6)
        return np.array([math.sin(tilt) * radial[0], math.sin(tilt) * radial[1], -math.cos(tilt)])

    def ik(self, tip, tilt, q0, roll=None, iters=100, tol=2e-4):
        """Joints reaching jaw-tip `tip` with approach `tilt`. The first four joints solve position + tilt (DLS with
        finite differences); wrist_roll is `roll` if given, else kept from q0. Returns (q, position error m)."""
        q = np.array(q0, float)[:5].copy()
        if roll is not None:
            q[4] = roll
        w_axis = 0.05  # metres per unit axis error
        for _ in range(iters):
            p, R = self.fk(q)
            a = R @ APPROACH_AXIS
            err = np.concatenate([tip - p, w_axis * (self.tilt_axis(tip, tilt) - a)])
            if np.linalg.norm(err[:3]) < tol and np.linalg.norm(err[3:]) < w_axis * 2e-3:
                break
            J = np.zeros((6, 4))
            for k in range(4):
                dq = q.copy()
                dq[k] += 1e-5
                pk, Rk = self.fk(dq)
                J[:3, k] = (pk - p) / 1e-5
                J[3:, k] = w_axis * (Rk @ APPROACH_AXIS - a) / 1e-5
            lam = 1e-4
            q[:4] += J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
            q[:4] = np.clip(q[:4], ARM_LIMITS[:4, 0] + 0.02, ARM_LIMITS[:4, 1] - 0.02)
        return q, float(np.linalg.norm(tip - self.fk(q)[0]))

    def roll_for(self, q, grasp_yaw, symmetry, limits=(-2.6, 2.6)):
        """wrist_roll that makes the jaws close along world yaw `grasp_yaw` (mod `symmetry` rad), nearest to the
        current roll q[4]."""
        best, best_cost = q[4], np.inf
        for r in np.linspace(*limits, 361):
            qq = q.copy()
            qq[4] = r
            c = self.fk(qq)[1] @ CLOSE_AXIS
            ang = math.atan2(c[1], c[0]) - grasp_yaw
            d = abs((ang + symmetry / 2) % symmetry - symmetry / 2)
            cost = d + 0.05 * abs(r - q[4])
            if cost < best_cost:
                best, best_cost = r, cost
        return best
