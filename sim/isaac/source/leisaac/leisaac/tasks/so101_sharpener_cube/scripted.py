"""Scripted pick-and-place trajectories for the twin that move like the human demos (numpy, no Isaac).

A demo is planned in full before it runs, as one joint target per 30 Hz frame (sim radians, the twin's absolute
joint action). Phases and their durations follow demo_stats.json (human demos, sampled between their 10th and
90th percentiles):
  rest -> rise to a survey pose -> hold -> lean out and approach (joint space) -> hover above the object
  -> straight descent -> close -> straight lift -> transport to the cup (one smooth arc through a raised mid-point)
  -> open -> pause -> rise back through a survey pose -> fold to rest.
Like every human demo, the arm first folds up (elbow ~-86, wrist_flex ~101, lift ~65 deg; jaws ~16 cm up) so the wrist
camera sees the whole workspace, then leans out and down to the object; it passes a similar pose on the way back.
Survey poses are drawn from the demos themselves (demo_stats.json "survey", from so101-sim/survey_stats.py).
The jaw tilt follows the demos: tip leaning back 15-28 deg at the grasp, forward ~34 deg while carrying. The wrist roll lines the jaws up with a cube face, or across the
sharpener's narrow side. Small slow wobbles on the arm joints during free motion keep demos from being identical.
"""

import json
import math
from dataclasses import dataclass

import numpy as np

from .joint_map import real_to_sim, sim_to_real

FPS = 30
GRASP_Z = {"red_cube": 0.0125, "yellow_cube": 0.0125, "sharpener": 0.0065}  # object centre height
GRASP_SYMMETRY = {"red_cube": math.pi / 2, "yellow_cube": math.pi / 2, "sharpener": math.pi}
GRASP_YAW_OFFSET = {"red_cube": 0.0, "yellow_cube": 0.0, "sharpener": math.pi / 2}  # close across the narrow side
CUP_HEIGHT = {"brown_cup": 0.048, "red_cup": 0.042}
HUMAN_ELBOW_MIN, HUMAN_LIFT_MAX = -125.0, 142.0  # real degrees: the demos stay within these (p1/p99)
HALF_HEIGHT = {"red_cube": 0.0125, "yellow_cube": 0.0125, "sharpener": 0.0065}
# grasp point offset along the jaw closing axis (+ = toward the moving jaw), m
CLOSE_SHIFT = {"red_cube": 0.0, "yellow_cube": 0.0, "sharpener": 0.0}
# jaw tilt at the grasp (deg, tip leaning back), first choice; the humans lean back 13-29 deg
GRASP_TILT = {"red_cube": (15.0, 28.0), "yellow_cube": (15.0, 28.0), "sharpener": (15.0, 28.0)}
SURVEY_NOISE_DEG = 1.5  # per joint, around a survey pose taken from one human demo
RISE_PEAK_SPEED = 2.0  # rad/s cap rising into the survey pose (humans' elbow peaks ~1.6, p90 ~1.8, but on a flatter
# profile than min-jerk: a 1.6 cap made the grasp ~0.7 s later than the humans')
RETURN_PEAK_SPEED = 2.0  # rad/s cap on the way back (humans: median ~1.7, p90 ~2.0)


def grip_sim(v):
    """Gripper value in real units (0 closed .. 100 open) -> sim radians."""
    return float(real_to_sim([0, 0, 0, 0, 0, v])[5])


def min_jerk(n):
    s = np.linspace(0, 1, max(int(n), 2))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


@dataclass
class Plan:
    q: np.ndarray  # (T, 6) joint targets, sim rad
    phases: dict  # name -> (first frame, last frame)
    info: dict


class PlanError(RuntimeError):
    pass


class ScriptedPickPlace:
    def __init__(self, kin, stats_path, ik_tol=0.002):
        self.kin, self.ik_tol = kin, ik_tol
        self.close_shift = dict(CLOSE_SHIFT)  # per object, m
        self.grasp_tilt = dict(GRASP_TILT)  # per object, deg
        # human ranges (10th-90th percentiles) for the carry and release; defaults as measured with joint map v1
        # (the counterfactual generator sets the values measured in the twin v6 / joint map v3 frame)
        self.carry_tilt = (30.0, 40.0)  # deg, tip leaning outward
        self.release_tilt = (22.0, 36.0)  # deg
        self.carry_z = (0.155, 0.195)  # m, jaw tip at the carry peak
        self.release_z = {"sharpener": (0.058, 0.072), "cube": (0.06, 0.085)}  # m, jaw tip when the jaws open
        self.roll_limits = (-2.6, 2.6)  # wrist_roll search range (rad, sim); counterfactual.configure_planner narrows it
        self.stats = json.loads(open(stats_path).read())
        self.g_open, self.g_hold = grip_sim(self.stats["grip_action_open"]), grip_sim(self.stats["grip_action_hold"])

    def _dur(self, rng, obj, key):
        p10, _, p90 = (self.stats["survey"] if obj is None else self.stats["tasks"][obj])[key]
        return rng.uniform(p10, p90)

    def _survey_pose(self, rng, key):
        poses = self.stats["survey"][key]
        deg = np.asarray(poses[rng.integers(len(poses))]) + rng.normal(0, SURVEY_NOISE_DEG, 5)
        return real_to_sim(np.append(deg, 100.0))[:5]

    def _ik(self, tip, tilt, q0, roll=None):
        q, err = self.kin.ik(np.asarray(tip, float), tilt, q0, roll=roll)
        if err > self.ik_tol:
            raise PlanError(f"IK miss {err * 1000:.1f} mm at {np.round(tip, 3)}")
        return q

    def plan(self, rng, q_rest, obj, obj_pose, cup, cup_xy, shared_seed=None, obj_z=None):
        """obj_pose (x, y, yaw) and cup_xy in the env frame; q_rest (6,) sim rad. Returns a Plan.
        The grasp tilt is sampled like the human demos (-15..-28 deg); far objects the arm cannot reach with
        that lean are retried with less lean.
        Counterfactual groups (scripts/datagen/generate_sharpener_cube_cf.py), both optional (None = as before):
          shared_seed  the pre-decision part (rest, rise, survey pose, survey hold, slow joint wobble) is drawn from
                       its own generator seeded with this, so every plan with the same seed and q_rest shares it
                       exactly, whatever the target; plan.info["shared_end"] is its last frame
          obj_z        the object's centre height on the (warped) mat, instead of GRASP_Z (flat table)"""
        # signed jaw tilt (+ = tip leans outward), from the human demos' 10th-90th percentiles
        err = None
        for tilt_deg in (-rng.uniform(*self.grasp_tilt[obj]), -rng.uniform(5, 12), rng.uniform(0, 8)):
            try:
                return self._plan(rng, q_rest, obj, obj_pose, cup, cup_xy, math.radians(tilt_deg), shared_seed, obj_z)
            except PlanError as e:
                err = e
        raise err

    def _plan(self, rng, q_rest, obj, obj_pose, cup, cup_xy, tilt, shared_seed=None, obj_z=None):
        x, y, yaw = obj_pose
        srng = rng if shared_seed is None else np.random.default_rng(shared_seed)  # pre-decision draws
        base_z = GRASP_Z[obj] if obj_z is None else float(obj_z)
        tilt_carry = math.radians(rng.uniform(*self.carry_tilt))
        tilt_release = math.radians(rng.uniform(*self.release_tilt))
        grasp = np.array([x, y, base_z]) + np.append(rng.uniform(-0.004, 0.004, 2), rng.uniform(-0.002, 0.003))
        grasp[2] = max(grasp[2], 0.004 + base_z - GRASP_Z[obj])
        hover = grasp + [0, 0, rng.uniform(0.025, 0.04)]
        lift = grasp + [0, 0, 0.05]
        kind = "sharpener" if obj == "sharpener" else "cube"
        if obj == "sharpener":  # long object, narrow cup: drop it lower and a little short of the centre
            rel_z = max(rng.uniform(*self.release_z[kind]), CUP_HEIGHT[cup] + HALF_HEIGHT[obj] + 0.012)
            radial = np.asarray(cup_xy) / np.linalg.norm(cup_xy)
            rel_xy = np.asarray(cup_xy) - 0.008 * radial + rng.uniform(-0.003, 0.003, 2)
        else:
            rel_z = max(rng.uniform(*self.release_z[kind]), CUP_HEIGHT[cup] + HALF_HEIGHT[obj] + 0.015)
            rel_xy = np.asarray(cup_xy) + rng.uniform(-0.004, 0.004, 2)
        release = np.array([*rel_xy, rel_z])
        # humans peak early in the carry (about a third of the way to the cup), 17-21 cm up
        carry = np.array([*(lift[:2] + rng.uniform(0.2, 0.45) * (release[:2] - lift[:2])), rng.uniform(*self.carry_z)])

        q_arm_rest = np.asarray(q_rest[:5], float)
        q_hover = self._ik(hover, tilt, q_arm_rest)
        roll = self.kin.roll_for(q_hover, yaw + GRASP_YAW_OFFSET[obj], GRASP_SYMMETRY[obj], limits=self.roll_limits)
        q_hover = self._ik(hover, tilt, q_hover, roll=roll)
        if self.close_shift.get(obj, 0.0):
            c = self.kin.fk(q_hover)[1] @ np.array([1.0, 0.0, 0.0])  # jaw closing axis in the world
            c = np.append(c[:2] / np.linalg.norm(c[:2]), 0.0)
            grasp, hover, lift = (v + self.close_shift[obj] * c for v in (grasp, hover, lift))
            q_hover = self._ik(hover, tilt, q_hover, roll=roll)

        segs, phases, t = [], {}, 0

        def add(name, arm, grip):
            nonlocal t
            arm = np.atleast_2d(arm)
            grip = np.broadcast_to(np.asarray(grip, float), (len(arm),))
            segs.append(np.column_stack([arm, grip]))
            phases[name] = (t, t + len(arm) - 1)
            t += len(arm)

        def joint_arc(q0, q1, n, q_via=None, na=None):
            """Smooth joint-space move, at rest at both ends. With q_via: two cubic Hermite pieces through it,
            passing q_via with the average velocity (no overshoot, unlike a Bezier control point).
            na: frames of the first piece (default: by joint distance); then each joint passes q_via with the
            harmonic mean of its two pieces' speeds (0 if it reverses there), which never overshoots."""
            if q_via is None:
                return q0 + min_jerk(n)[:, None] * (q1 - q0)
            if na is None:
                d0, d1 = np.abs(q_via - q0).max(), np.abs(q1 - q_via).max()
                na = max(2, int(round(n * d0 / max(d0 + d1, 1e-6))))
                v = (q1 - q0) / (n / FPS)  # rad/s through the via pose
            else:
                na = int(np.clip(na, 2, n - 1))
                da, db, ta, tb = q_via - q0, q1 - q_via, na / FPS, (n - na + 1) / FPS
                same = (np.sign(da) == np.sign(db)) & (np.abs(da) > 1e-9) & (np.abs(db) > 1e-9)
                v = np.where(same, 2 / (ta / np.where(same, da, 1) + tb / np.where(same, db, 1)), 0.0)
            nb = max(2, n - na + 1)  # the pieces share the via frame: n frames in total

            def hermite(pa, pb, va, vb, m):
                t = np.linspace(0, 1, m)[:, None]
                T = m / FPS
                h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
                return h00 * pa + h10 * T * va + h01 * pb + h11 * T * vb

            return np.concatenate([hermite(q0, q_via, 0 * v, v, na), hermite(q_via, q1, v, 0 * v, nb)[1:]])

        def line(p0, p1, n, q0):
            out, q = [], q0
            for s in min_jerk(n):
                q = self._ik(p0 + s * (p1 - p0), tilt, q, roll=roll)
                out.append(q)
            return np.array(out)

        def frames(key, src=obj, r=None):
            return int(round(self._dur(rng if r is None else r, src, key) * FPS))

        def n_staggered(q0, q1, vmax=RETURN_PEAK_SPEED):
            """Fewest frames for staggered() to stay under vmax rad/s (the slowest joint's window is >= 75%)."""
            return int(math.ceil(1.875 * np.abs(np.asarray(q1) - q0).max() / (vmax * 0.75) * FPS))

        def staggered(q0, q1, n, r=None):
            """Joint-space move where each joint runs its own min-jerk window inside the n frames (lift tends to
            lead, as in the demos), so the arm does not move like one rigid interpolation."""
            r = rng if r is None else r
            out = np.repeat(np.asarray(q0, float)[None], n, 0)
            for j in range(len(q0)):
                a = int(r.uniform(0, 0.05 if j == 1 else 0.15) * n)
                b = n - int(r.uniform(0, 0.1) * n)
                out[a:b, j] = q0[j] + min_jerk(b - a) * (q1[j] - q0[j])
                out[b:, j] = q1[j]
            return out

        g_rest = float(q_rest[5])
        add("rest", np.repeat(q_arm_rest[None], max(frames("idle_s", None, srng), 3), 0), g_rest)
        # rise into a survey pose (with shared_seed: identical for every target, see plan())
        q_survey = self._survey_pose(srng, "survey_poses_deg")
        n = max(frames("rise_s", None, srng), n_staggered(q_arm_rest, q_survey, RISE_PEAK_SPEED))
        add("rise", staggered(q_arm_rest, q_survey, n, srng), np.linspace(g_rest, self.g_open, n))
        add("survey", np.repeat(q_survey[None], max(frames("hold_s", None, srng), 2), 0), self.g_open)
        # slow lean out (covering lean_frac of the joint change), then on to the hover pose
        n_desc = frames("descent_s")
        n_lean = max(frames("lean_s", None), 10)
        n_app = max(frames("after_s", None) - n_desc, FPS)
        q_lean = q_survey + self._dur(rng, None, "lean_frac") * (q_hover - q_survey)
        add("approach", joint_arc(q_survey, q_hover, n_lean + n_app, q_lean, na=n_lean), self.g_open)
        q_grasp_line = line(hover, grasp, n_desc, q_hover)
        add("descent", q_grasp_line, self.g_open)
        q_grasp = q_grasp_line[-1]
        n = frames("close_s")
        add("close", np.repeat(q_grasp[None], n + 6, 0), np.r_[np.linspace(self.g_open, self.g_hold, n), [self.g_hold] * 6])
        q_lift_line = line(grasp, lift, frames("lift_s"), q_grasp)
        add("lift", q_lift_line, self.g_hold)
        q_lift = q_lift_line[-1]
        q_carry = self._ik(carry, tilt_carry, q_lift, roll=roll)
        q_release = self._ik(release, tilt_release, q_carry, roll=roll)
        add("transport", joint_arc(q_lift, q_release, frames("transport_s"), q_carry), self.g_hold)
        n = frames("open_s")
        add("open", np.repeat(q_release[None], n, 0), np.linspace(self.g_hold, self.g_open, n))
        add("pause", np.repeat(q_release[None], int(rng.uniform(0.2, 0.6) * FPS), 0), self.g_open)
        # back up through a survey pose, then fold to rest. The demos rise ~1.2 s after the jaws open, stay above
        # 12 cm for ~2 s (p10-p90 1.6-2.6) and fold down in ~1 s; their return_s also counts the idle end of each
        # recording, so these moves are sized by speed, and the idle goes into "settle".
        q_ret = self._survey_pose(rng, "return_poses_deg")
        n_up = max(int(rng.uniform(1.2, 1.8) * FPS), n_staggered(q_release, q_ret))
        n_dwell = int(rng.uniform(0.0, 0.4) * FPS) + 1
        n_down = max(int(rng.uniform(1.2, 1.8) * FPS), n_staggered(q_ret, q_arm_rest))
        add("return", staggered(q_release, q_ret, n_up), self.g_open)
        add("return_survey", np.repeat(q_ret[None], n_dwell, 0), self.g_open)
        add("fold", staggered(q_ret, q_arm_rest, n_down), np.linspace(self.g_open, g_rest, n_down))
        add("settle", np.repeat(q_arm_rest[None], int(rng.uniform(0.5, 1.5) * FPS), 0), g_rest)

        q = np.concatenate(segs)
        from .joint_map import JOINT_LIMITS_RAD, JOINTS
        from .kinematics import ARM_LIMITS

        # the limits the twin enforces: the USD ones, widened at startup by JOINT_LIMITS_RAD (in joint map v3 the
        # real rest pose needs shoulder_lift -1.845 rad, inside v3's widened +-1.9; for v1 these equal ARM_LIMITS)
        ARM_LIMITS = np.array([JOINT_LIMITS_RAD.get(n, lim) for n, lim in zip(JOINTS[:5], ARM_LIMITS.tolist())], float)
        if (q[:, :5] < ARM_LIMITS[:, 0]).any() or (q[:, :5] > ARM_LIMITS[:, 1]).any():
            raise PlanError("trajectory leaves the joint limits")
        if np.abs(np.diff(q[:, :5], axis=0)).max() * FPS > 3.0:
            raise PlanError("trajectory too fast (> 3 rad/s)")
        real = sim_to_real(q)
        if real[:, 2].min() < HUMAN_ELBOW_MIN or real[:, 1].max() > HUMAN_LIFT_MAX:
            raise PlanError("posture outside the human demos' envelope")
        free = np.zeros(len(q))  # wobble only where the jaws are far from objects, fading in and out smoothly
        for name in ("rise", "survey", "approach", "transport", "return", "return_survey", "fold"):
            a, b = phases[name]
            free[a:b + 1] = np.sin(np.linspace(0, math.pi, b - a + 1)) ** 2
        tt = np.arange(len(q)) / FPS
        for j in range(4):  # the wobble's own draws come from srng, so the pre-decision frames match across targets
            amp, f, ph = math.radians(srng.uniform(0.3, 1.0)), srng.uniform(0.3, 0.8), srng.uniform(0, 2 * math.pi)
            q[:, j] += free * amp * np.sin(2 * math.pi * f * tt + ph)
        return Plan(q=q, phases=phases, info={"tilt_deg": [math.degrees(v) for v in (tilt, tilt_carry, tilt_release)], "roll": roll, "grasp": grasp.tolist(),
                                              "release": release.tolist(), "carry_z": carry[2],
                                              "survey_deg": sim_to_real(np.append(q_survey, 0))[:5].round(1).tolist(),
                                              "shared_end": phases["survey"][1]})
