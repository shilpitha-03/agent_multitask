"""Counterfactually balanced layout groups for scripted demonstrations (pure numpy).

Shared by the WSL group sampler (sim/datagen/sample_groups.py) and the Isaac generator
(scripts/datagen/generate_sharpener_cube_cf.py). Twin v6 (SO101_JOINTS=v3, SO101_ACTUATOR=v3, SO101_MAT=v4,
SO101_OBJECTS=v2b, SO101_WRIST_CAMERA=v3b, SO101_APPEARANCE=v2).

A layout group is one scene - cube positions A and B (each x, y, yaw), one sharpener pose, the two cups at their
fixed nominal poses - plus one shared human-like survey (rest -> rise -> survey hold, identical commands) and one
appearance sample. It is executed as six episodes that differ only in the cube colours at A/B and the instruction:

    1  red@A yellow@B -> red cube        4  yellow@A red@B -> red cube
    2  red@A yellow@B -> yellow cube     5  yellow@A red@B -> yellow cube
    3  red@A yellow@B -> sharpener       6  yellow@A red@B -> sharpener

so every cube position is a red-cube target and a yellow-cube target equally often, and nothing before the end of
the survey depends on the instruction.
"""

import math

import numpy as np

from .joint_map import real_to_sim, sim_to_real
from .servo_response import ARM_DELAY_V3, GRIP_DELAY, PLAY_B_DOWN, PLAY_B_UP, PLAY_C

TASKS = (("red_cube", "brown_cup"), ("yellow_cube", "brown_cup"), ("sharpener", "red_cup"))
EPISODES = (("original", 0), ("original", 1), ("original", 2), ("swapped", 0), ("swapped", 1), ("swapped", 2))
# Real rest pose (so_follower degrees), as REST_POSE_REAL in sharpener_cube_env_cfg.py (asserted equal there)
REST_POSE_REAL = (-5.85, 0.48, -0.7, 59.21, -0.31, 99.0)

# --- spatial distributions (env frame = robot base frame, x forward, y left, metres) --------------------------------
# Familiar: where the real demos had the objects, in the twin v6 frame (multi-frame camera fits of 120 real episodes,
# the real-replay reconstruction (reconstruction_v6.json, not published), p5-p95 rounded outward):
#   cubes x 0.202-0.221, y 0.037-0.119; sharpener x 0.204-0.221, y -0.097..-0.041.
# (real_robot.json "object_bands", x 0.16-0.20, came from grasp-tip FK with the v1 joint zeros, ~2.5 cm too near.)
# Both cubes use the same box.
FAMILIAR = {"cube": np.array([[0.200, 0.035], [0.225, 0.122]]), "sharpener": np.array([[0.200, -0.100], [0.225, -0.040]])}
# Expanded: the existing wide candidate box (placement.WIDE), for all three objects.
WIDE = np.array([[0.15, -0.14], [0.25, 0.12]])
# Coverage cells of the wide box for the cube positions: depth near/far x lateral left/centre/right.
DEPTH = {"N": (0.15, 0.20), "F": (0.20, 0.25)}
LATERAL = {"L": (0.0333, 0.12), "C": (-0.0533, 0.0333), "R": (-0.14, -0.0533)}
CELLS = [d + l for d in DEPTH for l in LATERAL]  # NL NC NR FL FC FR


def cell_box(cell):
    (x0, x1), (y0, y1) = DEPTH[cell[0]], LATERAL[cell[1]]
    return np.array([[x0, y0], [x1, y1]])


def pair_type(a, b):
    if a[0] == b[0]:
        return "lateral"  # same depth band, side by side
    return "depth" if a[1] == b[1] else "diagonal"  # one behind the other / diagonal


def expanded_schedule(n):
    """Cell pairs (A, B) for n expanded groups: all 15 unordered pairs of distinct cells (6 lateral, 3 depth,
    6 diagonal), the first six covering every cell and two of each type, then the rest; past 15 it starts over."""
    first = [("NL", "NR"), ("FL", "FC"), ("NC", "FC"), ("NL", "FR"), ("FL", "NC"), ("NR", "FR")]
    allp = [(a, b) for i, a in enumerate(CELLS) for b in CELLS[i + 1:]]
    rest = [p for p in allp if p not in first and p[::-1] not in first]
    order = first + rest
    return [order[k % len(order)] for k in range(n)]


def objects_for(group, arrangement):
    """{name: (x, y, yaw)} for 'original' (red at A) or 'swapped' (yellow at A); the sharpener never moves."""
    a, b = tuple(group["pos_A"]), tuple(group["pos_B"])
    red, yel = (a, b) if arrangement == "original" else (b, a)
    return {"red_cube": red, "yellow_cube": yel, "sharpener": tuple(group["sharpener"])}


# --- appearance ---------------------------------------------------------------------------------------------------
APPEARANCE_RANGES = {
    "light_scale": (0.7, 1.3),  # both lights x s (the requested 0.7-1.3 x nominal) ...
    "light_ratio": (0.95, 1.05),  # ... each x its own small factor (dome/overhead balance), result clipped to 0.68-1.32
    "exposure": (0.92, 1.08),  # post-tone-map gain (camera exposure)
    "combined": (0.70, 1.30),  # light_scale x exposure kept inside this (no compounding extremes)
    "cast": (0.97, 1.03),  # per-channel camera colour cast, on top of the calibrated gain
    "color_jitter": 0.04,  # per-channel albedo factor 1 +- this, plain-colour materials (no hue augmentation)
    "texture_jitter": 0.05,  # per-channel texture scale 1 +- this (mat, walls)
}


def sample_appearance(rng):
    r = APPEARANCE_RANGES
    for _ in range(1000):
        s, e = rng.uniform(*r["light_scale"]), rng.uniform(*r["exposure"])
        if r["combined"][0] <= s * e <= r["combined"][1]:
            break
    dome, ceil = (float(np.clip(s * rng.uniform(*r["light_ratio"]), 0.68, 1.32)) for _ in range(2))
    return {"light_scale": float(s), "dome_scale": dome, "ceiling_scale": ceil, "exposure": float(e),
            "cast": [float(v) for v in rng.uniform(*r["cast"], 3)], "material_seed": int(rng.integers(2**31 - 1)),
            "color_jitter": r["color_jitter"], "texture_jitter": r["texture_jitter"]}


# --- human task-space statistics in the twin v6 frame ---------------------------------------------------------------
# The planner's grasp/carry/release tilt and height ranges were measured with joint map v1, whose joint zeros were
# off by up to ~15 deg (wrist_flex); in the v3 frame its releases came out ~2 cm low and ~15 deg too upright, which
# needs elbow < -125 deg (outside every human demo). Re-measured with joint map v3 FK on the 120 real episodes
# (grasp = first frame the gripper action < 30, release = first frame after it > 40, carry = highest tip between;
# so101-sim/ (calibration workspace, not published) datagen_cf/real_task_stats_v3.py), 10th-90th percentiles. Signed tilt: + = tip leaning outward.
HUMAN_V3 = {
    "grasp_lean_back": {"red_cube": (-2.9, 13.6), "yellow_cube": (-2.9, 13.6), "sharpener": (3.4, 16.8)},  # = -tilt
    "carry_tilt": (25.7, 42.0),
    "release_tilt": (38.7, 53.0),
    "carry_z": (0.164, 0.201),
    "release_z": {"cube": (0.095, 0.116), "sharpener": (0.094, 0.124)},
}


REAL_WRIST_ROLL_DEG = (-22.0, 35.5)  # real units; real dataset action range [-22.2, 35.8]


def configure_planner(planner):
    """Set a ScriptedPickPlace's human ranges to the v6-frame values above."""
    planner.grasp_tilt = dict(HUMAN_V3["grasp_lean_back"])
    planner.carry_tilt, planner.release_tilt = HUMAN_V3["carry_tilt"], HUMAN_V3["release_tilt"]
    planner.carry_z, planner.release_z = HUMAN_V3["carry_z"], dict(HUMAN_V3["release_z"])
    # wrist roll inside the real robot's range: the real wrist_roll never goes below -22.2 deg (action min over all 122
    # demos; cube grasps saturate there, p10 -21.7) nor above 35.8 deg. The face-aligned roll of off-axis cubes would
    # need down to -45 deg, which the real arm cannot do; within this range the planner picks the best-aligned roll
    # (humans grasp such cubes off-face too: roll ~ -0.37 x azimuth - 9 deg, clipped at -22).
    lo, hi = (real_to_sim(np.array([0, 0, 0, 0, d, 0.0]))[4] for d in REAL_WRIST_ROLL_DEG)
    planner.roll_limits = (min(lo, hi), max(lo, hi))
    return planner


# --- servo-consistent commands ------------------------------------------------------------------------------------
def servo_commands(q_plan, shared_end, precise=None, ramp=6, window=5, v_on=0.05, v_on_precise=0.003):
    """Real-degree joint commands (T, 6) for a planned joint trajectory (T, 6, sim rad), so that the twin's servo
    model (servo_response v3: arm 2-frame delay + direction-dependent stop-short band, gripper 2-frame delay + lag)
    drives the joints along the plan - the way the human leader arm leads the real follower in the dataset.

    Arm joint j: command(t) = plan(t + delay) - c_j + offset_j(t), with offset = +b_up while the joint is moving up,
    -b_down while moving down, held when it stops. "Moving" is the plan's trend over +-window frames above v_on deg per
    frame, so the slow +-1 deg wobble inside the dead band does not flip it (the real follower does not track such small
    reversals either); in `precise` frames (boolean mask: descent, close, lift - no wobble there) the threshold is
    v_on_precise, so even slow joints in the straight-line descent land on the plan. An offset change is ramped over `ramp` frames (smooth command; the joint dwells meanwhile,
    as the real servo does). Gripper: command(t) = plan(t + delay).

    Frames <= shared_end look ahead only into the shared plan with its last pose held, so the commands of the
    pre-decision phase are identical for every target of a layout group."""
    real = sim_to_real(np.asarray(q_plan, float))
    T, d, se = len(real), ARM_DELAY_V3, int(shared_end)
    shared_ext = np.concatenate([real[: se + 1], np.repeat(real[se: se + 1], d + window + 1, 0)])

    def ahead(t, k):  # plan pose k frames after t, as seen from frame t
        if t <= se:
            return shared_ext[min(t + k, len(shared_ext) - 1)]
        return real[min(t + k, T - 1)]

    precise = np.zeros(T, bool) if precise is None else np.asarray(precise, bool)
    cmds = np.empty_like(real)
    off, start, target, age = np.zeros(5), np.zeros(5), np.zeros(5), np.full(5, ramp)
    for t in range(T):
        y = ahead(t, d)[:5] - PLAY_C
        trend = (ahead(t, d + window)[:5] - (real[max(t + d - window, 0)][:5] if t > se else
                 shared_ext[max(t + d - window, 0)][:5])) / (2 * window)
        thr = v_on_precise if precise[min(t + d, T - 1)] else v_on
        for j in range(5):
            tgt = PLAY_B_UP[j] if trend[j] > thr else (-PLAY_B_DOWN[j] if trend[j] < -thr else target[j])
            if tgt != target[j]:
                start[j], target[j], age[j] = off[j], tgt, 0
            if age[j] < ramp:
                age[j] += 1
                s = age[j] / ramp
                off[j] = start[j] + (target[j] - start[j]) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        cmds[t, :5] = y + off
        cmds[t, 5] = ahead(t, GRIP_DELAY)[5]
    return cmds


def precise_mask(plan, margin=10):
    """Frames of the descent, close and lift phases (+- margin), for servo_commands."""
    m = np.zeros(len(plan.q), bool)
    a, b = plan.phases["descent"][0], plan.phases["lift"][1]
    m[max(a - margin, 0): b + margin + 1] = True
    return m


def simulate_servo(cmds, q0_real):
    """Joint targets the twin receives (real deg) when `cmds` go through servo_response v3 (for checks)."""
    from .servo_response import ServoResponse

    s = ServoResponse(q0_real, version="v3")
    return np.array([s(c) for c in cmds])


# --- object surface samples (object frame; for survey visibility and colour) ----------------------------------------
CUBE_H = 0.0125  # half edge
SHARP_HALF = (0.0175, 0.010, 0.0065)
TAPE = dict(r=0.040, h=0.049)  # brown cup (tape roll), objects v2b
RCUP = dict(r_bot=0.0325, r_top=0.0375, h=0.050)  # red cup, objects v2b
HALF_HEIGHT = {"red_cube": CUBE_H, "yellow_cube": CUBE_H, "sharpener": SHARP_HALF[2]}
CUP_HEIGHT_V2 = {"brown_cup": TAPE["h"], "red_cup": RCUP["h"]}


def _box_points(half, n=4, lo=0.2, hi=0.8):
    """Interior points (20-80 % of each face) of a box centred at the origin, with outward normals."""
    g = np.linspace(-1 + 2 * lo, -1 + 2 * hi, n)
    pts, nrm = [], []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for sgn in (-1, 1):
            for a in g:
                for b in g:
                    p = np.zeros(3)
                    p[ax], p[o[0]], p[o[1]] = sgn * half[ax], a * half[o[0]], b * half[o[1]]
                    n_ = np.zeros(3)
                    n_[ax] = sgn
                    pts.append(p)
                    nrm.append(n_)
    return np.array(pts), np.array(nrm)


def _wall_points(r0, r1, h, n_ang=24, n_h=4):
    """Outer wall of an upright frustum (radius r0 at the base z=0, r1 at z=h), 20-80 % of its height."""
    pts, nrm = [], []
    for k in range(n_ang):
        a = 2 * math.pi * k / n_ang
        for f in np.linspace(0.2, 0.8, n_h):
            r = r0 + f * (r1 - r0)
            pts.append([r * math.cos(a), r * math.sin(a), f * h])
            nrm.append([math.cos(a), math.sin(a), 0.0])
    return np.array(pts), np.array(nrm)


def surface_samples(name):
    """(points, normals) in the object frame: cubes/sharpener centred at their root, cups from their base."""
    if name in ("red_cube", "yellow_cube"):
        return _box_points((CUBE_H,) * 3)
    if name == "sharpener":
        return _box_points(SHARP_HALF)
    if name == "brown_cup":
        return _wall_points(TAPE["r"], TAPE["r"], TAPE["h"])
    return _wall_points(RCUP["r_bot"], RCUP["r_top"], RCUP["h"])


def quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# --- colour -------------------------------------------------------------------------------------------------------
def srgb_to_lab(rgb):
    """sRGB uint8-range (N, 3) -> CIELAB D65 (N, 3)."""
    c = np.asarray(rgb, float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def rgb_to_hsv_cv(rgb):
    """OpenCV-convention HSV of one RGB triple (H 0-180, S and V 0-255)."""
    r, g, b = (float(v) / 255.0 for v in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d == 0:
        h = 0.0
    elif mx == r:
        h = (60 * (g - b) / d) % 360
    elif mx == g:
        h = 60 * (b - r) / d + 120
    else:
        h = 60 * (r - g) / d + 240
    return [h / 2, 0.0 if mx == 0 else 255 * d / mx, 255 * mx]
