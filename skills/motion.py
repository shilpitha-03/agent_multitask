"""Motion planning and execution shared by tools/pick_cube.py and skills/api.py.

Everything here works in the robot BASE frame, metres and radians internally (the skill API
converts to mm / deg). Planning reuses the classical pipeline's pick_place.Planner unchanged:
same IK, tilt/reach/table-clearance checks, asymmetric-jaw grasp offset (the TCP sits on the fixed
jaw's inner face, so it is offset from the object centre toward the fixed jaw).

A plan is a list of steps (description, [q6 waypoints in LeRobot degrees + gripper], kind).
pick_place.Arm.move interpolates linearly in joint space between waypoints.
"""
from __future__ import annotations

import time

import numpy as np

UP = np.array([0, 0, 1.0])
PLACE_MAX_TILT_DEG = 45.0


class MotionStopped(Exception):
    """Stop (Enter / Ctrl+C) or a blocked arm during a motion. The arm is already holding."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ------------------------------------------------------------------ planner set-up
def planner_args(PP, cfg_obj_size_mm, table_z_mm, a):
    """pick_place's own argument defaults, with these overrides (a = argparse-like namespace:
    approach_mm, lift_mm, grasp_z_offset_mm, speed, and optional gripper_open/closed, max_tilt_deg,
    miss_below)."""
    pa = PP.build_parser(leader_required=False).parse_args(
        ["--camera", "-", "--port", "-", "--id", "-", "--table-z-mm", str(table_z_mm),
         "--cube-size-mm", str(cfg_obj_size_mm), "--tray-top-mm", "0"])
    pa = PP.finish_args(pa)
    pa.approach_mm, pa.lift_mm, pa.grasp_z_offset_mm = a.approach_mm, a.lift_mm, a.grasp_z_offset_mm
    for k in ("gripper_open", "gripper_closed", "max_tilt_deg"):
        if getattr(a, k, None) is not None:
            setattr(pa, k, getattr(a, k))
    pa.speed_deg_s = a.speed
    pa.miss_below = getattr(a, "miss_below", None)
    if pa.miss_below is None:
        pa.miss_below = pa.gripper_closed + 3
    return pa


# ------------------------------------------------------------------ pick
def plan_rise(planner, kin, q_obs6, rise_mm):
    """Straight up from the look pose (fixed orientation), so the next move starts above the
    scene instead of sweeping the fingers across the table at camera height."""
    q_obs = np.asarray(q_obs6[:5], float)
    T0 = kin.fk(q_obs)
    p0 = T0[:3, 3]
    path, pr = planner.line(q_obs, p0, p0 + UP * rise_mm / 1000.0, T0[:3, :3], 90.0, 5)
    if pr:                       # e.g. from a stretched-out pose: let the gripper tilt while it rises
        path, pr = _rise_to(planner, kin, q_obs, p0[2] + rise_mm / 1000.0)
    return path, pr


def back_to_look(rise, q_obs6, grip):
    """Waypoints from the top of the rise back down to the look pose."""
    return [np.r_[rise[-1], grip]] + [np.r_[q, grip] for q in rise[-2::-1]] + [np.asarray(q_obs6, float)]


def gap_for_open(gap_table, open_value):
    """Jaw gap (mm) for a gripper open value, linear in the config table {open: gap_mm}."""
    ks, vs = zip(*sorted((float(k), float(v)) for k, v in gap_table.items()))
    return float(np.interp(open_value, ks, vs, left=vs[0] * open_value / ks[0], right=vs[-1]))


def open_for_gap(gap_table, gap_mm):
    """Smallest gripper open value giving at least gap_mm (inverse of gap_for_open)."""
    ks, vs = zip(*sorted((float(k), float(v)) for k, v in gap_table.items()))
    if gap_mm <= vs[0]:
        return ks[0] * gap_mm / vs[0]
    return float(np.interp(gap_mm, vs, ks))


def jaw_blockers(jaw_dir_xy, c_xy, half, clear, gap, jaw, obstacles):
    """What the open jaws would hit, seen from above, for one gripper angle (all lengths in m).

    jaw_dir_xy: unit direction from the fixed jaw to the moving jaw. The fixed jaw's inner face is
    half + clear from the object centre (on the -jaw_dir side), the moving jaw's inner face `gap` beyond
    it. The footprint is the rectangle from the back of the fixed jaw to the back of the moving jaw, as
    wide as a finger; everything in it (other than the target) is hit or ends up between the jaws.
    jaw: {"fixed_thickness", "moving_thickness", "finger_width", "margin"} (m).
    obstacles: [(name, kind, xy, radius)] circles (cups, other objects).
    Returns [(name, kind, shortfall_m)] for every obstacle closer than its radius + margin."""
    u = np.asarray(jaw_dir_xy, float)[:2]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    s0 = -(half + clear) - jaw["fixed_thickness"]
    s1 = -(half + clear) + gap + jaw["moving_thickness"]
    w = jaw["finger_width"] / 2.0
    hits = []
    for name, kind, xy, r in obstacles:
        d = np.asarray(xy, float)[:2] - np.asarray(c_xy, float)[:2]
        a, b = float(d @ u), float(d @ v)
        dx = max(s0 - a, 0.0, a - s1)
        dy = max(abs(b) - w, 0.0)
        dist = float(np.hypot(dx, dy))                 # 0 = the obstacle's centre is inside the footprint
        need = r + jaw["margin"]
        if dist < need:
            hits.append((name, kind, need - dist))
    return hits


def plan_pick(PP, planner, kin, pa, q_obs6, cube_xy, cube_yaw, rise_mm, rise=None, half_mm=None, grasp_z_mm=None,
              yaw_period=np.pi / 2, seeds=(), jaw_check=None, prefer_small_turn=False):
    """Steps [(desc, [q6 waypoints], kind)] for: rise, approach, descend, close, lift.
    Mirrors the pick half of pick_place.Planner.plan (same grasp geometry and checks).
    cube_xy: object centre (m, base frame). cube_yaw (rad): direction the jaws close along
    (TCP x = jaw axis); tried at cube_yaw + k * yaw_period.
    half_mm: half the object's width along the jaw axis (default cube_size / 2).
    grasp_z_mm: grasp height above the table (default: cube_top - half, i.e. the cube centre).
    rise: the look pose's rise path, when re-planning from the current (pre-grasp) pose after the
    close-up look; then q_obs6 is the current pose and no rise step is added.
    seeds: extra IK seed poses (5 joints, deg), tried only if the plan fails from the default seed
    (behaviour pick_ik_seeds). info["seed_index"] says which one worked (0 = default); for >0 the
    approach move is a different arm configuration, so the caller must plan a safe path to it.
    jaw_check: callable(jaw_dir_xy) -> list of blockers ([] = clear); gripper angles whose open jaws
    would hit something are not used (behaviour jaw_clearance_check). If every angle is blocked, the
    problem starts with "jaws blocked" and info["blocked"] = {angle_deg: blockers}.
    prefer_small_turn: among the seeds' solutions, the least tilt, then the least wrist roll change."""
    half = (pa.cube_size_mm / 2 if half_mm is None else half_mm) / 1000.0
    clear, d_fixed = pa.jaw_clearance_mm / 1000.0, pa.fixed_jaw_offset_mm / 1000.0
    g_open, g_closed = pa.gripper_open, pa.gripper_closed
    if pa.open_gap_mm is not None and pa.open_gap_mm < 2000 * half + pa.jaw_clearance_mm + 5:
        return [], ["open gap too small for the object"], {}
    zg = (pa.cube_top_mm / 1000.0 - half) if grasp_z_mm is None else grasp_z_mm / 1000.0
    z_grasp = max(planner.table_z + zg + pa.grasp_z_offset_mm / 1000.0,
                  planner.table_z + PP.MIN_TABLE_CLEAR_MM / 1000.0)
    c = np.array([cube_xy[0], cube_xy[1], z_grasp])

    def pick_points(R):
        g = c - planner.jaw_h(R) * (half + clear - d_fixed)
        return [g, g + UP * pa.approach_mm / 1000.0, g + UP * pa.lift_mm / 1000.0]

    steps = []
    grip_obs = float(q_obs6[5])
    if rise is None:
        rise, pr = plan_rise(planner, kin, q_obs6, rise_mm)
        if pr:
            return [], [f"rise from the look pose: {x}" for x in pr], {}
        steps.append((f"Rise {rise_mm:.0f} mm straight up from the look pose", [np.r_[q, grip_obs] for q in rise], "rise"))
        seed = rise[-1]
    else:
        rise, seed = [np.asarray(q, float) for q in rise], np.asarray(q_obs6[:5], float)

    n_yaw = max(1, int(round(2 * np.pi / yaw_period)))
    yaws = [cube_yaw + k * yaw_period for k in range(n_yaw)]
    if jaw_check is not None:
        az0 = planner.tilt_azimuth(seed, np.r_[c[:2], planner.table_z + 0.05])
        clear_yaws, blocked = [], {}
        for y in yaws:
            hits = jaw_check(planner.jaw_h(PP.R_grasp(y, 0.0, az0)))
            if hits:
                blocked[int(round(np.degrees(y))) % 360] = hits
            else:
                clear_yaws.append(y)
        if not clear_yaws:
            return steps, ["jaws blocked at every gripper angle"], {"blocked": blocked}
        yaws = clear_yaws
    seed_list = [np.asarray(seed, float)] + [np.asarray(q, float)[:5] for q in seeds]
    best, first_pr = None, None
    for i, sd in enumerate(seed_list):
        qs, R, pts, tilt, pr = planner.segment(sd, c[:2], pick_points, yaws)
        if pr:
            first_pr = first_pr or pr
            continue
        key = (tilt, abs(float(qs[0][4]) - float(seed_list[0][4])) if prefer_small_turn else i)
        if best is None or key < best[0]:
            best = (key, qs, R, pts, tilt, i)
        if i == 0 or not prefer_small_turn:
            break
    if best is None:
        return steps, [f"pick: {x}" for x in first_pr], {}
    _, qs, R, pts, tilt, seed_index = best
    grasp, pre, lift = pts
    steps.append((f"Move above the object, open gripper to {g_open:.0f} (TCP {np.round(pre * 1000)} mm, tilt {tilt} deg)",
                  [np.r_[qs[1], g_open]], "approach"))
    down, pr = planner.line(qs[1], pre, grasp, R, tilt + 5, 8, q_end=qs[0])
    if pr:
        return steps, [f"descend: {x}" for x in pr], {}
    steps.append((f"Descend beside the object (TCP {np.round(grasp * 1000)} mm)", [np.r_[q, g_open] for q in down], "descend"))
    steps.append((f"Close gripper to {g_closed:.0f}", [np.r_[down[-1], g_closed]], "close"))
    upq, pr = planner.line(down[-1], grasp, lift, R, tilt + 5, 8, q_end=qs[2])
    if pr:
        return steps, [f"lift: {x}" for x in pr], {}
    steps.append((f"Lift (TCP {np.round(lift * 1000)} mm)", [np.r_[q, g_closed] for q in upq], "lift"))
    info = {"tilt_deg": tilt, "grasp_mm": (grasp * 1000).round(1).tolist(), "pre_mm": (pre * 1000).round(1).tolist(),
            "lift_mm": (lift * 1000).round(1).tolist(), "jaw_level_mm": round(planner.jaw_level_mm(R), 1),
            "tcp_offset_mm": round((half + clear - d_fixed) * 1000, 1),
            "rise": [q.tolist() for q in rise], "down": [q.tolist() for q in down], "up": [q.tolist() for q in upq],
            "pre_q": qs[1].tolist(), "g_open": g_open, "g_closed": g_closed,
            "grasp_above_table_mm": round((z_grasp - planner.table_z) * 1000, 1),
            "yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), "seed_index": seed_index,
            "jaw_dir_xy": planner.jaw_h(R)[:2].tolist()}
    return steps, [], info


def plan_hover(planner, kin, pa, q_obs6, target, cube_yaw, rise_mm, rise=None, q_look6=None):
    """Rise, move above `target` (base frame, m) with the gripper CLOSED, straight down to it.
    Returns steps, problems, info (info['back'] = the steps back to the look pose).
    rise / q_look6: re-plan from the current pose after the close-up look (no rise step)."""
    g = pa.gripper_closed
    q_look6 = q_obs6 if q_look6 is None else q_look6
    if rise is None:
        rise, pr = plan_rise(planner, kin, q_obs6, rise_mm)
        if pr:
            return [], [f"rise from the look pose: {x}" for x in pr], {}
        seed, first = rise[-1], [(f"Rise {rise_mm:.0f} mm straight up from the look pose",
                                  [np.r_[q, q_obs6[5]] for q in rise], "rise")]
    else:
        rise, seed, first = [np.asarray(q, float) for q in rise], np.asarray(q_obs6[:5], float), []
    yaws = [cube_yaw + k * np.pi / 2 for k in range(4)]
    qs, R, pts, tilt, pr = planner.segment(seed, target[:2], lambda R: [target, target + UP * pa.approach_mm / 1000.0],
                                           yaws)
    if pr:
        return [], [f"hover: {x}" for x in pr], {}
    down, pr = planner.line(qs[1], pts[1], pts[0], R, tilt + 5, 6, q_end=qs[0])
    if pr:
        return [], [f"hover descent: {x}" for x in pr], {}
    steps = first + [
        (f"Move above the hover point, gripper closed (TCP {np.round(pts[1] * 1000)} mm, tilt {tilt} deg)",
         [np.r_[qs[1], g]], "approach"),
        (f"Lower to the hover point (TCP {np.round(pts[0] * 1000, 1)} mm)", [np.r_[q, g] for q in down], "hover")]
    back = [("Back up", [np.r_[q, g] for q in down[-2::-1]] + [np.r_[qs[1], g]], "back"),
            ("Back to the look pose", back_to_look(rise, q_look6, g), "back")]
    return steps, [], {"tilt_deg": tilt, "back": back, "rise": [q.tolist() for q in rise]}


def put_back_steps(info, q_obs6):
    """Reverse of the pick: lower, open, straight up, back to the look pose."""
    g_open, g_closed = info["g_open"], info["g_closed"]
    up, down, rise = [np.array(q) for q in info["up"]], [np.array(q) for q in info["down"]], [np.array(q) for q in info["rise"]]
    lower = up[-2::-1] + [down[-1]]
    raise_ = down[-2::-1] + [np.array(info["pre_q"])]
    return [("Lower the cube back down", [np.r_[q, g_closed] for q in lower], "put"),
            ("Open gripper", [np.r_[down[-1], g_open]], "put"),
            ("Straight up", [np.r_[q, g_open] for q in raise_], "put"),
            ("Back to the look pose", back_to_look(rise, q_obs6, g_open), "put")]


# ------------------------------------------------------------------ safe transfers
def segment_clear(kin, qa, qb, table_z, min_clear_m, obstacles=(), hold_drop_m=0.0, n=25):
    """Check the joint-space straight segment qa -> qb (5 joints, deg). The lowest point (TCP minus
    hold_drop_m: a held object hangs below the TCP) must stay min_clear_m above the table, and
    above top + 20 mm over each obstacle (xy, radius, top_z in m) footprint + 20 mm.
    Returns '' if clear, else the reason."""
    qa, qb = np.asarray(qa, float)[:5], np.asarray(qb, float)[:5]
    for s in np.linspace(0, 1, n):
        p = kin.fk(qa + (qb - qa) * s)[:3, 3]
        low = p[2] - hold_drop_m
        if low < table_z + min_clear_m - 1e-4:
            return f"passes {1000 * (low - table_z):.0f} mm above the table (< {1000 * min_clear_m:.0f})"
        for o in obstacles:
            name, xy, r, top = o[:4]
            clr = o[4] if len(o) > 4 else 0.02
            if np.hypot(*(p[:2] - xy)) < r + 0.02 and low < top + clr - 1e-4:
                return f"passes {1000 * (low - top):.0f} mm over the {name} rim (< {1000 * clr:.0f})"
    return ""


def _rise_to(planner, kin, q5, z_target):
    """Straight up from q5 (fixed orientation) to TCP z_target; returns waypoints (may be [])."""
    T = kin.fk(np.asarray(q5, float))
    p0 = T[:3, 3]
    if p0[2] >= z_target - 1e-4:
        return [], []
    steps = max(2, int(np.ceil((z_target - p0[2]) / 0.015)))
    path, pr = planner.line(np.asarray(q5, float), p0, np.r_[p0[:2], z_target], T[:3, :3], 90.0, steps)
    if not pr:
        return path, pr
    # The wrist-flex joint runs out of range lifting a pointing-down gripper from low poses, so let the
    # gripper tilt while it rises: IK for the point straight above (orientation almost free), accepted
    # if the joint-space move stays within 30 mm of vertical and never dips.
    goal = T.copy()
    goal[:3, 3] = np.r_[p0[:2], z_target]
    q_end, err = kin.ik(np.asarray(q5, float), goal, orientation_weight=0.001, tol_m=1e-4, max_iters=400)
    q_end = np.asarray(q_end, float)
    if err * 1000 > 3.0:
        return None, pr + [f"tilting rise: IK error {err * 1000:.1f} mm"]
    q5 = np.asarray(q5, float)
    for t in np.linspace(0, 1, 15):
        p = kin.fk(q5 + (q_end - q5) * t)[:3, 3]
        if p[2] < p0[2] - 0.003 or np.hypot(*(p[:2] - p0[:2])) > 0.03:
            return None, pr + ["tilting rise leaves the vertical"]
    return [q_end], []


def safe_joint_path(planner, kin, q_from5, q_to5, travel_clear_mm=60.0, obstacles=(), hold_drop_mm=0.0,
                    raise_endpoint=True):
    """Joint waypoints (5 joints, deg) from q_from5 to q_to5 that keep the TCP (and a held object)
    travel_clear_mm above the table and 20 mm above any cup rim between the two poses.
    Endpoints may be lower (a look pose): the path then rises straight up first and/or comes
    straight down last. raise_endpoint=False: q_to5 itself must be reached from above by the
    caller (e.g. a straight descent), only the transfer up to it is planned.
    Returns (waypoints, problems)."""
    tz, clear, drop = planner.table_z, travel_clear_mm / 1000.0, hold_drop_mm / 1000.0
    q_from5, q_to5 = np.asarray(q_from5, float)[:5], np.asarray(q_to5, float)[:5]
    # A pose recorded by hand just above a cup (a verify pose, ~10 mm over the rim at the edge of the
    # reach, where the arm cannot rise higher) is safe at its own height: near THAT cup the path only
    # has to keep that height (at least 8 mm over the rim) instead of 20 mm.
    # Where the arm already IS never blocks leaving it (a sagging arm at full reach can sit lower than
    # the pose it was sent to): near a cup the start is over, the path only must not go lower than now.
    obstacles = list(obstacles)
    for k, o in enumerate(obstacles):
        name, xy, r, top = o[:4]
        clrs = []
        for q, is_start in ((q_from5, True), (q_to5, False)):
            T = kin.fk(q)
            if np.hypot(*(T[:2, 3] - xy)) < r + 0.05:      # at or next to that cup
                c = T[2, 3] - drop - top - 0.003
                clrs.append(min(c, 0.02) if is_start else float(np.clip(c, 0.008, 0.02)))
        if clrs:
            obstacles[k] = (name, xy, r, top, float(min(clrs)))
    if not segment_clear(kin, q_from5, q_to5, tz, clear, obstacles, drop):
        return [q_to5], []

    def over_cup_z(q5):
        """An endpoint over a cup must be above that cup's (relaxed) clearance before moving sideways."""
        p = kin.fk(q5)[:3, 3]
        need = [o[3] + o[4] + drop + 0.001 for o in obstacles if len(o) > 4 and np.hypot(*(p[:2] - o[1])) < o[2] + 0.02]
        return max(need) if need else None

    last = ""
    for h in (travel_clear_mm, travel_clear_mm + 40, travel_clear_mm + 90, travel_clear_mm + 140):
        z = tz + h / 1000.0 + drop
        za, zb = over_cup_z(q_from5), over_cup_z(q_to5)
        up_a, pa_ = _rise_to(planner, kin, q_from5, z if za is None else za)
        up_b, pb_ = _rise_to(planner, kin, q_to5, z if zb is None else zb) if raise_endpoint else ([], [])
        if pa_ or pb_:
            last = "; ".join(pa_ + pb_)
            continue
        a_end = up_a[-1] if up_a else q_from5
        b_top = up_b[-1] if up_b else q_to5
        why = segment_clear(kin, a_end, b_top, tz, clear, obstacles, drop)
        if why:
            last = why
            continue
        return list(up_a) + [b_top] + [np.asarray(q) for q in up_b[-2::-1]] + ([q_to5] if up_b else []), []
    return None, [f"no safe path: {last}"]


# ------------------------------------------------------------------ place into a cup
def plan_place_cup(planner, kin, pa, q_now6, cup, held, g_release, travel_clear_mm=60.0, obstacles=(), seeds=(),
                   prefer_small_turn=False):
    """Release the held object above a cup's opening (PLAN.md §3).

    cup: {"name", "xy" (m), "rim_z" (m, absolute), "inner_r" (m or None), "release_clear" (m)}.
    seeds: extra IK seed poses (5 joints, deg) tried after the current one.
    held: {"half" (m, half width along the jaw axis), "above_bottom" (m, TCP height above the
    object's bottom while gripped), "radius" (m, footprint half-diagonal)}.
    The object centre goes over the cup centre (the gripped object sits against the fixed jaw, so
    the TCP is offset by jaw_h * (half - d_fixed)); its bottom ends release_clear above the rim.
    Steps: transfer (safe joint path, gripper closed) -> straight down -> open -> straight up.
    No sideways back-off: the object is already free above the opening."""
    if cup.get("inner_r") is not None and held["radius"] > cup["inner_r"] - 0.005:
        return [], [f"the object ({2000 * held['radius']:.0f} mm across) does not fit the {cup['name']} opening "
                    f"({2000 * cup['inner_r']:.0f} mm) with a 5 mm margin"], {}
    d_fixed = pa.fixed_jaw_offset_mm / 1000.0
    g_hold = float(q_now6[5])
    q_now = np.asarray(q_now6[:5], float)
    t = np.array([cup["xy"][0], cup["xy"][1], cup["rim_z"] + cup["release_clear"] + held["above_bottom"]])
    # Cups can stand near the edge of the reach, where the arm cannot lift the gripper much higher than
    # ~140 mm while pointing down. So: carry in with the object's bottom 30 mm above the rim (not 60),
    # then a short straight descent to release_clear above the rim.
    above_z = max(t[2] + 0.015, cup["rim_z"] + 0.03 + held["above_bottom"])

    def place_points(R):
        p = t - planner.jaw_h(R) * (held["half"] - d_fixed)
        return [p, np.r_[p[:2], above_z]]

    # Over a cup the object's orientation does not matter (it drops into the opening), so any wrist
    # roll is allowed, and the open-jaw level check (a grasping rule) is off for this segment.
    R_now = kin.fk(q_now)[:3, :3]
    yaw_now = float(np.arctan2(R_now[1, 0], R_now[0, 0]))
    level, max_tilt = planner.args.max_jaw_level_mm, planner.args.max_tilt_deg
    planner.args.max_jaw_level_mm = 1e3
    planner.args.max_tilt_deg = max(max_tilt, PLACE_MAX_TILT_DEG)   # a release tolerates more tilt than a grasp
    try:
        # extra IK seeds: e.g. the cup's verify pose, a configuration known to reach out there
        # prefer_small_turn (behaviour prefer_small_wrist_turn): if the current pose fails as a seed, try
        # every other seed and keep the least tilt, then the least wrist roll change from NOW (the first
        # seed that works may roll the wrist ~150 deg to match a hand-recorded pose).
        best = None
        for i, seed in enumerate([q_now] + [np.asarray(q, float)[:5] for q in seeds]):
            qs, R, pts, tilt, pr = planner.segment(seed, t[:2], place_points,
                                                   [yaw_now + k * np.pi / 6 for k in range(12)])
            if pr:
                continue
            key = (tilt, abs(float(qs[1][4]) - float(q_now[4])))
            if best is None or key < best[0]:
                best = (key, qs, R, pts, tilt)
            if i == 0 or not prefer_small_turn:
                break
        if best is not None:
            _, qs, R, pts, tilt = best
            pr = []
    finally:
        planner.args.max_jaw_level_mm, planner.args.max_tilt_deg = level, max_tilt
    if pr:
        return [], [f"place: {x}" for x in pr], {}
    place, above = pts
    others = [o for o in obstacles if o[0] != cup["name"]]
    transfer, pr = safe_joint_path(planner, kin, q_now, qs[1], travel_clear_mm,
                                   others + [(cup["name"], np.asarray(cup["xy"]), cup.get("outer_r") or 0.04,
                                              cup["rim_z"])],
                                   1000 * (held["above_bottom"] + 0.005), raise_endpoint=False)
    if pr:
        return [], [f"transfer: {x}" for x in pr], {}
    down, pr = planner.line(qs[1], above, place, R, tilt + 5, 3, q_end=qs[0])
    if pr:
        return [], [f"lower into the cup: {x}" for x in pr], {}
    upq = down[-2::-1] + [qs[1]]
    steps = [(f"Carry the object above the {cup['name']} (TCP {np.round(above * 1000)} mm, tilt {tilt} deg)",
              [np.r_[q, g_hold] for q in transfer], "transfer"),
             (f"Lower to {1000 * cup['release_clear']:.0f} mm above the rim (TCP {np.round(place * 1000)} mm)",
              [np.r_[q, g_hold] for q in down], "lower"),
             (f"Open gripper to {g_release:.0f} (release)", [np.r_[down[-1], g_release]], "release"),
             ("Straight up", [np.r_[q, g_release] for q in upq], "retreat")]
    info = {"tilt_deg": tilt, "place_mm": (place * 1000).round(1).tolist(), "above_mm": (above * 1000).round(1).tolist(),
            "object_centre_mm": (t * 1000).round(1).tolist()}
    return steps, [], info


# ------------------------------------------------------------------ execution
def tcp_report(arm, kin, q_cmd6, stop, label):
    """Commanded vs measured TCP (FK of the measured joints) once the arm is still."""
    arm.wait_still(stop, max_s=1.5)
    q = arm.q6()
    pc, pm = kin.fk(np.asarray(q_cmd6[:5]))[:3, 3] * 1000, kin.fk(q[:5])[:3, 3] * 1000
    e = pm - pc
    print(f"   {label}: TCP commanded ({pc[0]:.1f}, {pc[1]:.1f}, {pc[2]:.1f}) mm, measured ({pm[0]:.1f}, {pm[1]:.1f}, "
          f"{pm[2]:.1f}) mm -> error ({e[0]:+.1f}, {e[1]:+.1f}, {e[2]:+.1f}) mm  [servo tracking]; "
          f"gripper tilt {np.degrees(np.arccos(np.clip(-kin.fk(q[:5])[2, 2], -1, 1))):.1f} deg from vertical")
    print(f"      joints cmd {np.round(q_cmd6[:5], 1)} meas {np.round(q[:5], 1)} (diff {np.round(q[:5] - q_cmd6[:5], 1)})")
    return pm, e


def run_steps(arm, stop, steps, speed, pa, row, kin, pause_before_close=False, status=None, on_stop="prompt"):
    """Execute steps. Returns 'lifted' / 'done' / 'stopped' / 'missed' / 'slipped' / 'dropped' /
    'aborted at grasp'.
    on_stop='prompt': a stop asks r = resume / x = exit (tools). 'raise': raises MotionStopped
    (skills: no prompts inside skills). The arm is holding in both cases.
    A dry-run arm (arm.dry) skips the gripper readings (its jaw is virtual)."""
    import pick_place as PP
    status = status or (lambda text: None)
    dry = getattr(arm, "dry", False)
    i, start = 0, 0
    stop.clear()
    while i < len(steps):
        desc, path, kind = steps[i]
        if kind == "close" and pause_before_close and start == 0:
            print(f"   jaw now at {arm.q6()[5]:.1f}. PAUSED before closing: look at where the jaws are relative to "
                  "the cube (fixed jaw ~6 mm outside the near face, moving jaw beyond the far face).")
            c = stop.prompt("Enter = close, u = go back up and hold, q = exit holding here: ", ["", "u", "q", "x"])
            if c == "u":
                desc_down = next(s for s in reversed(steps[:i]) if s[2] == "descend")[1]
                pre = next(s for s in reversed(steps[:i]) if s[2] == "approach")[1][-1]
                try:
                    arm.move(desc_down[-2::-1] + [pre], speed, stop)
                except PP.Stopped as e:
                    print(f"!! STOPPED ({e.reason}). Holding.")
                return "aborted at grasp"
            if c != "":
                return "aborted at grasp"
            stop.clear()
        print(f"[{i + 1}/{len(steps)}] {desc}")
        status(f"[{i + 1}/{len(steps)}] {desc}")
        try:
            arm.move(path[start:], speed, stop)
            start = 0
        except PP.Stopped as e:
            print(f"!! STOPPED ({e.reason}). Holding, torque on.")
            if on_stop == "raise":
                raise MotionStopped(e.reason) from None
            if stop.prompt("   r = resume, x = exit holding: ", ["r", "x"]) == "r":
                start += e.waypoint_idx
                stop.clear()
                continue
            return "stopped"
        if kind in ("descend", "hover") and not dry:
            pm, e = tcp_report(arm, kin, path[-1], stop, "at the grasp pose" if kind == "descend" else "at the hover pose")
            row["tcp_meas_mm"], row["tcp_err_mm"] = pm.round(1).tolist(), e.round(1).tolist()
            if kind == "descend":
                row["target_mm"] = (kin.fk(np.asarray(path[-1][:5]))[:3, 3] * 1000).round(1).tolist()
        if kind == "close" and not dry:
            time.sleep(0.4)
            g = arm.q6()[5]
            row["grip_after_close"] = round(float(g), 1)
            print(f"   jaw after closing: {g:.1f} (commanded {pa.gripper_closed:.0f}; missed if < {pa.miss_below:.1f})")
            if g < pa.miss_below:
                arm.hold()
                print("!! The gripper closed fully: the object was missed. Holding.")
                return "missed"
        if kind == "lift" and i + 1 == len(steps):
            if not dry:
                g = arm.q6()[5]
                row["grip_after_lift"] = round(float(g), 1)
                print(f"   jaw after the lift: {g:.1f}")
                if g < pa.miss_below:
                    arm.hold()
                    print(f"!! The jaw closed to {g:.1f} during the lift: the object slipped. Holding.")
                    return "slipped"
            return "lifted"
        if kind == "transfer" and not dry:
            g = arm.q6()[5]
            row["grip_before_release"] = round(float(g), 1)
            if g < pa.miss_below:
                arm.hold()
                print(f"!! The jaw reads {g:.1f} above the cup: the object was dropped on the way. Holding.")
                return "dropped"
        i += 1
    return "done"
