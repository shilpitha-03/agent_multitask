"""Robot skills for the SO-101 arm: the functions the code-writing agent calls.

Conventions (every skill):
- Frame: robot BASE frame, x forward (away from the robot), y to the robot's left, z up.
  Units: millimetres and degrees.
- Each skill prints one line "[skill] ..." and returns plain data (str / bool / dict).
- Skills never ask questions. Enter or Ctrl+C during a motion makes the arm hold where it is
  and raises SkillStopped. A fault raises SkillError; the arm keeps holding.
- Names are matched loosely: "the yellow cube", "sharpener", "cardboard holder" all work.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from skills import motion
from skills.geometry import rotate_image
from skills.perception import (SCENE_SYSTEM, VERIFY_SCHEMA, VERIFY_SYSTEM, build_scene_prompt,
                               build_verify_prompt, draw_detection, locate as _locate_px, pixel_to_base, scene_schema,
                               wrap_angle)
from skills.session import SkillError, SkillStopped
from skills.settings import find_object

_S = None                                    # the bound Session
JAW_TIP_MM = 6.3                             # URDF: closed jaw tips reach this far below gripper_frame_link

__all__ = ["look", "locate", "search", "pick", "place_in", "is_holding", "verify_in", "scene_report", "go_rest",
           "destination_for", "SkillError", "SkillStopped"]


def bind(session):
    """Use this Session (arm, camera, detector, logs) for every skill."""
    global _S
    _S = session
    return session


def _s():
    if _S is None:
        raise SkillError("no robot session: call skills.api.bind(Session.open(cfg)) first")
    return _S


def _say(skill, text):
    s = _S
    line = f"[{skill}]{' [DRY-RUN]' if s is not None and s.dry_run else ''} {text}"
    print(line)
    if s is not None:
        s.status(line)
    return line


# ------------------------------------------------------------------ names
def _find_container(cfg_containers, query):
    q = query.lower().strip()
    best = (None, {}, 0)
    for name, spec in cfg_containers.items():
        for cand in [name] + list(spec.get("aliases") or []):
            c = cand.lower()
            if c == q:
                return name, spec
            if c in q and len(c) > best[2]:
                best = (name, spec, len(c))
    return best[0], best[1]


def _object(query):
    name, spec = find_object(_s().cfg, query)
    if name is None:
        raise SkillError(f"unknown object {query!r}; known: {', '.join(_s().cfg.get('objects') or {})}")
    return name, spec


def _container(query):
    name, spec = _find_container(_s().containers(), query)
    if name is None:
        raise SkillError(f"unknown container {query!r}; known: {', '.join(_s().containers())}")
    return name, spec


def _geometry(name, spec):
    """Grasp geometry of an object (mm): width along the jaws, grasp height, yaw rule."""
    if spec.get("size_mm"):
        L, W, H = (float(v) for v in spec["size_mm"])
        # the jaw tips reach JAW_TIP_MM below the TCP: keep them 2.5 mm above the table on flat objects
        return {"width": W, "height": H, "grasp_z": max(H * float(spec.get("grasp_height_frac", 0.5)), JAW_TIP_MM + 2.5),
                "radius": math.hypot(L, W) / 2, "yaw_offset": 90.0, "period": float(spec.get("symmetry_deg", 180)),
                "top": H}
    h = spec.get("top_height_mm")
    if h is None:
        raise SkillError(f"the {name}'s size is not in config.yaml yet (objects.{name}.size_mm / top_height_mm)")
    h = float(h)                                     # a cube: width = height
    return {"width": h, "height": h, "grasp_z": h / 2, "radius": h / math.sqrt(2), "yaw_offset": 0.0,
            "period": float(spec.get("symmetry_deg", 90)), "top": h}


# ------------------------------------------------------------------ motion helpers
def _execute(steps, pa, row=None):
    s = _s()
    try:
        return motion.run_steps(s.arm, s.console, steps, s.motion.speed, pa, {} if row is None else row, s.kin,
                                status=s.status, on_stop="raise")
    except motion.MotionStopped as e:
        s.locate_cache = None
        raise SkillStopped(f"stopped ({e.reason}); the arm is holding where it is") from None


def _move_joints(q_to5, grip, label):
    """Safe joint transfer from the current pose to q_to5 (rise first / come down last if low)."""
    s = _s()
    planner, pa = s.planner(25.0)
    q_now = s.q6()
    drop = s.held["grasp_z"] + 5 if s.held else 10.0
    path, pr = motion.safe_joint_path(planner, s.kin, q_now[:5], q_to5, s.motion.travel_clear_mm, s.obstacles(), drop)
    if pr:                                            # e.g. the folded rest pose is out of IK reach: direct move
        path = [np.asarray(q_to5, float)]
        why = motion.segment_clear(s.kin, q_now[:5], q_to5, planner.table_z, 0.0, s.obstacles(), drop / 1000.0)
        if why:
            raise SkillError(f"no safe path to {label}: {pr[0]}; direct move {why}")
    _execute([(f"Move to {label}", [np.r_[q, grip] for q in path], "move")], pa)


# ------------------------------------------------------------------ cups (they can stand anywhere)
COMFORT_REACH_MM = 280.0      # Dec 7 audit: picks and places plan everywhere within this reach of the pan axis
CLOSEUP_CUP_HINT = (" Seen from just above it: the robot's gripper and the object it holds may hide part of the "
                    "opening; give the centre of the whole round opening, estimated from the visible rim.")


def _held_geom(width_mm, grasp_z_mm, radius_mm):
    """What motion.plan_place_cup needs to know about a gripped object (m)."""
    return {"half": width_mm / 2000.0, "above_bottom": grasp_z_mm / 1000.0, "radius": radius_mm / 1000.0}


def _cup_target(name, spec, xy_mm, release_clear_mm=None, dz_mm=0.0):
    """motion.plan_place_cup's cup dict for a cup whose opening centre is at xy_mm."""
    s = _s()
    clear = spec.get("release_clear_mm", 20) if release_clear_mm is None else release_clear_mm
    return {"name": name, "xy": np.asarray(xy_mm, float)[:2] / 1000.0,
            "rim_z": (s.table_z_mm + float(spec["rim_height_mm"]) + dz_mm) / 1000.0,
            "inner_r": None if spec.get("inner_diameter_mm") is None else float(spec["inner_diameter_mm"]) / 2000.0,
            "outer_r": None if spec.get("outer_diameter_mm") is None else float(spec["outer_diameter_mm"]) / 2000.0,
            "release_clear": float(clear) / 1000.0}


def _plan_place(planner, pa, cup, q_from6, held, g_release):
    """Plan only (nothing moves): motion.plan_place_cup with the cups as obstacles at their best-known
    positions and extra IK seeds (the cup's verify pose, home_look)."""
    s = _s()
    poses = s.poses()
    spec = s.containers().get(cup["name"]) or {}
    seeds = [poses[p]["joints_deg"] for p in (spec.get("verify_pose"), "home_look") if p and p in poses]
    return motion.plan_place_cup(planner, s.kin, pa, q_from6, cup, held, g_release, s.motion.travel_clear_mm,
                                 s.obstacles(), seeds)


def _reach_mm(planner, xy_mm):
    """Horizontal distance from the shoulder pan axis (the planner's reach limit is 60-345 mm)."""
    return float(np.hypot(xy_mm[0] - planner.pan_xy[0] * 1000.0, xy_mm[1] - planner.pan_xy[1] * 1000.0))


def _cannot_reach(planner, name, xy_mm, problems):
    """'cannot reach the <cup> ...': where it is, the planner's reason, and what the operator can do."""
    r = _reach_mm(planner, xy_mm)
    if r > COMFORT_REACH_MM:
        hint = (f"Ask the operator to move it about {r - COMFORT_REACH_MM + 10:.0f} mm closer to the robot (within "
                f"about {COMFORT_REACH_MM:.0f} mm of the robot's base axis is comfortable).")
    elif r < 120:
        hint = "It is too close to the robot's base: ask the operator to move it further out."
    else:
        hint = "Ask the operator to move it to a clearer spot (e.g. further from the other cup)."
    return (f"cannot reach the {name} at ({xy_mm[0]:.0f}, {xy_mm[1]:.0f}) mm, {r:.0f} mm from the robot's base "
            f"axis ({problems[0]}). {hint}")


def _near_cup(xy_mm, radius_mm):
    """'' unless an object at xy_mm (footprint radius) is inside or against a cup the camera has seen."""
    s = _s()
    for name, spec in s.containers().items():
        c, how, _ = s.cup_position(name)
        if c is None or how == "recorded":           # a recorded position may be stale: only sightings count
            continue
        r_cup = float(spec.get("outer_diameter_mm") or 80.0) / 2.0
        d = math.hypot(xy_mm[0] - c[0], xy_mm[1] - c[1])
        if d < r_cup + radius_mm + 10.0:
            return (f"is {d:.0f} mm from the {name}'s centre: inside or against the cup (the gripper would hit "
                    "the cup)")
    return ""


def _check_destination(name, into, planner, pa, info, g):
    """Before a pick moves anything: can the object's cup be reached from the lift pose? '' = yes or
    cannot tell (the cup was not seen yet), else why not."""
    s = _s()
    dest = into or (s.cfg.get("routing") or {}).get(name)
    if not dest:
        return ""
    cname, cspec = _container(dest)
    xy, how, _ = s.cup_position(cname)
    if xy is None or how == "recorded" or cspec.get("rim_height_mm") is None:
        print(f"   (not checked before picking whether the {cname} can be reached: the camera has not seen it yet; "
              "scene_report(move=True) finds the cups)")
        return ""
    q_lift6 = np.r_[np.asarray(info["up"][-1], float)[:5], pa.gripper_closed]
    g_rel = float((s.cfg.get("gripper") or {}).get("open_over_cup", 40.0))
    _, pr, _ = _plan_place(planner, pa, _cup_target(cname, cspec, xy), q_lift6,
                           _held_geom(g["width"], g["grasp_z"], g["radius"]), g_rel)
    if pr:
        return _cannot_reach(planner, cname, xy, pr) + f" Checked before picking: the {name} was not picked up."
    return ""


def _find_cup(name):
    """(xy_mm, how) of a cup for placing: its latest sighting if younger than cups.max_sighting_age_s, else
    search() for it (the arm keeps any held object). (None, why) if not found."""
    s = _s()
    xy, how, age = s.cup_position(name)
    if xy is not None and how != "recorded" and age <= s.cups_cfg.max_age_s:
        return xy, f"seen by {how} {age:.0f} s ago"
    if s.dry_run and xy is not None:                 # the camera cannot follow the virtual arm
        return xy, f"{how} position (dry run)"
    res = search(name)
    if res["found"] and res["check"]["ok"]:
        return res["xyz_mm"][:2], "found by search" + (f" from {res['pose']}" if res.get("pose") else "")
    return None, f"the {name} was not found (looked from the current view and {res.get('poses_tried') or []})"


def _cup_closeup(name, spec):
    """Locate a cup again from where the arm is now (just above it). Records the sighting. Returns the
    locate result (mm)."""
    s = _s()
    sp = dict(spec, description=spec.get("description", "") + CLOSEUP_CUP_HINT)
    res, _ = _locate_once(name, name, sp, s.table_z_mm + float(spec["rim_height_mm"]), 360.0, "none", "closeup")
    if res["found"]:
        s.cups_seen[name] = (res["xyz_mm"][:2], time.time(), "closeup")
    return res


def _view_cup_from_above(name, spec, above_rim_mm=40.0):
    """Move the gripper to just above a cup (jaw tips, or a held object's bottom, above_rim_mm over the
    rim), where the wrist camera sees the whole opening. '' when there, else why not (nothing moved)."""
    s = _s()
    xy = s.cup_position(name)[0]
    if xy is None or spec.get("rim_height_mm") is None:
        return f"the {name}'s position is unknown"
    h = s.held
    planner, pa = s.planner(h["width"] if h else 25.0, h["miss_below"] if h else None)
    geom = (_held_geom(h["width"], h["grasp_z"], h["radius"]) if h
            else {"half": 0.0, "above_bottom": JAW_TIP_MM / 1000.0, "radius": 0.005})
    q6 = s.q6()
    steps, pr, _ = _plan_place(planner, pa, _cup_target(name, spec, xy, release_clear_mm=above_rim_mm), q6, geom,
                               float(q6[5]))
    if pr:
        return pr[0]
    _execute([(f"Move above the {name} to look into it", steps[0][1], "move"),
              ("Lower to the viewing height", steps[1][1], "move")], pa)
    return ""


# ------------------------------------------------------------------ skills
def look(pose_name: str = "home_look") -> dict:
    """Move the arm to a saved camera pose (from poses.yaml, recorded with tools/pose_arm.py --save NAME).

    The path keeps the gripper (and anything it holds) at least 60 mm above the table and 20 mm above
    the cups between poses; it rises straight up first / comes straight down last when a pose is low.
    A held object stays gripped.
    Returns {"pose": name, "joints_deg": [5 joint angles, deg], "tcp_mm": [x, y, z] gripper point in mm}.
    Poses usually available: "home_look", "scene", "search_left", "search_right", "rest" (the list in
    "Saved camera poses" above is the one that counts)."""
    s = _s()
    poses = s.poses()
    if pose_name not in poses or pose_name == "cups":
        raise SkillError(f"no pose {pose_name!r} in poses.yaml (have: {', '.join(k for k in poses if k != 'cups')}); "
                         f"record it with: python tools/pose_arm.py --save {pose_name}")
    p = poses[pose_name]
    q5 = np.asarray(p["joints_deg"], float)
    grip = float(s.q6()[5]) if s.held else float(p.get("gripper", s.q6()[5]))
    if np.max(np.abs(s.q6()[:5] - q5)) > 1.0:
        _move_joints(q5, grip, f"the {pose_name} pose")
    s.locate_cache = None
    tcp = (s.kin.fk(s.q6()[:5])[:3, 3] * 1000).round(1).tolist()
    _say("look", f"at {pose_name}, gripper point {tcp} mm")
    s.log({"skill": "look", "pose": pose_name, "tcp_mm": tcp})
    return {"pose": pose_name, "joints_deg": s.q6()[:5].round(2).tolist(), "tcp_mm": tcp}


def _detect(rot, query, desc, fmt=None, name=None):
    s = _s()
    s.use_vision()
    others = "; ".join(f"{n} ({sp.get('description', '')})" for n, sp in (s.cfg.get("objects") or {}).items()
                       if n != name)
    det = s.detector
    from skills.perception import ClaudeDetector
    if fmt and isinstance(det, ClaudeDetector) and det.cfg.get("image_format") != fmt:
        det = ClaudeDetector(dict(det.cfg, image_format=fmt), client=det.client())   # same client, other encoding
    det_ = det.detect(rot, query, desc, others=others) if isinstance(det, ClaudeDetector) else det.detect(rot, query,
                                                                                                         desc)
    spec = (s.cfg.get("objects") or {}).get(name) or {}
    min_conf = float(spec.get("min_confidence", s.cfg["vision"].get("min_confidence", 0.5)))
    if det_.found and det_.confidence < min_conf:       # unsure = not found here: search() looks elsewhere
        det_.found = False
        det_.notes = f"confidence {det_.confidence:.2f} < {min_conf} (unsure it is the {query}): {det_.notes}"
    return det_


def _locate_once(query, name, spec, plane_mm, sym, check, tag):
    """One capture + detection(s) from the current pose. Returns the result dict (mm / deg)."""
    s = _s()
    frame, q6 = s.capture()
    rot = rotate_image(frame, s.rotation)
    desc = spec.get("description", "")
    det = _detect(rot, query, desc, name=name)
    loc = _locate_px(det, q6[:5], s.cam, s.kin, s.rotation, plane_mm / 1000.0, 0.0, image_rot=rot, symmetry_deg=sym)
    ann = draw_detection(rot, det, loc, title=f"{tag}: {name}")
    s.save_image(f"{tag}_{name}_raw", frame)
    img = s.save_image(f"{tag}_{name}", ann)
    s.show(ann)
    out = {"found": bool(loc.get("found") and loc.get("xyz") is not None), "name": name, "xyz_mm": None,
           "yaw_deg": None, "confidence": round(float(det.confidence), 2),
           "check": {"method": check, "ok": False, "diff_mm": None}, "image": img,
           "reason": det.error or det.notes or loc.get("why", "")}
    s.log({"skill": "detect", "name": name, "tag": tag, "q6": q6.tolist(), "detection": det.to_dict(),
           "xyz_mm": loc.get("xyz_mm")})
    if not out["found"]:
        return out, q6
    xy = np.asarray(loc["xyz"][:2]) * 1000
    out["xyz_mm"] = [round(float(xy[0]), 1), round(float(xy[1]), 1), round(plane_mm, 1)]
    out["yaw_deg"] = None if loc.get("yaw_deg") is None else round(float(loc["yaw_deg"]), 1)
    if check in ("mask", "mask_if_available"):
        rf = loc.get("refine") or {}
        if not rf.get("ok") and check == "mask_if_available":
            out["check"]["ok"] = True                    # like pick_cube's close-up: only a disagreement refuses
        elif rf.get("ok"):
            d = float(np.hypot(*(np.asarray(rf["centroid_mm"]) - xy)))
            out["check"].update(ok=d <= s.motion.max_disagree_mm if spec.get("max_disagree_mm") is None
                                else d <= float(spec["max_disagree_mm"]), diff_mm=round(d, 1))
            if not out["check"]["ok"]:
                out["reason"] = f"Claude and the colour mask disagree by {d:.0f} mm (partly hidden or at the image edge?)"
        else:
            out["reason"] = f"colour-mask check unavailable ({rf.get('why', 'n/a')})"
    elif check == "double_call":
        det2 = _detect(rot, query, desc + " Look again carefully.", fmt="jpg", name=name)
        loc2 = _locate_px(det2, q6[:5], s.cam, s.kin, s.rotation, plane_mm / 1000.0, 0.0, symmetry_deg=sym)
        if loc2.get("found") and loc2.get("xyz") is not None:
            xy2 = np.asarray(loc2["xyz"][:2]) * 1000
            d = float(np.hypot(*(xy2 - xy)))
            lim = float(spec.get("max_disagree_mm", 8))
            yd = (abs(wrap_angle(loc2["yaw_deg"] - loc["yaw_deg"], sym))
                  if loc.get("yaw_deg") is not None and loc2.get("yaw_deg") is not None else 0.0)
            ok = d <= lim and yd <= 20
            out["check"].update(ok=ok, diff_mm=round(d, 1))
            if ok:
                m = (xy + xy2) / 2
                out["xyz_mm"][:2] = [round(float(m[0]), 1), round(float(m[1]), 1)]
            else:
                out["reason"] = f"two looks disagree by {d:.0f} mm / {yd:.0f} deg"
        else:
            out["reason"] = "second look did not find it"
    else:
        out["check"]["ok"] = True
    return out, q6


def locate(query: str) -> dict:
    """Find one object or cup in the camera's CURRENT view (no motion; one or two Claude image calls).

    Returns {"found": bool, "name": canonical name, "xyz_mm": [x, y, z] of the TOP-face centre in mm
    (for a cup: the centre of its opening at rim height), "yaw_deg": angle of an edge (cubes, modulo 90)
    or of the long axis (sharpener, modulo 180), "confidence": 0..1,
    "check": {"method": "mask" | "double_call" | "none", "ok": bool, "diff_mm": float},
    "image": annotated image file, "reason": why not found / why the check failed}.
    Only use xyz_mm for a pick if found and check.ok are both True. A pick() right after a locate()
    of the same object reuses it (no new Claude call) if the arm has not moved."""
    s = _s()
    if find_object(s.cfg, query)[0] is not None:
        name, spec = _object(query)
        g = _geometry(name, spec)
        res, q6 = _locate_once(query, name, spec, s.table_z_mm + g["top"], g["period"], spec.get("check", "mask"),
                               "locate")
        s.locate_cache = {"name": name, "q6": q6, "t": time.time(), "result": res}
    else:
        name, spec = _container(query)
        if spec.get("rim_height_mm") is None:
            raise SkillError(f"the {name}'s rim height is unknown: record it with tools/pose_arm.py 'cup {name}'")
        res, _ = _locate_once(query, name, spec, s.table_z_mm + float(spec["rim_height_mm"]), 360.0, "none", "locate")
        res["yaw_deg"] = None
        if res["found"]:
            s.cups_seen[name] = (res["xyz_mm"][:2], time.time(), "locate")
    if res["found"]:
        _say("locate", f"{name} at ({res['xyz_mm'][0]:.0f}, {res['xyz_mm'][1]:.0f}) mm, yaw {res['yaw_deg']}, "
                       f"check {res['check']['method']} {'ok' if res['check']['ok'] else 'FAILED'}"
                       + ("" if res["check"]["ok"] else f": {res['reason']}"))
    else:
        _say("locate", f"{name} not found ({res['reason']})")
    return res


def search(query: str, poses: list | None = None) -> dict:
    """Look for an object: the current view first, then each search pose in turn (default
    config search.poses: scene (the centre view), search_left, search_right). Stops at the first view where it
    is found with check.ok. Returns the locate() dict plus "pose" (where it was found, None = current
    view or not found) and "poses_tried". The arm stays at the pose where it was found."""
    s = _s()
    poses = list(poses if poses is not None else (s.cfg.get("search") or {}).get("poses") or [])
    tried, res = [], locate(query)
    if res["found"] and res["check"]["ok"]:
        res.update(pose=None, poses_tried=tried)
        return res
    for p in poses:
        if p not in s.poses():
            continue
        look(p)
        tried.append(p)
        res = locate(query)
        if res["found"] and res["check"]["ok"]:
            res.update(pose=p, poses_tried=tried)
            _say("search", f"found the {res['name']} from {p}")
            return res
    res.update(pose=None, poses_tried=tried)
    _say("search", f"{res['name']} not found (tried current view + {tried})")
    return res


def pick(query: str, into: str | None = None) -> str:
    """Pick up an object (a cube or the sharpener), and lift it.

    Looks from the current camera pose first; if the object is not seen there it tries the search
    poses (scene, search_left, search_right) like search(), and picks from where it was found.
    Uses a fresh look (or the last locate(), if the arm has not moved since), refuses if the
    cross-check failed, plans with the classical planner (least tilt, straight vertical descent and
    lift), takes a second close-up look from above the object to correct its position, then grips.
    Before anything moves it also checks:
    - that the object is not inside or against a cup the camera has seen ("refused: ... inside or
      against the cup ...");
    - that the cup it goes to (`into`, default destination_for(object)) can be reached from the lift
      pose, if the camera has seen that cup ("refused: cannot reach the <cup> ..."; the object is not
      picked up, so the arm never holds something it cannot put away).
    Returns "picked" (object lifted, now holding it), "missed" (jaws closed on nothing; arm back up),
    "slipped", "not found", "refused: <why>", "plan failed: <why>", or "already holding <name>".
    After "picked" the arm holds the object lifted 60 mm above where it was."""
    s = _s()
    if s.held:
        _say("pick", f"already holding the {s.held['name']}")
        return f"already holding {s.held['name']}"
    name, spec = _object(query)
    g = _geometry(name, spec)
    c = s.locate_cache
    q_now = s.q6()
    if (c and c["name"] == name and time.time() - c["t"] < 60
            and np.max(np.abs(c["q6"][:5] - getattr(s.arm, "measured_q6", s.arm.q6)()[:5])) < 0.5):
        res = c["result"]
    else:
        res = search(query)                  # current view first, then the search poses
        q_now = s.q6()
    s.locate_cache = None
    if not res["found"]:
        _say("pick", f"{name}: not found from the current view or the search poses")
        return "not found"
    if not res["check"]["ok"]:
        _say("pick", f"refused: {res['reason']}")
        return f"refused: {res['reason']}"
    near = _near_cup(res["xyz_mm"][:2], g["radius"])
    if near:
        _say("pick", f"refused: the {name} {near}")
        return f"refused: the {name} {near}"
    planner, pa = s.planner(g["width"], spec.get("miss_below"))
    xy = np.asarray(res["xyz_mm"][:2]) / 1000.0
    yaw = math.radians((res["yaw_deg"] or 0.0) + g["yaw_offset"])
    kw = dict(half_mm=g["width"] / 2, grasp_z_mm=g["grasp_z"], yaw_period=math.radians(g["period"]))
    steps, pr, info = motion.plan_pick(s.PP, planner, s.kin, pa, q_now, xy, yaw, s.motion.rise_mm, **kw)
    if pr:
        r = _reach_mm(planner, res["xyz_mm"])
        far = (f" (the {name} is {r:.0f} mm from the robot's base axis: out of reach beyond about 345 mm)"
               if r > 330 else "")
        _say("pick", f"plan failed: {'; '.join(pr)}{far}")
        return f"plan failed: {'; '.join(pr)}{far}"
    why = _check_destination(name, into, planner, pa, info, g)
    if why:
        _say("pick", f"refused: {why}")
        return f"refused: {why}"
    row = {"object": name, "xyz_mm": res["xyz_mm"]}
    if s.motion.closeup and not s.dry_run:
        k = next(i for i, st in enumerate(steps) if st[2] == "approach")
        _execute(steps[:k + 1], pa, row)
        res2, _ = _locate_once(query, name, spec, s.table_z_mm + g["top"], g["period"],
                               "mask_if_available" if spec.get("check", "mask") == "mask" else "none", "closeup")
        if not res2["found"] or not res2["check"]["ok"]:
            why = res2["reason"] or "not found"
            _say("pick", f"refused: close-up look failed ({why}); holding above the object")
            return f"refused: close-up look failed ({why})"
        xy2 = np.asarray(res2["xyz_mm"][:2]) / 1000.0
        corr = float(np.hypot(*(xy2 - xy)) * 1000)
        row["correction_mm"] = round(corr, 1)
        if corr > s.motion.max_correction_mm:
            _say("pick", f"refused: the close-up moved the target by {corr:.0f} mm; holding above the object")
            return f"refused: close-up correction {corr:.0f} mm too large"
        yaw2 = math.radians((res2["yaw_deg"] if res2["yaw_deg"] is not None else res["yaw_deg"] or 0.0) + g["yaw_offset"])
        steps, pr, info = motion.plan_pick(s.PP, planner, s.kin, pa, s.q6(), xy2, yaw2, s.motion.rise_mm,
                                           rise=info["rise"], **kw)
        if pr:
            _say("pick", f"plan failed after the close-up: {'; '.join(pr)}")
            return f"plan failed: {'; '.join(pr)}"
        xy = xy2
    s.gripper_cmd = "open"
    out = _execute(steps, pa, row)
    s.gripper_cmd = "close"
    s.log({"skill": "pick", "object": name, "outcome": out, "row": row})
    if out == "missed":
        lift = next(st for st in steps if st[2] == "lift")
        _execute([("Back up (empty)", lift[1], "move")], pa)
        _say("pick", f"missed the {name} (jaw {row.get('grip_after_close')}); arm back up")
        return "missed"
    if out == "slipped":
        _say("pick", f"the {name} slipped out during the lift")
        return "slipped"
    s.held = {"name": name, "spec": spec, "grasp_z": g["grasp_z"], "width": g["width"], "radius": g["radius"],
              "period": g["period"], "miss_below": pa.miss_below}
    _say("pick", f"picked the {name} at ({xy[0]*1000:.0f}, {xy[1]*1000:.0f}) mm"
                 + (f", jaw {row['grip_after_lift']}" if "grip_after_lift" in row else "")
                 + (f", close-up correction {row['correction_mm']} mm" if "correction_mm" in row else ""))
    return "picked"


def place_in(container: str) -> str:
    """Put the held object into a cup ("brown cup" = the cardboard holder, or "red cup").

    The cups can stand anywhere on the table. Where the cup is: its latest camera sighting
    (scene_report, locate, or an earlier close-up), or, if it was not seen in the last few minutes, a
    search() for it (the arm keeps holding the object while it looks).
    The whole place is planned first. If the arm cannot reach the cup it returns
    "refused: cannot reach the <cup> ..." (nothing moved, still holding; the message says where the
    cup should be). Otherwise it carries the object above the cup (at least 60 mm over the table /
    20 mm over the other cup), takes a close-up look at the cup from there and re-aims at what it sees
    (and for the arm's sag), lowers until the object's bottom is 20 mm above the rim, releases with the
    gripper opened wider, and goes straight back up.
    Returns "placed", "not holding", "dropped" (fell out on the way), "refused: <why>" (cup not found,
    cannot reach it, or the close-up saw it far from the earlier sighting: then it holds above the cup
    and calling place_in() again aims at the close-up sighting), or "plan failed: <why>".
    The arm ends above the cup with the gripper open. Check the result with verify_in()."""
    s = _s()
    if not s.held:
        _say("place_in", "not holding anything")
        return "not holding"
    name, spec = _container(container)
    if spec.get("rim_height_mm") is None:
        why = f"the {name}'s rim height is unknown (config.yaml containers.{name}.rim_height_mm)"
        _say("place_in", f"refused: {why}")
        return f"refused: {why}"
    xy, how = _find_cup(name)
    if xy is None:
        _say("place_in", f"refused: {how}")
        return f"refused: {how}"
    h = s.held
    planner, pa = s.planner(h["width"], h["miss_below"])
    g_rel = float((s.cfg.get("gripper") or {}).get("open_over_cup", 40.0))
    held = _held_geom(h["width"], h["grasp_z"], h["radius"])
    steps, pr, info = _plan_place(planner, pa, _cup_target(name, spec, xy), s.q6(), held, g_rel)
    if pr:
        why = _cannot_reach(planner, name, xy, pr)
        _say("place_in", f"refused: {why}")
        return f"refused: {why}"
    print(f"   the {name}: ({xy[0]:.0f}, {xy[1]:.0f}) mm, {how}")
    row = {"cup_xy_mm": [round(float(v), 1) for v in xy], "cup_from": how}
    out = _execute(steps[:1], pa, row)                    # carry above the cup
    rest = steps[1:]
    if out == "done" and not s.dry_run:
        # Sag: stretched out, the arm hangs lower / shorter than commanded (12 mm measured at the verify
        # pose). Measure it above the cup, so the REAL release lands on target.
        pm, e = motion.tcp_report(s.arm, s.kin, steps[0][1][-1], s.console, "above the cup")
        row["sag_mm"] = e.round(1).tolist()
        aim = np.asarray(xy, float)
        if s.cups_cfg.closeup:                            # the camera sees the whole opening from here
            res2 = _cup_closeup(name, spec)
            if res2["found"]:
                xy2 = np.asarray(res2["xyz_mm"][:2], float)
                corr = float(np.hypot(*(xy2 - aim)))
                row["cup_correction_mm"] = round(corr, 1)
                if corr > s.cups_cfg.max_correction_mm:
                    why = (f"the close-up look puts the {name} {corr:.0f} mm from the earlier sighting (> "
                           f"{s.cups_cfg.max_correction_mm:.0f}); holding above it. place_in() again aims at the "
                           "close-up sighting")
                    s.log({"skill": "place_in", "container": name, "object": h["name"], "outcome": "refused",
                           "row": row})
                    _say("place_in", f"refused: {why}")
                    return f"refused: {why}"
                print(f"   close-up look: the {name} is at ({xy2[0]:.0f}, {xy2[1]:.0f}) mm, {corr:.0f} mm from the "
                      "earlier estimate")
                aim = xy2
            else:
                print(f"   (close-up look did not find the {name}: {res2['reason']}; aiming at the earlier estimate)")
        shift = float(np.hypot(*(aim - np.asarray(xy, float))))
        if np.linalg.norm(e) > 3.0 or shift > 3.0:
            cup2 = _cup_target(name, spec, aim - e[:2], dz_mm=-e[2])
            q_from = s.arm.last_cmd if s.arm.last_cmd is not None else s.q6()
            steps2, pr2, info2 = _plan_place(planner, pa, cup2, q_from, held, g_rel)
            if not pr2:
                rest, info = [(f"Re-aim: {shift:.0f} mm (close-up), {np.linalg.norm(e):.0f} mm of sag",
                               *steps2[0][1:])] + steps2[1:], info2
                info["sag_corrected_mm"] = row["sag_mm"]
                print(f"   correcting the aim for the sag ({e[0]:+.0f}, {e[1]:+.0f}, {e[2]:+.0f}) mm"
                      + (f" and the close-up ({shift:.0f} mm)" if shift > 3.0 else ""))
            elif shift > 10.0:                            # releasing as planned would miss the cup
                why = (f"the close-up puts the {name} at ({aim[0]:.0f}, {aim[1]:.0f}) mm, which cannot be reached from "
                       f"here ({pr2[0]}); holding above it")
                _say("place_in", f"refused: {why}")
                return f"refused: {why}"
            else:
                print(f"   (correction not reachable: {pr2[0]}; releasing as planned)")
    if out == "done":
        out = _execute(rest, pa, row)
    s.log({"skill": "place_in", "container": name, "object": h["name"], "outcome": out, "row": row, "info": info})
    if out == "dropped":
        s.held, s.gripper_cmd = None, "close"
        _say("place_in", f"the {h['name']} dropped on the way (jaw {row.get('grip_before_release')})")
        return "dropped"
    s.held, s.gripper_cmd = None, "open"
    _say("place_in", f"released the {h['name']} over the {name}")
    return "placed"


def is_holding() -> bool:
    """True if the gripper is closed on an object right now (jaw reading above the 'empty' value).
    No motion, no Claude call."""
    s = _s()
    if s.dry_run:
        r = s.held is not None
        _say("is_holding", f"{r} (from the skills' bookkeeping)")
        return r
    jaw = float(s.arm.q6()[5])
    thr = s.held["miss_below"] if s.held else float((s.cfg.get("gripper") or {}).get("closed", 2.0)) + 1.0
    r = s.gripper_cmd == "close" and jaw >= thr
    if s.held and not r:
        s.held = None
    _say("is_holding", f"{r} (jaw {jaw:.1f}, last gripper command {s.gripper_cmd})")
    return r


def verify_in(container: str, obj: str) -> dict:
    """Check with the camera whether an object is inside a cup.

    Moves the gripper to just above the cup (where the camera last saw it), where the wrist camera
    looks into it; if that cannot be planned, it uses the cup's recorded verify pose, else the current
    view. Then asks Claude one yes/no question about one fresh image (one Claude image call).
    Returns {"inside": True / False / None (cannot see), "confidence": 0..1, "notes": str, "image": file}."""
    s = _s()
    cname, cspec = _container(container)
    oname, ospec = _object(obj)
    why = _view_cup_from_above(cname, cspec)
    if why:
        pose = cspec.get("verify_pose")
        if pose and pose in s.poses():
            print(f"   (no view from above the {cname}: {why}; using the {pose} pose)")
            look(pose)
        else:
            print(f"   (no view from above the {cname}: {why}; checking from the current view)")
    frame, _ = s.capture()
    rot = rotate_image(frame, s.rotation)
    s.use_vision()
    prompt = build_verify_prompt(oname, ospec.get("description", ""), cname, cspec.get("description", ""))

    def valid(d):
        return None if d.get("answer") in ("yes", "no", "cannot_see") else "answer must be yes, no or cannot_see"
    d, meta = s.detector.ask(rot, VERIFY_SYSTEM, prompt, VERIFY_SCHEMA, valid)
    inside = None if d is None else {"yes": True, "no": False}.get(d["answer"])
    ann = rot.copy()
    txt = f"{oname} in {cname}? {('ERROR ' + str(meta['error'])) if d is None else d['answer']}"
    cv2.putText(ann, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(ann, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    s.save_image(f"verify_{oname}_raw", frame)
    img = s.save_image(f"verify_{oname}_in_{cname}", ann)
    s.show(ann)
    out = {"inside": inside, "confidence": 0.0 if d is None else round(float(d.get("confidence", 0)), 2),
           "notes": (meta["error"] or "") if d is None else d.get("notes", ""), "image": img}
    s.log({"skill": "verify_in", "container": cname, "object": oname, "result": out, "meta": meta})
    _say("verify_in", f"{oname} in {cname}: {inside} ({out['notes']})")
    return out


def scene_report(move: bool = False) -> dict:
    """Describe the whole scene with one Claude image call: where every known object is.

    From the current camera pose; move=True first moves to the wide "scene" pose (do that at the start
    of a task and for the final check before you finish).
    Returns {"objects": {name: {"visible": bool, "where": "table" / "<cup name>" / "gripper" / "unknown",
    "xyz_mm": [x, y, z] top-face centre if on the table, else None}},
    "cups": {name: {"visible": bool, "xyz_mm": ...}}, "holding": bool (from the jaw reading),
    "notes": str, "image": file}."""
    s = _s()
    if move:
        look("scene")
    frame, q6 = s.capture()
    rot = rotate_image(frame, s.rotation)
    objs = {n: sp.get("description", n) for n, sp in (s.cfg.get("objects") or {}).items()}
    conts = {n: sp.get("description", n) for n, sp in s.containers().items()}
    names = list(objs) + list(conts)
    schema = scene_schema(names, ["table", "gripper", "unknown"] + list(conts))
    s.use_vision()
    h, w = rot.shape[:2]

    def valid(d):
        got = {it.get("name") for it in d.get("items", [])}
        miss = [n for n in names if n not in got]
        return f"missing items for {miss}" if miss else None
    d, meta = s.detector.ask(rot, SCENE_SYSTEM, build_scene_prompt(w, h, objs, conts), schema, valid)
    if d is None:
        raise SkillError(f"scene_report: no answer from Claude ({meta['error']})")
    ann = rot.copy()
    report = {"objects": {}, "cups": {}, "holding": False, "notes": d.get("notes", ""), "image": None}
    for it in d["items"]:
        n = it["name"]
        xyz = None
        c = it.get("center_px") or [0, 0]
        if it["visible"] and len(c) == 2 and 0 < c[0] < w and 0 < c[1] < h:
            if n in objs and it["where"] == "table":
                try:
                    top = _geometry(n, s.cfg["objects"][n])["top"]
                    P = pixel_to_base(c, q6[:5], s.cam, s.kin, s.rotation, (s.table_z_mm + top) / 1000.0)
                except SkillError:                       # size not in config yet: no position
                    P = None
            elif n in conts and s.containers()[n].get("rim_height_mm") is not None:
                P = pixel_to_base(c, q6[:5], s.cam, s.kin, s.rotation,
                                  (s.table_z_mm + float(s.containers()[n]["rim_height_mm"])) / 1000.0)
            else:
                P = None
            if P is not None and not np.isnan(P).any():
                xyz = (P * 1000).round(1).tolist()
            cv2.drawMarker(ann, (int(c[0]), int(c[1])), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(ann, n, (int(c[0]) + 6, int(c[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
        if n in objs:
            report["objects"][n] = {"visible": bool(it["visible"]), "where": it["where"] if it["visible"] else "unknown",
                                    "xyz_mm": xyz}
        else:
            report["cups"][n] = {"visible": bool(it["visible"]), "xyz_mm": xyz}
            if xyz is not None:
                s.cups_seen[n] = (xyz[:2], time.time(), "scene")
    s.save_image("scene_raw", frame)
    report["image"] = s.save_image("scene", ann)
    s.show(ann)
    jaw = float(s.arm.q6()[5])
    report["holding"] = bool(s.held) if s.dry_run else (s.gripper_cmd == "close" and s.held is not None
                                                        and jaw >= s.held["miss_below"])
    claude_held = [n for n, o in report["objects"].items() if o["where"] == "gripper"]
    s.log({"skill": "scene_report", "report": report, "meta": meta})
    _say("scene_report", "; ".join(f"{n}: {o['where']}" for n, o in report["objects"].items())
         + f" | holding (jaw): {report['holding']}, Claude sees in gripper: {claude_held or 'nothing'}")
    return report


def go_rest() -> dict:
    """Move to the "rest" pose (arm folded). Torque stays on: the arm keeps holding there."""
    return look("rest")


def destination_for(obj: str) -> str:
    """The cup an object belongs in: cubes -> "brown cup", the pencil sharpener -> "red cup"."""
    s = _s()
    name, _ = _object(obj)
    dest = (s.cfg.get("routing") or {}).get(name)
    if dest is None:
        raise SkillError(f"no destination for the {name} in config routing")
    _say("destination_for", f"{name} -> {dest}")
    return dest


FUNCTIONS = [look, locate, search, pick, place_in, is_holding, verify_in, scene_report, go_rest, destination_for]
MOTION_SKILLS = {"look", "search", "pick", "place_in", "verify_in", "go_rest", "scene_report"}
