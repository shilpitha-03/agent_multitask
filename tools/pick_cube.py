#!/usr/bin/env python
"""Find a cube with Claude from the current (look) pose and PICK IT UP, or HOVER over it.
THIS SCRIPT MOVES THE ARM: you run it, at the robot.

  1. Attach to the follower (holding its look pose from tools/pose_arm.py: no sag on connect).
  2. Capture a frame + joints, ask Claude where the cube is, locate it in the base frame
     (same code as tools/locate_cube.py). A colour-mask estimate is a cross-check: if it
     disagrees with Claude by more than --max-disagree-mm, the pick is refused (--force overrides).
     Both use the same camera ray and table plane, so their agreement does NOT rule out a
     shared geometry error (table_z, hand-eye, FK): that is what --hover-only is for.
  3. Plan with the classical planner (pick_place.Planner: asymmetric-jaw offset, least tilt,
     straight vertical descent/lift, IK + reach + table-clearance checks):
        rise straight up from the look pose -> above the cube (gripper open) -> straight down
        -> close (checks the jaw stopped on the cube) -> straight lift.
  4. Print the plan and wait for 'go'. Then automatic, at --speed deg/s. After the descent the
     commanded and the measured TCP (FK of the measured joints) are printed: servo sag shows here.
  5. With the cube lifted: p = put it back where it was and return to the look pose,
     k = keep holding and exit.

Diagnostics (Milestone 0)
  --hover-only            no grasp: gripper CLOSED (the closed jaw tips mark the TCP x/y), TCP
                          lowered to --hover-mm above the located top-face centre, then holds so you
                          can see the x/y and height error. Enter = back to the look pose.
  --table-z-mm 0 -3.4 -7  with --hover-only: ONE capture and ONE Claude call, then one hover per
                          table height (the located x/y changes with it). Without --hover-only
                          only one value is allowed.
  --pause-before-close    pick: hold at the grasp pose (jaws open beside the cube) before closing.
                          Enter = close, u = go back up and hold, q = exit holding here.
  Jaw readings are printed after closing and after the lift.

STOP at any time: Enter in this terminal or Ctrl+C. The arm HOLDS where it is (torque on,
the cube stays gripped); then r = resume, x = exit holding. Torque is never switched off here.

  python tools/pick_cube.py --query "yellow cube" --hover-only --table-z-mm 0 -3.4 -7
  python tools/pick_cube.py --query "yellow cube" --pause-before-close
  python tools/pick_cube.py --query "yellow cube" --dry-run     # everything except motion
  python tools/pick_cube.py --from logs/locate/<run> [--hover-only ...]   # offline: no arm, no API

Live wrist camera: a window "SO-101 wrist camera" opens while it runs (--no-stream to turn off).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skills.geometry import CameraModel, load_kinematics, rotate_image  # noqa: E402
from skills.perception import Detection, draw_detection, locate, make_detector  # noqa: E402
from skills.settings import find_object, load_config  # noqa: E402
from skills.console import Console as Stop  # noqa: E402,F401  (one stdin reader)
from skills import motion as _motion  # noqa: E402
from skills.motion import (UP, back_to_look, plan_hover, plan_pick, plan_rise, planner_args,  # noqa: E402,F401
                           put_back_steps, tcp_report)

_STREAM = None                                   # live camera page (skills.stream.CameraStream) when running


def status(text):
    """Show the current step in the live camera window (no-op without one)."""
    if _STREAM is not None:
        _STREAM.set_status(text)
CSV_FIELDS = ["time", "run_dir", "mode", "query", "model", "table_z_mm", "found", "confidence", "x_mm", "y_mm",
              "yaw_deg", "mask_dx_mm", "mask_dy_mm", "plan_ok", "plan_problem", "tilt_deg", "target_mm",
              "tcp_meas_mm", "tcp_err_mm", "closeup_x_mm", "closeup_y_mm", "correction_mm", "executed",
              "grip_after_close", "grip_after_lift", "outcome"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--query", default="yellow cube")
    p.add_argument("--from", dest="from_dir", default=None,
                   help="offline: plan from a saved locate/pick run (no arm, no API, no motion)")
    p.add_argument("--camera", default=None)
    p.add_argument("--port", default=None)
    p.add_argument("--id", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--table-z-mm", type=float, nargs="+", default=None,
                   help="table height(s) in the base frame; several only with --hover-only")
    p.add_argument("--dry-run", action="store_true", help="attach, capture, detect, plan; no motion")
    p.add_argument("--hover-only", action="store_true", help="hover the closed jaws over the cube, no grasp")
    p.add_argument("--hover-mm", type=float, default=10.0, help="TCP height above the located top face")
    p.add_argument("--pause-before-close", action="store_true", help="hold at the grasp pose until you press Enter")
    p.add_argument("--use-mask", action="store_true", help="target the colour-mask centroid, not Claude's point")
    p.add_argument("--max-disagree-mm", type=float, default=10.0,
                   help="refuse if Claude and the colour mask disagree by more than this")
    p.add_argument("--force", action="store_true", help="pick even if the cross-check disagrees")
    p.add_argument("--no-closeup", action="store_true",
                   help="skip the second look from directly above the cube (on by default)")
    p.add_argument("--no-stream", action="store_true", help="don't open the live wrist-camera window")
    p.add_argument("--max-correction-mm", type=float, default=40.0,
                   help="abort if the close-up moves the cube by more than this")
    # motion (defaults = the classical pipeline's, except a higher approach and slower speed)
    p.add_argument("--speed", type=float, default=20.0, help="deg/s")
    p.add_argument("--rise-mm", type=float, default=40.0, help="first move: straight up from the look pose")
    p.add_argument("--approach-mm", type=float, default=60.0, help="straight descent length above the target")
    p.add_argument("--lift-mm", type=float, default=60.0)
    p.add_argument("--gripper-open", type=float, default=None, help="default: config gripper.open")
    p.add_argument("--gripper-closed", type=float, default=None, help="default: config gripper.closed")
    p.add_argument("--grasp-z-offset-mm", type=float, default=0.0, help="+ raises the grasp point")
    p.add_argument("--miss-below", type=float, default=None,
                   help="jaw reading below this after closing = missed (default: the object's miss_below in "
                        "config, else gripper closed + 3)")
    p.add_argument("--max-tilt-deg", type=float, default=None, help="default: pick_place's (35)")
    a = p.parse_args()
    if a.table_z_mm and len(a.table_z_mm) > 1 and not a.hover_only:
        p.error("several --table-z-mm values only with --hover-only")
    if a.hover_only and a.pause_before_close:
        p.error("--pause-before-close is for a pick, not --hover-only")
    return a


# ------------------------------------------------------------------ close-up look
def look_closeup(arm, stop, grab, cfg, cam, kin, detector, rotation, query, desc, h_mm, tz, sym, run, max_disagree_mm):
    """Second look from the current (above-the-cube) pose: camera ~17 cm up, looking almost straight
    down, cube near the image centre. Camera and jaws are measured in the SAME pose here, so errors
    between the look pose and the grasp pose drop out. Returns (loc, message); loc None = unusable."""
    arm.wait_still(stop, max_s=1.5)
    qa = arm.q6()
    frame = grab()
    q = arm.q6()
    if np.max(np.abs(q[:5] - qa[:5])) > 0.5:
        return None, "the arm moved during the close-up capture"
    rot = rotate_image(frame, rotation)
    print(f"   close-up: asking {cfg['vision']['model']} again from above ...")
    status("close-up: asking Claude where the cube is ...")
    det = detector.detect(rot, query, desc)
    loc = locate(det, q[:5], cam, kin, rotation, h_mm / 1000.0, tz / 1000.0, image_rot=rot, symmetry_deg=sym)
    cv2.imwrite(str(run / "raw_closeup.png"), frame)
    annotated = draw_detection(rot, det, loc, title="close-up from above")
    cv2.imwrite(str(run / "annotated_closeup.png"), annotated)
    if _STREAM is not None:
        _STREAM.show(annotated)
    (run / "detection_closeup.json").write_text(json.dumps({"q6": q.tolist(), "detection": det.to_dict(), "locate": loc},
                                                           indent=2, default=float) + "\n")
    if not loc.get("found"):
        return None, f"cube not found in the close-up ({det.error or det.notes})"
    rf = loc.get("refine") or {}
    if rf.get("ok"):
        d = np.hypot(*(np.array(rf["centroid_mm"]) - np.array(loc["xyz"][:2]) * 1000))
        if d > max_disagree_mm:
            return None, f"close-up: Claude and the colour mask disagree by {d:.1f} mm"
    return loc, "ok"


# ------------------------------------------------------------------ main
def main():
    global _STREAM
    _STREAM = None
    a = parse_args()
    cfg = load_config(a.config)
    for k, sec, key in (("camera", "camera", "device"), ("port", "robot", "port"), ("id", "robot", "id"),
                        ("model", "vision", "model"), ("effort", "vision", "effort")):
        if getattr(a, k):
            cfg[sec][key] = getattr(a, k)
    rotation = cfg["camera"]["rotation_for_claude"]
    tzs = a.table_z_mm or [cfg["workspace"]["table_z_mm"]]
    name, spec = find_object(cfg, a.query)
    if name is None or "cube" not in name:
        sys.exit(f"{a.query!r}: this tool picks the cubes in config.yaml (red cube, yellow cube) only")
    h_mm = float(spec["top_height_mm"])
    g = cfg.get("gripper") or {}
    if a.gripper_open is None and g.get("open") is not None:
        a.gripper_open = float(g["open"])
    if a.gripper_closed is None and g.get("closed") is not None:
        a.gripper_closed = float(g["closed"])
    if a.miss_below is None and spec.get("miss_below") is not None:
        a.miss_below = float(spec["miss_below"])
    sym, desc = float(spec.get("symmetry_deg", 90)), spec.get("description", "")

    kin = load_kinematics(cfg)
    cam = CameraModel.from_config(cfg)
    sys.path.insert(0, str(cfg["calibration"]["classical_dir"]))
    import pick_place as PP  # noqa: E402  (after load_kinematics: same so101_kinematics module)

    def make_planner(tz):
        pa = planner_args(PP, h_mm, tz, a)
        return PP.Planner(kin, pa), pa

    mode = "hover" if a.hover_only else "pick"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = Path(cfg["logging"]["dir"]) / "pick" / f"{stamp}_{name.replace(' ', '_')}{'_hover' if a.hover_only else ''}"
    run.mkdir(parents=True, exist_ok=True)
    base_row = {"time": datetime.now().isoformat(timespec="seconds"), "run_dir": str(run), "mode": mode,
                "query": a.query, "model": cfg["vision"]["model"], "executed": False}
    rows = []
    offline = a.from_dir is not None
    no_motion = offline or a.dry_run
    arm = stop = None
    try:
        # ---------------- observe (one capture, one Claude call)
        if offline:
            src = Path(a.from_dir)
            frame = cv2.imread(str(src / "raw.png"))
            meta = json.loads((src / "capture.json").read_text())
            q6 = np.r_[meta["q_deg"], meta.get("gripper") or 50.0]
            saved = sorted(src.glob("detection*.json"))
            print(f"OFFLINE from {src}: no arm, no motion" + (", reusing the saved Claude answer" if saved else ""))
        else:
            from skills.arm import attach_follower
            from skills.hardware import Camera
            stop = Stop()
            detector = make_detector(cfg["vision"])
            r, c = cfg["robot"], cfg["camera"]
            if not a.no_stream:
                from skills.stream import open_stream
                _STREAM = open_stream(c, rotation)

            def grab():
                if _STREAM is not None:
                    return _STREAM.grab()
                with Camera(c["device"], c["width"], c["height"], c.get("fourcc"), c.get("flush_frames", 8)) as camr:
                    return camr.grab()
            arm, how = attach_follower(PP, r["port"], r["id"])
            print(how)
            q6a = arm.q6()
            arm.hold()
            status(f"look pose: asking Claude where the {name} is ...")
            frame = grab()
            q6 = arm.q6()
            if np.max(np.abs(q6[:5] - q6a[:5])) > 0.5:
                sys.exit("The arm moved during the capture. Aborting (arm holding).")
            meta = {"q_deg": q6[:5].tolist(), "gripper": float(q6[5]), "camera": str(c["device"]), "raw_wh": [640, 480]}
            saved = []
        cv2.imwrite(str(run / "raw.png"), frame)
        (run / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
        rot = rotate_image(frame, rotation)
        q5 = q6[:5]
        if saved:
            det = Detection.from_dict(json.loads(saved[-1].read_text())["detection"])
        else:
            print(f"Asking {cfg['vision']['model']} where the {name} is ...")
            det = detector.detect(rot, a.query, desc)

        # ---------------- per table height: locate, cross-check, plan, (execute)
        for n_tz, tz in enumerate(tzs):
            row = dict(base_row, table_z_mm=tz, confidence=det.confidence)
            rows.append(row)
            if len(tzs) > 1:
                print(f"\n========== table_z = {tz} mm ({n_tz + 1}/{len(tzs)}) ==========")
            planner, pa = make_planner(tz)
            loc = locate(det, q5, cam, kin, rotation, h_mm / 1000.0, tz / 1000.0, image_rot=rot, symmetry_deg=sym)
            sfx = f"_z{tz:+g}" if len(tzs) > 1 else ""
            annotated = draw_detection(rot, det, loc, title=f"{mode}: {name}, table_z {tz} mm")
            cv2.imwrite(str(run / f"annotated{sfx}.png"), annotated)
            if _STREAM is not None:
                _STREAM.show(annotated)
                status(f"found the {name} at ({loc['xyz_mm'][0]:.0f}, {loc['xyz_mm'][1]:.0f}) mm" if loc.get("found")
                       else f"{name} not found")
            (run / f"detection{sfx}.json").write_text(json.dumps({"detection": det.to_dict(), "locate": loc}, indent=2,
                                                                 default=float) + "\n")
            row["found"] = bool(loc.get("found"))
            if not loc.get("found"):
                print(f"NOT FOUND: {det.error or det.notes}")
                row["outcome"] = "not found"
                return
            xy = np.array(loc["xyz"][:2])
            rf = loc.get("refine") or {}
            print(f"\n{name}: Claude -> base ({xy[0]*1000:.1f}, {xy[1]*1000:.1f}) mm, top face at z {tz + h_mm:.1f} mm, "
                  f"yaw {loc['yaw_deg']:.1f} deg [{loc['yaw_source']}], confidence {det.confidence}")
            if rf.get("ok"):
                dxy = np.array(rf["centroid_mm"]) - xy * 1000
                print(f"   colour mask centroid ({rf['centroid_mm'][0]:.1f}, {rf['centroid_mm'][1]:.1f}) mm: "
                      f"differs by ({dxy[0]:+.1f}, {dxy[1]:+.1f}) mm; mask size {np.round(rf['size_mm'], 1)} mm")
                row.update(mask_dx_mm=round(dxy[0], 1), mask_dy_mm=round(dxy[1], 1))
                if np.hypot(*dxy) > a.max_disagree_mm and not a.force:
                    print(f"REFUSED: Claude and the colour mask disagree by {np.hypot(*dxy):.1f} mm "
                          f"(> --max-disagree-mm {a.max_disagree_mm}). Check {run / 'annotated.png'}; --force to go anyway.")
                    row["outcome"] = "refused: cross-check"
                    return
                if a.use_mask:
                    xy = np.array(rf["centroid_mm"]) / 1000.0
                    print("   --use-mask: targeting the mask centroid")
            else:
                print(f"   colour-mask cross-check unavailable ({rf.get('why', 'n/a')})"
                      + ("" if a.force else ": refusing without --force"))
                if not a.force:
                    row["outcome"] = "refused: no cross-check"
                    return
            row.update(x_mm=round(xy[0] * 1000, 1), y_mm=round(xy[1] * 1000, 1), yaw_deg=round(loc["yaw_deg"], 1))

            if a.hover_only:
                target = np.array([xy[0], xy[1], (tz + h_mm + a.hover_mm) / 1000.0])
                steps, problems, info = plan_hover(planner, kin, pa, q6, target, loc["yaw"], a.rise_mm)
                row["target_mm"] = (target * 1000).round(1).tolist()
                print(f"   HOVER TARGET (TCP = between the closed jaw tips): ({target[0]*1000:.1f}, {target[1]*1000:.1f}, "
                      f"{target[2]*1000:.1f}) mm = {a.hover_mm:.0f} mm above the located top face.")
                print(f"   The jaw tips reach ~6 mm below the TCP (URDF): they should end ~{a.hover_mm - 6.3:.0f} mm above "
                      "the cube top if the geometry is right.")
            else:
                steps, problems, info = plan_pick(PP, planner, kin, pa, q6, xy, loc["yaw"], a.rise_mm)
            print("\nPLAN")
            for i, (desc_, path, _) in enumerate(steps, 1):
                print(f" {i}. {desc_}   [{len(path)} waypoint(s), final joints {np.round(path[-1][:5], 1)}, grip {path[-1][5]:.0f}]")
            (run / f"plan{sfx}.json").write_text(json.dumps(
                {"problems": problems, "info": {k: v for k, v in info.items() if k != "back"},
                 "steps": [(d, [list(map(float, q)) for q in p], k) for d, p, k in steps],
                 "planner_args": vars(pa)}, indent=2, default=str) + "\n")
            row.update(plan_ok=not problems, plan_problem="; ".join(problems), tilt_deg=info.get("tilt_deg"))
            if problems:
                print("PLAN FAILED: " + "; ".join(problems))
                row["outcome"] = "plan failed"
                continue
            if not a.hover_only:
                print(f"   grasp TCP {info['grasp_mm']} mm (offset {info['tcp_offset_mm']} mm toward the fixed jaw), "
                      f"jaw tips level within {info['jaw_level_mm']} mm")
            if no_motion:
                print("\n" + ("OFFLINE" if offline else "--dry-run") + ": no motion." +
                      ("" if offline else " Arm still holding its look pose."))
                row["outcome"] = "dry run"
                continue

            # ---------------- execute
            print(f"\nEXECUTE at {a.speed:.0f} deg/s. STOP: Enter or Ctrl+C (the arm holds, torque on).")
            word = "hover" if a.hover_only else "pick"
            ans = stop.prompt(f"Type 'go' to {word}" + (", s = skip this table_z" if len(tzs) > 1 else "") + ", q = quit: ",
                              ["go", "q", "x"] + (["s"] if len(tzs) > 1 else []))
            if ans == "s":
                row["outcome"] = "skipped"
                continue
            if ans != "go":
                row["outcome"] = "cancelled"
                return
            row["executed"] = True
            if not a.no_closeup:
                k = next(i for i, s_ in enumerate(steps) if s_[2] == "approach")
                res = run_steps(arm, stop, steps[:k + 1], a.speed, pa, row, kin)
                if res != "done":
                    row["outcome"] = res
                    return
                loc2, msg = look_closeup(arm, stop, grab, cfg, cam, kin, detector, rotation, a.query, desc, h_mm, tz,
                                         sym, run, a.max_disagree_mm)
                q_now = arm.q6()
                back_now = [("Back to the look pose", back_to_look([np.asarray(q) for q in info["rise"]], q6,
                                                                   q_now[5]), "back")]
                if loc2 is None:
                    print(f"!! {msg}. Going back to the look pose.")
                    run_steps(arm, stop, back_now, a.speed, pa, {}, kin)
                    row["outcome"] = f"close-up failed: {msg}"
                    return
                xy2 = np.array(loc2["xyz"][:2])
                corr = (xy2 - xy) * 1000
                print(f"   close-up: cube at ({xy2[0]*1000:.1f}, {xy2[1]*1000:.1f}) mm, yaw {loc2['yaw_deg']:.1f} deg -> "
                      f"correction ({corr[0]:+.1f}, {corr[1]:+.1f}) mm = {np.hypot(*corr):.1f} mm")
                row.update(closeup_x_mm=round(xy2[0] * 1000, 1), closeup_y_mm=round(xy2[1] * 1000, 1),
                           correction_mm=round(float(np.hypot(*corr)), 1))
                if np.hypot(*corr) > a.max_correction_mm:
                    print(f"!! correction larger than --max-correction-mm {a.max_correction_mm}. Going back to the look pose.")
                    run_steps(arm, stop, back_now, a.speed, pa, {}, kin)
                    row["outcome"] = "close-up: correction too large"
                    return
                xy = xy2
                if a.hover_only:
                    target = np.array([xy[0], xy[1], target[2]])
                    steps, problems, info = plan_hover(planner, kin, pa, q_now, target, loc2["yaw"], a.rise_mm,
                                                       rise=info["rise"], q_look6=q6)
                    row["target_mm"] = (target * 1000).round(1).tolist()
                else:
                    steps, problems, info = plan_pick(PP, planner, kin, pa, q_now, xy, loc2["yaw"], a.rise_mm,
                                                      rise=info["rise"])
                if problems:
                    print("RE-PLAN FAILED: " + "; ".join(problems) + ". Going back to the look pose.")
                    run_steps(arm, stop, back_now, a.speed, pa, {}, kin)
                    row["outcome"] = "plan failed after close-up"
                    return
                print("   re-planned from the close-up:")
                for i, (desc_, path, _) in enumerate(steps, 1):
                    print(f"    {i}. {desc_}")
            if a.hover_only:
                res = run_steps(arm, stop, steps, a.speed, pa, row, kin)
                if res != "done":
                    row["outcome"] = res
                    return
                print("\nHOVERING. Look from the side and from above: are the closed jaw tips over the centre of the "
                      "cube's top face, and how high above it?")
                c = stop.prompt("Enter = back to the look pose" + (" (next table_z)" if n_tz + 1 < len(tzs) else "")
                                + ", q = exit holding here: ", ["", "q", "x"])
                row["outcome"] = "hovered"
                if c != "":
                    return
                if run_steps(arm, stop, info["back"], a.speed, pa, {}, kin) != "done":
                    return
                continue
            outcome = run_steps(arm, stop, steps, a.speed, pa, row, kin, pause_before_close=a.pause_before_close)
            if outcome != "lifted":
                row["outcome"] = outcome
                return
            print(f"\nCUBE PICKED (jaw at {row['grip_after_lift']:.1f}). Arm holding it.")
            c = stop.prompt("p = put it back where it was and return to the look pose, k = keep holding and exit: ",
                            ["p", "k", "x"])
            row["outcome"] = "picked"
            if c == "p":
                res = run_steps(arm, stop, put_back_steps(info, q6), a.speed, pa, {}, kin)
                row["outcome"] = "picked, put back" if res == "done" else f"picked, put back {res}"
    finally:
        if _STREAM is not None:
            _STREAM.close()
        if arm is not None:
            arm.disconnect()                       # torque unchanged: the arm keeps holding
            print("Disconnected; the arm is holding (torque on). Release later: python tools/pose_arm.py --release")
        (run / "result.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")
        csv_path = run.parent / "results.csv"
        if csv_path.is_file() and csv_path.read_text().splitlines()[:1] != [",".join(CSV_FIELDS)]:
            csv_path.rename(csv_path.with_name(f"results_old_{stamp}.csv"))     # columns changed: start a new file
        new = not csv_path.is_file()
        with csv_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            for row in rows:
                w.writerow(row)
        print(f"Log: {run}")


def run_steps(arm, stop, steps, speed, pa, row, kin, pause_before_close=False):
    """skills.motion.run_steps with the live-window status line; prompts r/x on a stop."""
    return _motion.run_steps(arm, stop, steps, speed, pa, row, kin, pause_before_close, status=status)


if __name__ == "__main__":
    main()
