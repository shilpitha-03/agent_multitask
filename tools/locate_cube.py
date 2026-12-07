#!/usr/bin/env python
"""Check how well Claude vision + the hand-eye geometry locate a cube. NEVER moves the robot.

Live (arm already held still in a look pose, e.g. with tools/pose_arm.py):
    python tools/locate_cube.py --query "red cube"
        1. grabs one wrist frame (raw 640x480, opened like the calibration) and reads the joints
           READ-ONLY from the bus (no torque change)
        2. sends the rotated frame to Claude -> pixel of the top-face centre, box, angle
        3. pixel -> raw frame -> ray (K, D) -> base frame via FK(q) @ T_gripper_camera
           -> intersection with z = table_z + cube height  =>  x, y, z in mm, yaw
        4. you click the true top-face centre in a zoomed view -> pixel error and mm error
           of Claude's answer (on the table plane)
        5. optional --truth X Y: compare with an independently measured position (e.g. the TCP
           touching the cube centre, printed by tools/pose_arm.py)
    Everything is saved in logs/locate/<time>_<query>/ and one row per call in logs/locate/results.csv.

Offline re-runs on a saved capture (no hardware; new Claude call, e.g. another model):
    python tools/locate_cube.py --from logs/locate/<run> --model claude-opus-5-5
    (re-uses your click label from that capture, so models are compared on the same label)

Options: --repeats N (call Claude N times: consistency), --joints q1..q5 (no bus read),
--no-click, --capture-only, --camera, --port, --rotation, --height-mm, --table-z-mm, --effort.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skills.geometry import CameraModel, load_kinematics, rotate_image  # noqa: E402
from skills.perception import Detection, draw_detection, locate, make_detector, pixel_to_base  # noqa: E402
from skills.settings import find_object, load_config  # noqa: E402

CSV_FIELDS = ["time", "run_dir", "capture_dir", "query", "model", "effort", "repeat", "found", "confidence",
              "u_rot", "v_rot", "x_mm", "y_mm", "z_mm", "yaw_deg", "yaw_source", "latency_s",
              "input_tokens", "output_tokens", "click_err_px", "click_err_mm", "truth_err_mm",
              "click_truth_err_mm", "mm_per_px", "camera_height_mm", "view_angle_deg", "error"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--query", default="red cube")
    p.add_argument("--from", dest="from_dir", default=None, help="saved capture dir (offline)")
    p.add_argument("--camera", default=None)
    p.add_argument("--port", default=None)
    p.add_argument("--id", default=None)
    p.add_argument("--joints", type=float, nargs=5, default=None, help="LeRobot deg, skips the bus read")
    p.add_argument("--model", default=None)
    p.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--rotation", type=int, default=None, help="rotation of the image sent to Claude")
    p.add_argument("--height-mm", type=float, default=None, help="top-face height above the table")
    p.add_argument("--table-z-mm", type=float, default=None)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--no-click", action="store_true")
    p.add_argument("--reclick", action="store_true", help="ignore a saved click label")
    p.add_argument("--truth", type=float, nargs="+", default=None, metavar="MM",
                   help="independent ground truth X Y [Z] in base-frame mm")
    p.add_argument("--capture-only", action="store_true", help="save frame + joints, no Claude call")
    return p.parse_args()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:30]


# ------------------------------------------------------------------ capture
def capture_live(cfg, a, out: Path):
    from skills.hardware import Camera, read_joints
    c, r = cfg["camera"], cfg["robot"]
    with Camera(c["device"], c["width"], c["height"], c.get("fourcc"), c.get("flush_frames", 8)) as cam:
        if a.joints is None:
            q0, g0, s0 = read_joints(r["port"], r["id"], r["calibration_dir"])
        frame = cam.grab()
        fourcc = cam.fourcc
    if a.joints is None:
        q1, g1, s1 = read_joints(r["port"], r["id"], r["calibration_dir"])
        moved = float(np.max(np.abs(q1 - q0)))
        if moved > 0.5:
            sys.exit(f"The arm moved {moved:.2f} deg between the joint reads around the frame. "
                     "Hold it still (torque on) and retry.")
        q, grip, src = (q0 + q1) / 2, g1, "bus (read-only)"
    else:
        q, grip, src = np.array(a.joints), None, "--joints"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "raw.png"), frame)
    meta = {"time": datetime.now().isoformat(timespec="seconds"), "q_deg": [float(v) for v in q],
            "gripper": grip, "joints_source": src, "camera": str(c["device"]), "fourcc": fourcc,
            "raw_wh": [frame.shape[1], frame.shape[0]]}
    (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
    return frame, meta


def load_capture(d: Path):
    frame = cv2.imread(str(d / "raw.png"))
    if frame is None:
        sys.exit(f"no raw.png in {d}")
    return frame, json.loads((d / "capture.json").read_text())


# ------------------------------------------------------------------ manual label
def click_label(image_rot, det: Detection | None, title: str):
    """Zoomed view; click the true top-face centre, Enter to accept. Returns (u, v) or None."""
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    H, W = image_rot.shape[:2]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image_rot[..., ::-1], interpolation="nearest")
    if det is not None and det.found and det.bbox_px:
        x0, y0, x1, y1 = det.bbox_px
        pad = max(40, 0.8 * max(x1 - x0, y1 - y0))
        ax.set_xlim(max(-0.5, x0 - pad), min(W - 0.5, x1 + pad))
        ax.set_ylim(min(H - 0.5, y1 + pad), max(-0.5, y0 - pad))
        ax.plot(*det.center_px, "r+", ms=14, mew=1.5, label="Claude")
        ax.legend(loc="upper right")
    ax.set_title(f"{title}\nClick the TRUE centre of the TOP face. Right-click = undo. "
                 "Enter = accept (no click = skip).\nDon't use the toolbar zoom while clicking.", fontsize=9)
    pts = plt.ginput(n=-1, timeout=0, show_clicks=True)
    plt.close(fig)
    return list(pts[-1]) if pts else None


# ------------------------------------------------------------------ main
def main():
    a = parse_args()
    cfg = load_config(a.config)
    if a.camera:
        cfg["camera"]["device"] = a.camera
    if a.port:
        cfg["robot"]["port"] = a.port
    if a.id:
        cfg["robot"]["id"] = a.id
    if a.model:
        cfg["vision"]["model"] = a.model
    if a.effort:
        cfg["vision"]["effort"] = a.effort
    rotation = a.rotation if a.rotation is not None else cfg["camera"]["rotation_for_claude"]
    table_z = (a.table_z_mm if a.table_z_mm is not None else cfg["workspace"]["table_z_mm"]) / 1000.0
    name, spec = find_object(cfg, a.query)
    h_mm = a.height_mm if a.height_mm is not None else spec.get("top_height_mm")
    if h_mm is None:
        sys.exit(f"No top height for {a.query!r} in config.yaml objects: pass --height-mm")
    sym = float(spec.get("symmetry_deg", 180.0))
    desc = spec.get("description", "")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_log = Path(cfg["logging"]["dir"]) / "locate"
    run = base_log / f"{stamp}_{slug(a.query)}"
    if a.from_dir:
        cap_dir = Path(a.from_dir)
        frame, meta = load_capture(cap_dir)
        run.mkdir(parents=True, exist_ok=True)
    else:
        cap_dir = run
        frame, meta = capture_live(cfg, a, run)
    q = np.array(meta["q_deg"])

    kin = load_kinematics(cfg)
    cam = CameraModel.from_config(cfg)
    if tuple(meta["raw_wh"]) != cam.raw_wh:
        sys.exit(f"capture is {meta['raw_wh']}, calibration is {cam.raw_wh}")
    rot = rotate_image(frame, rotation)
    cv2.imwrite(str(run / "sent_to_claude.png"), rot)

    T_bee = kin.fk(q)
    T_bc = cam.T_base_cam(T_bee)
    print(f"\nCapture: {cap_dir}")
    print(f"  joints (LeRobot deg) {np.round(q, 2)}  [{meta.get('joints_source')}], camera fourcc {meta.get('fourcc')}")
    print(f"  TCP at {np.round(T_bee[:3, 3] * 1000, 1)} mm; camera at {np.round(T_bc[:3, 3] * 1000, 1)} mm, "
          f"{(T_bc[2, 3] - table_z) * 1000:.0f} mm above the table, optical axis "
          f"{np.degrees(np.arccos(min(1, -T_bc[2, 2]))):.0f} deg from straight down")
    print(f"  target {a.query!r} -> config object {name!r}, top face at table_z + {h_mm} mm "
          f"= {table_z * 1000 + h_mm:.1f} mm; image sent rotated {rotation} deg ({rot.shape[1]}x{rot.shape[0]})")
    if a.capture_only:
        print("--capture-only: done")
        return

    # --- Claude
    detector = make_detector(cfg["vision"])
    results = []
    for i in range(a.repeats):
        det = detector.detect(rot, a.query, desc)
        loc = locate(det, q, cam, kin, rotation, h_mm / 1000.0, table_z, image_rot=rot, symmetry_deg=sym)
        (run / f"detection_{i}.json").write_text(json.dumps({"detection": det.to_dict(), "locate": loc},
                                                            indent=2, default=float) + "\n")
        cv2.imwrite(str(run / f"annotated_{i}.png"), draw_detection(rot, det, loc))
        results.append((det, loc))
        u = det.usage
        print(f"\n[{i + 1}/{a.repeats}] {det.model}, effort {cfg['vision'].get('effort')}: {det.latency_s:.1f} s, "
              f"{det.attempts} attempt(s), tokens in {u.get('input_tokens')} out {u.get('output_tokens')}")
        if det.error:
            print(f"  ERROR: {det.error}")
        if not det.found:
            print(f"  not found. notes: {det.notes}")
            continue
        print(f"  pixel (rotated image) ({det.center_px[0]:.1f}, {det.center_px[1]:.1f})  box "
              f"{[round(v) for v in det.bbox_px]}  angle {det.angle_deg:.0f} deg  conf {det.confidence:.2f}"
              + (f"  notes: {det.notes}" if det.notes else ""))
        if loc.get("xyz_mm"):
            x, y, z = loc["xyz_mm"]
            print(f"  BASE xyz = ({x:.1f}, {y:.1f}, {z:.1f}) mm   yaw {_f(loc['yaw_deg'])} deg "
                  f"[{loc['yaw_source']}; claude {_f(loc['yaw_claude_deg'])}]   score {loc['score']:.2f}")
            print(f"  1 px here = {loc['mm_per_px'][0]:.2f} x {loc['mm_per_px'][1]:.2f} mm on the plane; "
                  f"camera {loc['camera_height_mm']:.0f} mm above it, ray {loc['view_angle_deg']:.0f} deg from vertical")
            rf = loc.get("refine") or {}
            if rf.get("ok"):
                cx, cy = rf["centroid_mm"]
                print(f"  colour-mask check: yaw {rf['yaw_deg']:.0f} deg, size {rf['size_mm'][0]:.0f} x "
                      f"{rf['size_mm'][1]:.0f} mm, centroid ({cx:.1f}, {cy:.1f}) mm = "
                      f"{np.hypot(cx - x, cy - y):.1f} mm from Claude's point (mask includes side faces)")
            elif rf:
                print(f"  colour-mask check skipped: {rf.get('why')}")
        else:
            print(f"  could not locate: {loc.get('why')}")

    found = [(d, l) for d, l in results if l.get("xyz_mm")]
    if len(found) > 1:
        P = np.array([l["xyz_mm"] for _, l in found])
        med = np.median(P, axis=0)
        print(f"\nRepeatability over {len(found)} calls: median ({med[0]:.1f}, {med[1]:.1f}) mm, "
              f"max deviation {np.max(np.linalg.norm(P[:, :2] - med[:2], axis=1)):.1f} mm, "
              f"pixel spread {np.ptp([d.center_px for d, _ in found], axis=0).round(1)} px")

    # --- manual label
    click, click_xyz = None, None
    lab_file = cap_dir / f"click_{slug(a.query)}.json"
    if lab_file.is_file() and not a.reclick:
        click = json.loads(lab_file.read_text())["uv_rot"]
        if json.loads(lab_file.read_text()).get("rotation", rotation) != rotation:
            print("saved click was made with another rotation; ignoring it (use --reclick)")
            click = None
        else:
            print(f"\nUsing saved click label {lab_file}")
    if click is None and not a.no_click:
        click = click_label(rot, found[0][0] if found else (results[0][0] if results else None),
                            f"{a.query}  ({cap_dir.name})")
        if click is not None:
            lab_file.write_text(json.dumps({"uv_rot": click, "rotation": rotation, "query": a.query}) + "\n")
    if click is not None:
        click_xyz = pixel_to_base(click, q, cam, kin, rotation, table_z + h_mm / 1000.0) * 1000
        print(f"\nYour click ({click[0]:.1f}, {click[1]:.1f}) px -> base ({click_xyz[0]:.1f}, {click_xyz[1]:.1f}, "
              f"{click_xyz[2]:.1f}) mm")

    truth = None
    if a.truth:
        truth = np.array(a.truth + [None] * (3 - len(a.truth)), dtype=object)[:3]

    # --- per-call errors + CSV
    rows = []
    for i, (det, loc) in enumerate(results):
        row = {"time": stamp, "run_dir": str(run), "capture_dir": str(cap_dir), "query": a.query,
               "model": det.model, "effort": cfg["vision"].get("effort"), "repeat": i, "found": det.found,
               "confidence": det.confidence, "latency_s": round(det.latency_s, 2),
               "input_tokens": det.usage.get("input_tokens"), "output_tokens": det.usage.get("output_tokens"),
               "error": det.error or ""}
        if det.found:
            row.update(u_rot=round(det.center_px[0], 1), v_rot=round(det.center_px[1], 1))
        if loc.get("xyz_mm"):
            x, y, z = loc["xyz_mm"]
            row.update(x_mm=x, y_mm=y, z_mm=z, yaw_deg=_r(loc["yaw_deg"]), yaw_source=loc["yaw_source"],
                       mm_per_px=round(float(np.mean(loc["mm_per_px"])), 3),
                       camera_height_mm=round(loc["camera_height_mm"], 1), view_angle_deg=round(loc["view_angle_deg"], 1))
            if click_xyz is not None:
                row["click_err_px"] = round(float(np.hypot(det.center_px[0] - click[0], det.center_px[1] - click[1])), 1)
                row["click_err_mm"] = round(float(np.hypot(x - click_xyz[0], y - click_xyz[1])), 1)
            if truth is not None:
                row["truth_err_mm"] = round(float(np.hypot(x - truth[0], y - truth[1])), 1)
        if truth is not None and click_xyz is not None:
            row["click_truth_err_mm"] = round(float(np.hypot(click_xyz[0] - truth[0], click_xyz[1] - truth[1])), 1)
        rows.append(row)
        if click is not None or truth is not None:
            cv2.imwrite(str(run / f"annotated_{i}.png"), draw_detection(rot, det, loc, click=click))

    print("\n================ RESULT ================")
    for row in rows:
        if row.get("x_mm") is None:
            print(f" call {row['repeat']}: no position ({row['error'] or 'not found'})")
            continue
        s = f" call {row['repeat']}: ({row['x_mm']:.1f}, {row['y_mm']:.1f}) mm"
        if "click_err_px" in row:
            s += f" | vs your click: {row['click_err_px']} px = {row['click_err_mm']} mm"
        if "truth_err_mm" in row:
            s += f" | vs --truth: {row['truth_err_mm']} mm"
        print(s)
    if truth is not None and click_xyz is not None:
        print(f" your click vs --truth: {rows[0].get('click_truth_err_mm')} mm  "
              f"(= calibration/geometry error alone, without Claude)")
    print(f"Saved: {run}")

    csv_path = base_log / "results.csv"
    new = not csv_path.is_file()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    (run / "result.json").write_text(json.dumps({"args": vars(a), "rotation": rotation, "table_z_mm": table_z * 1000,
                                                 "top_height_mm": h_mm, "click_uv_rot": click,
                                                 "click_xyz_mm": None if click_xyz is None else click_xyz.tolist(),
                                                 "truth_mm": a.truth, "rows": rows}, indent=2, default=str) + "\n")


def _f(v):
    return "-" if v is None else f"{v:.0f}"


def _r(v):
    return None if v is None else round(float(v), 1)


if __name__ == "__main__":
    main()
