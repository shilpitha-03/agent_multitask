#!/usr/bin/env python
"""Put the follower in a pose and leave it HOLDING there (torque on), so read-only tools such as
tools/locate_cube.py can capture from it. THIS SCRIPT MOVES THE ARM: you run it, at the robot.

Reuses pick_place.Arm from the classical pipeline (SO101Follower, calibrate=False,
disable_torque_on_disconnect=False): on exit the servos keep their last goal, the arm does not drop.

Modes
  python tools/pose_arm.py                 (default) torque OFF, you guide the follower by hand
                                           (hold it!), Enter -> torque back on, holding where it is.
                                           Only the follower is used.
  python tools/pose_arm.py --leader        optional: teleop the follower with the leader arm
  python tools/pose_arm.py --release       SUPPORT THE ARM: switches torque off and exits

  python tools/pose_arm.py --save home_look
                                           pose by hand, Enter -> holds there and saves the pose as
                                           'home_look' in poses.yaml (overwrites a pose of that name)

Two phases (by hand): 1) torque OFF, you move the arm; Enter -> torque on, holding.
2) HOLDING: commands until you press Enter on an empty line (the arm keeps holding after exit).
Commands (type, then Enter):
  t              print joints, jaw value and the TCP position (FK of the measured joints;
                 gripper_frame_link = the fixed jaw's inner face, at the closed jaw tips' x/y,
                 tips reach ~6 mm beyond it) -> ground truth: close the gripper, touch the cube's
                 top-face centre with the jaw tips, type t, pass X Y to locate_cube.py --truth
  g              print the jaw (gripper) reading only. Use it to measure: put the cube (or the
                 sharpener) between the open jaws, type c, then g = the 'holding' reading
  o [N]          (holding phase) open the gripper to N (default 40), slowly
  c [N]          (holding phase) close the gripper to N (default 2), slowly; stops on an object
  s NAME         save the current pose as NAME in poses.yaml
  cup NAME       record a cup (e.g. "cup brown cup"): gripper CLOSED, jaw tips held at RIM height over
                 the cup's CENTRE -> its x/y and rim height go to poses.yaml (cups:), used by place_in
  (empty) / q    leave the phase (phase 1: torque on and hold; phase 2: exit, still holding)
Ctrl+C also holds and exits.

Live wrist camera while posing: a window "SO-101 wrist camera" opens (--no-stream to turn off).
Close this script before running a tool that captures (only one program can use the camera).
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skills.geometry import load_kinematics  # noqa: E402
from skills.arm import attach_follower  # noqa: E402
from skills.settings import load_config  # noqa: E402

SYNC_MAX_DIFF_DEG = 20.0
JAW_TIP_BELOW_TCP_MM = 6.3          # URDF: closed jaw tips reach this far below gripper_frame_link
TABLE_Z_MM = 0.0                    # set from config in main()


def stdin_lines():
    q = queue.Queue()

    def reader():
        while True:
            try:
                q.put(input())
            except EOFError:
                q.put("")
                return
    threading.Thread(target=reader, daemon=True).start()
    return q


def report(arm, kin, label=""):
    q6 = arm.q6()
    T = kin.fk(q6[:5])
    p = T[:3, 3] * 1000
    print(f"{label}joints {np.round(q6[:5], 2)} gripper {q6[5]:.1f} | TCP ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm"
          f", tilt {np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1))):.0f} deg from straight down")
    return q6


def save_pose(poses_file, q6, kin, name):
    """Write/overwrite pose NAME in poses.yaml (joints in LeRobot degrees, gripper 0..100)."""
    f = Path(poses_file)
    data = (yaml.safe_load(f.read_text()) if f.is_file() else None) or {}
    T = kin.fk(q6[:5])
    data[name] = {"joints_deg": [round(float(v), 2) for v in q6[:5]], "gripper": round(float(q6[5]), 1),
                  "tcp_mm": [round(float(v) * 1000, 1) for v in T[:3, 3]],
                  "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    f.write_text("# Named arm poses, written by tools/pose_arm.py (s NAME / --save NAME).\n"
                 "# joints_deg: LeRobot degrees [pan, lift, elbow, wrist_flex, wrist_roll]; gripper 0..100.\n"
                 + yaml.safe_dump(data, sort_keys=False))
    print(f"saved pose {name!r} to {f}")


def save_cup(poses_file, q6, kin, name):
    """Write cup NAME into poses.yaml 'cups:': x/y = TCP x/y (closed jaw tips over the cup centre),
    rim height = jaw-tip height above the table."""
    f = Path(poses_file)
    data = (yaml.safe_load(f.read_text()) if f.is_file() else None) or {}
    p = kin.fk(q6[:5])[:3, 3] * 1000
    tilt = float(np.degrees(np.arccos(np.clip(-kin.fk(q6[:5])[2, 2], -1, 1))))
    rim = p[2] - JAW_TIP_BELOW_TCP_MM - TABLE_Z_MM
    data.setdefault("cups", {})[name] = {"xy_mm": [round(float(p[0]), 1), round(float(p[1]), 1)],
                                         "rim_height_mm": round(float(rim), 1),
                                         "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    cups = data.pop("cups")
    data["cups"] = cups                                       # keep cups at the end of the file
    f.write_text("# Named arm poses, written by tools/pose_arm.py (s NAME / --save NAME).\n"
                 "# joints_deg: LeRobot degrees [pan, lift, elbow, wrist_flex, wrist_roll]; gripper 0..100.\n"
                 "# cups: written by 'cup NAME' (x/y of the cup centre, rim height above the table, mm).\n"
                 + yaml.safe_dump(data, sort_keys=False))
    print(f"saved cup {name!r}: centre ({p[0]:.1f}, {p[1]:.1f}) mm, rim {rim:.1f} mm above the table"
          + (f"  (gripper tilted {tilt:.0f} deg: hold it straight down for an exact x/y)" if tilt > 10 else ""))


def handle(cmd, arm, kin, poses_file, torque_on, speed):
    """Returns True to finish the phase."""
    cmd = cmd.strip()
    if cmd in ("", "q"):
        return True
    if cmd == "t":
        report(arm, kin, "TCP: ")
    elif cmd == "g":
        msg = f"jaw (gripper) reading: {arm.q6()[5]:.1f}"
        try:                                   # read-only registers: how hard the gripper is pushing
            bus = arm.robot.bus
            msg += (f" | load {bus.read('Present_Load', 'gripper', normalize=False)}"
                    f", current {bus.read('Present_Current', 'gripper', normalize=False)} (raw units)")
        except Exception as e:                 # noqa: BLE001
            msg += f" | load/current unavailable ({e})"
        print(msg)
    elif cmd.split()[0] in ("o", "c"):
        parts = cmd.split()
        if not torque_on:
            print("gripper commands work in the holding phase (torque on): press Enter first")
            return False
        try:
            val = float(parts[1]) if len(parts) > 1 else (40.0 if parts[0] == "o" else 2.0)
        except ValueError:
            print("usage: o [N] / c [N], N in 0..100")
            return False
        goal = arm.q6()
        goal[5] = float(np.clip(val, 0, 100))
        arm.move([goal], speed)                # arm joints = where they are; only the gripper moves
        time.sleep(0.3)
        print(f"gripper commanded {goal[5]:.0f}, jaw reads {arm.q6()[5]:.1f}")
    elif cmd.startswith("cup ") and cmd[4:].strip():
        save_cup(poses_file, arm.q6(), kin, cmd[4:].strip())
    elif cmd.startswith("s ") and cmd[2:].strip():
        save_pose(poses_file, arm.q6(), kin, cmd[2:].strip())
    else:
        print("commands: t = TCP, g = jaw reading, o [N] / c [N] = open/close gripper, s NAME = save pose, "
              "cup NAME = record a cup, Enter = next phase / exit")
    return False


def holding_phase(cmds, arm, kin, poses_file, speed):
    """cmds: the ONE stdin reader queue of this process (a second reader would steal lines)."""
    print("HOLDING (torque on). Commands: t, g, o [N], c [N], s NAME. Enter on an empty line = exit (keeps holding).")
    while not handle(cmds.get(), arm, kin, poses_file, True, speed):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--port", default=None)
    p.add_argument("--leader-port", default=None)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--leader", action="store_true", help="teleop with the leader arm (needs leader_port)")
    mode.add_argument("--by-hand", action="store_true", help="the default; kept for compatibility")
    mode.add_argument("--release", action="store_true")
    p.add_argument("--speed", type=float, default=20.0, help="deg/s for leader sync and gripper moves")
    p.add_argument("--save", metavar="NAME", default=None, help="save the final holding pose as NAME in poses.yaml")
    p.add_argument("--no-stream", action="store_true", help="don't open the live wrist-camera window")
    a = p.parse_args()

    cfg = load_config(a.config)
    r = cfg["robot"]
    port, lport = a.port or r["port"], a.leader_port or r["leader_port"]
    global TABLE_Z_MM
    TABLE_Z_MM = float(cfg["workspace"]["table_z_mm"])
    kin = load_kinematics(cfg)
    poses_file = cfg.get("poses_file") or (ROOT / "poses.yaml")
    sys.path.insert(0, str(cfg["calibration"]["classical_dir"]))
    import pick_place as PP  # noqa: E402  (after kinematics: same so101_kinematics module)

    use_leader = a.leader
    stream = None
    if not a.no_stream and not a.release:
        from skills.stream import open_stream   # live view while you pose the arm
        stream = open_stream(cfg["camera"], cfg["camera"]["rotation_for_claude"])
        if stream is not None:
            stream.set_status("posing: move the arm so the camera sees the table")
    print("Connecting (never recalibrates, never drops a holding arm).")
    arm, how = attach_follower(PP, port, r["id"], lport if use_leader else None, r["leader_id"])
    print(how)
    try:
        if a.release:
            report(arm, kin, "now: ")
            input("SUPPORT THE ARM with your hand, then press Enter to switch torque OFF: ")
            arm.release()
            print("Torque off.")
            return

        if not use_leader:
            input("Torque will switch OFF and the arm will drop: HOLD IT, then press Enter: ")
            arm.release()
            cmds = stdin_lines()
            print("Move the follower by hand to the pose, hold it still, and press Enter on an empty line "
                  "(t = print TCP, g = jaw reading).")
            while not handle(cmds.get(), arm, kin, poses_file, False, a.speed):
                pass
            q6 = arm.q6()
            arm.send(q6)                       # goal = here, then torque on: no jump
            arm.robot.bus.enable_torque()
            report(arm, kin, "HOLDING: ")
            if a.save:
                save_pose(poses_file, arm.q6(), kin, a.save)
            holding_phase(cmds, arm, kin, poses_file, a.speed)
        else:
            lead = arm.leader.get_action()
            goal = np.array([lead[f"{j}.pos"] for j in PP.ALL_JOINTS])
            diff = goal - arm.q6()
            print("Leader minus follower (deg):", np.round(diff, 1))
            if np.max(np.abs(diff[:5])) > SYNC_MAX_DIFF_DEG:
                print(f"Some joints differ by more than {SYNC_MAX_DIFF_DEG:.0f} deg. Put the LEADER roughly in "
                      "the follower's pose first, then rerun.")
                return
            if input(f"The follower will move to the leader pose at {a.speed:.0f} deg/s. Type 'go': ").strip() != "go":
                return
            arm.move([goal], a.speed)
            cmds = stdin_lines()
            print("Teleop running. Enter = hold here & exit | t = print TCP | s NAME = save pose")
            while True:
                arm.teleop_step()
                try:
                    cmd = cmds.get_nowait()
                except queue.Empty:
                    time.sleep(1 / 30)
                    continue
                if handle(cmd, arm, kin, poses_file, False, a.speed):
                    break
            arm.hold()
            time.sleep(0.3)
            report(arm, kin, "HOLDING: ")
            if a.save:
                save_pose(poses_file, arm.q6(), kin, a.save)
        print("Exiting with the arm HOLDING (torque on). Release later with: python tools/pose_arm.py --release")
    except KeyboardInterrupt:
        arm.hold()
        print("\nCtrl+C: holding position (torque on).")
    finally:
        arm.disconnect()                        # torque unchanged
        if stream is not None:
            stream.close()


if __name__ == "__main__":
    main()
