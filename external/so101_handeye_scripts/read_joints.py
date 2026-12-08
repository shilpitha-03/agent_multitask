#!/usr/bin/env python
"""Read the SO-101 follower's joint angles. READ-ONLY: never enables or disables torque,
never moves the arm (connecting through SO101Follower would re-enable torque and can jump
the arm to an old goal; this talks to the bus directly).

    python read_joints.py --port /dev/ttyACM0 --id so101_follower_vasco            # once
    python read_joints.py --port /dev/ttyACM0 --id so101_follower_vasco --watch    # live, Ctrl+C to stop

Prints LeRobot degrees (what the scripts use), URDF degrees (after your JOINT_OFFSETS_DEG),
the gripper value (0-100) and, if so101_kinematics is importable, the TCP position.
"""
import argparse
import json
import pathlib
import time

import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

p = argparse.ArgumentParser()
p.add_argument("--port", required=True)
p.add_argument("--id", required=True, help="follower calibration id (the .json file name)")
p.add_argument("--calib-dir", default=str(pathlib.Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"))
p.add_argument("--watch", action="store_true")
a = p.parse_args()

f = pathlib.Path(a.calib_dir) / f"{a.id}.json"
if not f.is_file():
    raise SystemExit(f"No calibration file {f} (check --id / --calib-dir)")
calib = {n: MotorCalibration(**v) for n, v in json.loads(f.read_text()).items()}
motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(ARM)}
motors["gripper"] = Motor(6, "sts3215", MotorNormMode.RANGE_0_100)
bus = FeetechMotorsBus(port=a.port, motors=motors, calibration=calib)
bus.connect(handshake=False)

try:
    from so101_kinematics import JOINT_OFFSETS_DEG, SO101Kinematics
    kin = SO101Kinematics(tip_offset_m=0.0)
except Exception:
    JOINT_OFFSETS_DEG, kin = None, None

np.set_printoptions(precision=1, suppress=True)
try:
    while True:
        pos = bus.sync_read("Present_Position")
        q = np.array([pos[n] for n in ARM])
        line = f"LeRobot deg {q}  gripper {pos['gripper']:5.1f}"
        if JOINT_OFFSETS_DEG is not None:
            line += f" | URDF deg {q - JOINT_OFFSETS_DEG}"
        if kin is not None:
            line += f" | TCP mm {kin.fk(q)[:3, 3] * 1000}"
        print(line, end="\r" if a.watch else "\n", flush=True)
        if not a.watch:
            break
        time.sleep(0.1)
except KeyboardInterrupt:
    print()
finally:
    bus.disconnect(disable_torque=False)