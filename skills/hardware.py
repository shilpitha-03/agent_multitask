"""Read-only hardware access for perception checks.

read_joints(): talks to the Feetech bus directly (like read_joints.py in the hand-eye scripts):
opens the port without handshake, reads Present_Position, closes WITHOUT touching torque.
It never writes to the servos, so it cannot move the arm or make it drop.

Camera: opened exactly like the calibration (cv2.VideoCapture(dev, CAP_V4L2)), 640x480.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def read_joints(port: str, robot_id: str, calibration_dir, samples: int = 3, still_tol_deg: float = 0.5):
    """Return (q_arm_deg[5] in LeRobot degrees, gripper 0..100, spread_deg).

    Reads `samples` times 50 ms apart and returns the median; spread_deg is the largest
    per-joint range across the samples (the arm should be still: < still_tol_deg)."""
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    f = Path(calibration_dir).expanduser() / f"{robot_id}.json"
    if not f.is_file():
        raise FileNotFoundError(f"No follower calibration file {f} (check robot.id / robot.calibration_dir)")
    calib = {n: MotorCalibration(**v) for n, v in json.loads(f.read_text()).items()}
    # Same motor table and normalisation as SO101Follower(use_degrees=True)
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, n in enumerate(ARM_JOINTS)}
    motors["gripper"] = Motor(6, "sts3215", MotorNormMode.RANGE_0_100)
    bus = FeetechMotorsBus(port=port, motors=motors, calibration=calib)
    bus.connect(handshake=False)           # opens the port only; no writes
    try:
        reads = []
        for i in range(max(1, samples)):
            pos = bus.sync_read("Present_Position")
            reads.append([pos[n] for n in ARM_JOINTS] + [pos["gripper"]])
            if i + 1 < samples:
                time.sleep(0.05)
    finally:
        bus.disconnect(disable_torque=False)   # leave torque exactly as it was
    R = np.asarray(reads, float)
    spread = float(np.max(R[:, :5].max(0) - R[:, :5].min(0)))
    med = np.median(R, axis=0)
    if spread > still_tol_deg:
        print(f"WARNING: arm moved during the joint read (spread {spread:.2f} deg)")
    return med[:5], float(med[5]), spread


class Camera:
    """Wrist camera, raw frames only (rotation is applied later for Claude)."""

    def __init__(self, device, width=640, height=480, fourcc=None, flush_frames=8):
        self.device, self.wh, self.flush = device, (int(width), int(height)), int(flush_frames)
        dev = int(device) if str(device).isdigit() else str(device)
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {device}. Check camera.device (v4l2-ctl --list-devices) "
                               "and that no other program uses it.")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.wh[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.wh[1])
        f = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.fourcc = "".join(chr((f >> 8 * i) & 0xFF) for i in range(4))

    def grab(self) -> np.ndarray:
        for _ in range(self.flush):
            self.cap.read()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        if (frame.shape[1], frame.shape[0]) != self.wh:
            raise RuntimeError(f"camera gives {frame.shape[1]}x{frame.shape[0]}, intrinsics are for "
                               f"{self.wh[0]}x{self.wh[1]}")
        return frame

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
