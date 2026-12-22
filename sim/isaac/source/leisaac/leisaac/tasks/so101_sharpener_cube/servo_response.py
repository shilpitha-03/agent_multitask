"""Real STS3215 response to commanded positions, identified from the real dataset (commanded action -> recorded
state; so101-sim/ (calibration workspace, not published) validation/actuator_fit.py, held-out errors in outputs/real2sim_validation/actuator_fit.json):
  arm joints: the state follows the command 4 frames (133 ms) late
  gripper:    3 frames late, first-order lag alpha 0.4 per frame, at most 4 units (2.7 rad/s) per frame
The twin's PD actuators already follow targets ~1 frame late, so the delays here are one frame shorter.

v3 (twin v4) adds what the real arm servos do at the end of a move: they stop short of the target, against the
direction of motion (dead band + friction), e.g. the elbow stays 2.8 deg short when it arrives moving down and lands
on target moving up. Per arm joint, a play operator on the delayed command: the output holds still until the
command leaves [y - b_down, y + b_up], then follows it b_up (rising) / b_down (falling) behind; state = output + c.
With the play operator the real delay is 3 frames. Fitted on even episodes, tested on odd:
so101-sim/ (calibration workspace, not published) validation/actuator_play_fit.py -> outputs/real2sim_validation/actuator_play_fit.json
(held-out arm MAE 0.834 deg with the v2 delay model -> 0.306 deg). Constants frozen 2026-12-07. The gripper is as v2.

Opt-in (Phase 1 diagnosis): SO101_ACTUATOR=v2 or v3; v1 (default) = commands applied directly, as before.
Operates on real-degree commands (so_follower units, gripper 0..100), before joint_map.real_to_sim.
"""
import os
from collections import deque

import numpy as np

ACTUATOR_VERSION = os.environ.get("SO101_ACTUATOR", "v1")
ARM_DELAY, GRIP_DELAY, GRIP_ALPHA, GRIP_RATE = 3, 2, 0.4, 4.0  # v2
ARM_DELAY_V3 = 2
# v3 play operator per arm joint (pan, lift, elbow, wrist_flex, wrist_roll), degrees
PLAY_B_UP = np.array([0.6, 0.0, 0.0, 1.4, 0.4])
PLAY_B_DOWN = np.array([1.0, 1.2, 2.8, 1.0, 0.4])
PLAY_C = np.array([-0.103, 0.251, -0.044, 0.0, -0.04])


class ServoResponse:
    def __init__(self, initial_real_deg, enabled=None, version=None):
        self.version = version or ACTUATOR_VERSION
        self.enabled = (self.version in ("v2", "v3")) if enabled is None else enabled
        self.arm_delay = ARM_DELAY_V3 if self.version == "v3" else ARM_DELAY
        q0 = np.asarray(initial_real_deg, np.float64)
        n = max(self.arm_delay, GRIP_DELAY) + 1
        self.buf = deque([q0.copy()] * n, maxlen=n)
        self.grip = float(q0[5])
        self.play = q0[:5] - PLAY_C  # play-operator output; the arm starts at rest at q0

    def __call__(self, action_real_deg):
        a = np.asarray(action_real_deg, np.float64)
        if not self.enabled:
            return a
        self.buf.append(a.copy())
        out = self.buf[-1 - self.arm_delay].copy()
        if self.version == "v3":
            u = out[:5]
            self.play = np.where(u > self.play + PLAY_B_UP, u - PLAY_B_UP,
                                 np.where(u < self.play - PLAY_B_DOWN, u + PLAY_B_DOWN, self.play))
            out[:5] = self.play + PLAY_C
        g_tgt = self.buf[-1 - GRIP_DELAY][5]
        self.grip += float(np.clip(GRIP_ALPHA * (g_tgt - self.grip), -GRIP_RATE, GRIP_RATE))
        out[5] = self.grip
        return out
