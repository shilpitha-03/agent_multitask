"""Object layouts that are realistic for the real setup (pure numpy: shared by reset events, the scripted demo
generator, the fixed eval set, and the printed sheet used to lay out the real objects).

Frame: robot base (env frame), x forward, y left, metres. Two bands:
  "real": where the real demos had the objects. The target lies in its own grasp band (from the 122 real demos,
          +-1 cm); the distractors lie anywhere along the row the demos used.
  "wide": the widened band used for randomisation. Still well inside reach and the wrist camera's view, in front of
          the cups.
Constraints for both: object centres >= MIN_SEP apart, clear of the jaw that hangs 2 cm above the table in the rest
pose (REST_TIP_XY), and clear of the cups. Cubes get a random yaw (+-25 deg); the sharpener lies across the arm (+-30 deg), as
in the real demos.
"""

import json
import math
import os
from pathlib import Path

import numpy as np

_ASSETS = Path(os.environ.get("LEISAAC_ASSETS_ROOT", Path(__file__).resolve().parents[5] / "assets"))
CFG = json.loads((_ASSETS / "scenes/so101_sharpener_cube/real_robot.json").read_text())

OBJECTS = ("red_cube", "yellow_cube", "sharpener")
BANDS = {k: np.array(v, float) for k, v in CFG["object_bands"].items()}  # name -> [[x_lo, y_lo], [x_hi, y_hi]]
ROW = np.array([np.min([b[0] for b in BANDS.values()], 0), np.max([b[1] for b in BANDS.values()], 0)])
WIDE = np.array([[0.15, -0.14], [0.25, 0.12]])
CUPS_XY = {"brown_cup": (0.3517, 0.0347), "red_cup": (0.3424, -0.0407)}
# Objects v2 (opt-in SO101_OBJECTS=v2, twin v5): cup centres from the user's tape measurements (2026-12-08): both
# 41 cm from the base rear face (x = -0.031; the pan axis is at x = 0.038), tape roll 3.5 cm left and red cup 5 cm
# right of the pan axis, so 8.5 cm apart. Sets the scene defaults and the other cup's offset in reconstructed layouts.
# v2b = v2 with the cubes kept at 12 g (scene builder); same cup positions.
OBJECTS_VERSION = os.environ.get("SO101_OBJECTS", "v1")
if OBJECTS_VERSION in ("v2", "v2b"):
    CUPS_XY = {"brown_cup": (0.379, 0.035), "red_cup": (0.379, -0.050)}
CUP_KEEPOUT = 0.08  # object centre to cup centre (cup radius 3.7 cm + object + margin)
MIN_SEP = 0.05
REST_TIP_XY = np.array([0.177, 0.01])
REST_KEEPOUT = 0.045
SHARPENER_YAW_JITTER = math.radians(30)
CUBE_YAW = math.radians(25)  # real demos' wrist roll at the grasp stays within about +-22 deg


def _ok(p, placed, cups):
    return (
        all(np.linalg.norm(p - q) >= MIN_SEP for q in placed)
        and np.linalg.norm(p - REST_TIP_XY) >= REST_KEEPOUT
        and all(np.linalg.norm(p - np.asarray(c)) >= CUP_KEEPOUT for c in cups.values())
    )


def sample_layout(rng: np.random.Generator, target: str, mode: str = "real", cups=CUPS_XY, max_tries=2000):
    """{name: (x, y, yaw)} for all three objects. `target` is placed first, inside its band."""
    order = [target] + [o for o in OBJECTS if o != target]
    for _ in range(max_tries):
        placed, out = [], {}
        for name in order:
            box = (BANDS[name] if name == target else ROW) if mode == "real" else WIDE
            for _ in range(200):
                p = rng.uniform(box[0], box[1])
                if _ok(p, placed, cups):
                    break
            else:
                break  # restart the whole layout
            placed.append(p)
            if name == "sharpener":
                yaw = math.atan2(p[1], p[0]) + math.pi / 2 + rng.uniform(-1, 1) * SHARPENER_YAW_JITTER
            else:
                yaw = rng.uniform(-CUBE_YAW, CUBE_YAW)
            out[name] = (float(p[0]), float(p[1]), float(yaw))
        if len(out) == len(OBJECTS):
            return out
    raise RuntimeError(f"no valid layout for {target} in {mode} band")
