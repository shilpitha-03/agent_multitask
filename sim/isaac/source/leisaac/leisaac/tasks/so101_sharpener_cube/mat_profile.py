"""Shape of the mat's top surface (twin v4). The real mat lies on a plywood board that is clamped flat under the robot
and rises towards the far wall: 5 mm at the cup front, 10 mm at the cup back, 12-13 mm at the far wall, measured by
the user on 2026-12-07 (assets/scenes/so101_sharpener_cube/real_robot.json, mat_profile_v2).

Opt-in: SO101_MAT=v2 selects the measured profile (scene_mat_v2.usd + objects placed on it); v1 (default) = the
flat mat, as before. SO101_MAT=v3 (visual-fidelity stage) = the same v2 surface; its scene adds the mat continuing
4.2 cm up the walls (estimated from the real mat/wall boundary, build_so101_sharpener_cube_scene.py MAT_SKIRT_H);
SO101_MAT=v4 = the same surface with the rise as a 45 deg cove (visual; the vertical v3 skirt rendered dark). lift(x) is the height of the mat top above the robot's mounting plane at x (robot base frame,
metres); piecewise linear between the measured points, flat beyond the ends.
"""
import json
import os
import numpy as np

MAT_VERSION = os.environ.get("SO101_MAT", "v1")
try:
    from leisaac.utils.constant import ASSETS_ROOT
except ImportError:  # outside Isaac (analysis scripts): the repo's assets folder
    import pathlib
    ASSETS_ROOT = str(pathlib.Path(__file__).resolve().parents[5] / "assets")
_REAL = f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/real_robot.json"


def _load(version=None):
    version = version or MAT_VERSION
    version = "v2" if version in ("v3", "v4") else version  # v3/v4 = the v2 surface + mat skirt/cove up the walls (scene only)
    if version == "v1":
        return np.array([0.0, 1.0]), np.zeros(2)
    p = json.load(open(_REAL))[f"mat_profile_{version}"]
    return np.asarray(p["x_m"], float), np.asarray(p["lift_m"], float)


_X, _H = _load()


def lift(x, version=None):
    """Mat-top height (m) at x (m); numpy or torch input (returns the same kind)."""
    xs, hs = (_X, _H) if version is None else _load(version)
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return torch.as_tensor(np.interp(x.detach().cpu().numpy(), xs, hs), dtype=x.dtype, device=x.device)
    except ImportError:
        pass
    return np.interp(x, xs, hs)


def slope(x, version=None):
    """d lift / dx at x (central difference over 1 cm; flat parts give 0)."""
    return (lift(x + 0.005, version) - lift(x - 0.005, version)) / 0.01
