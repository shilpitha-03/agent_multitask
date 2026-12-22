"""Nominal appearance of the twin (lights and scene materials), opt-in by version.

SO101_APPEARANCE=v1 (default): the look as built (scene USD materials, dome 1600 + overhead disk 2000 r 0.25 at
x 0.15) -- unchanged.
SO101_APPEARANCE=v2 (visual-fidelity stage, 2026-12): corrections measured against real wrist frames at recorded
robot states (state-forced renders, calibration episodes; held-out episodes for checking). The values and their
provenance live in assets/scenes/so101_sharpener_cube/appearance_<version>.json:
  "lights":    {"dome": {"intensity"}, "ceiling": {"intensity", "radius", "pos": [x, y, z]}}
  "materials": {<Looks material name>: [r, g, b]}       UsdPreviewSurface diffuseColor (linear)
  "textures":  {<Looks material name>: [r, g, b]}       photo-texture scale (linear)
The camera transform (colour cast, lens) is NOT part of the profile: the real/twin fixed jaw (white PLA) matches
within dE2000 ~2, so the camera model stays as calibrated and only surfaces that are wrong are changed.
Domain randomisation (events.randomize_appearance) remembers whatever look is live at its first reset, so with v2
it randomises around the v2 look.
"""
import json
import os

APPEARANCE_VERSION = os.environ.get("SO101_APPEARANCE", "v1")
try:
    from leisaac.utils.constant import ASSETS_ROOT
except ImportError:  # outside Isaac (analysis scripts): the repo's assets folder
    import pathlib
    ASSETS_ROOT = str(pathlib.Path(__file__).resolve().parents[5] / "assets")


def load(version: str | None = None) -> dict | None:
    """The appearance profile for `version` (None for v1 = as built)."""
    version = version or APPEARANCE_VERSION
    if version == "v1":
        return None
    with open(f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/appearance_{version}.json") as f:
        return json.load(f)


APPEARANCE = load()
