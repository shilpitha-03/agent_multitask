"""The config behaviour: switches (docs/BEHAVIOUR_SWITCHES.md), each on and off. Offline: fake arm,
fake camera, fake Claude from test_api; the real kinematics and classical planner."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_api import CAP, make  # noqa: E402,F401  (fixture)

from agent import prompts  # noqa: E402
from skills import api, motion  # noqa: E402

pytestmark = pytest.mark.skipif(not (CAP / "detection.json").is_file(), reason="saved pick capture not available")

# Dec 8 real run (logs/agent/20261208_210407_*, block 06): from home_look the sharpener at (250, 52) mm did not plan
# ("jaw tips 17.2 mm out of level at tilt 35 deg"); it planned from search_left.
HOME_LOOK_DEC8 = [-9.36, 0.84, -0.53, 63.34, -4.44, 3.76]
SEARCH_LEFT = [-36.0, 67.0, -93.4, 100.6, -1.5]
SEARCH_RIGHT = [33.0, 67.0, -93.3, 100.5, -1.5]


def sighting(s, name, xy_mm, yaw=None, how="scene_report", z=25.0):
    s.objects_seen[name] = {"xyz": [xy_mm[0], xy_mm[1], z], "yaw": yaw, "t": time.time(), "how": how}


# ------------------------------------------------------------------ pick_ik_seeds
def test_ik_seeds_fix_the_dec8_sharpener_plan(make):
    s, _ = make()
    g = api._geometry("pencil sharpener", s.cfg["objects"]["pencil sharpener"])
    planner, pa = s.planner(g["width"], 2.9)
    kw = dict(half_mm=g["width"] / 2, grasp_z_mm=g["grasp_z"], yaw_period=math.radians(g["period"]))
    args = (s.PP, planner, s.kin, pa, np.array(HOME_LOOK_DEC8), np.array([0.250, 0.0523]),
            math.radians(-63.2 + 90), 40)
    _, pr, _ = motion.plan_pick(*args, **kw)                                       # switch off: as before
    assert pr and "17.2 mm out of level" in pr[0]
    steps, pr, info = motion.plan_pick(*args, seeds=[SEARCH_LEFT, SEARCH_RIGHT], **kw)
    assert not pr and info["seed_index"] == 1 and info["tilt_deg"] == 0


def test_ik_seeds_switched_off_gives_no_seeds(make):
    s, _ = make()
    s.beh.pick_ik_seeds = False
    r = api.pick("yellow cube")
    assert r == "picked"                               # sanity: the normal case is unaffected
    assert api._ik_seeds() == ()


# ------------------------------------------------------------------ pick_from_sighting
def test_pick_goes_straight_to_a_recent_sighting(make, capsys):
    s, true_xy = make()
    sighting(s, "yellow cube", true_xy * 1000 + [6.0, -4.0])             # scene_report: ~7 mm off, no yaw
    r = api.pick("yellow cube")
    out = capsys.readouterr().out
    assert r == "picked" and "going straight to a close-up" in out
    assert s.vision_calls == 1                         # the close-up only: no locate() / search() first
    assert "yellow cube" not in s.objects_seen         # held now: no table position any more
    assert "[straight from here]" in out


def test_stale_sighting_falls_back_to_search(make, capsys):
    s, true_xy = make()
    sighting(s, "yellow cube", true_xy * 1000 + [60.0, 0.0])            # 60 mm off: > 40 mm close-up limit
    api.pick("yellow cube")
    out = capsys.readouterr().out
    # the close-up rejected the sighting and pick() searched instead (the fake camera only has a real image at
    # home_look, so the search from the close-up pose itself cannot succeed here)
    assert "did not confirm" in out and "searching for the yellow cube" in out and "[locate]" in out
    assert s.objects_seen.get("yellow cube", {}).get("how") != "scene_report"     # the stale sighting is gone


def test_old_sighting_is_not_used(make, capsys):
    s, true_xy = make()
    sighting(s, "yellow cube", true_xy * 1000)
    s.objects_seen["yellow cube"]["t"] -= 10_000                        # older than sighting_max_age_s
    assert api.pick("yellow cube") == "picked"
    assert "going straight" not in capsys.readouterr().out


def test_sighting_switched_off_searches_as_before(make, capsys):
    s, true_xy = make()
    s.beh.pick_from_sighting = False
    sighting(s, "yellow cube", true_xy * 1000)
    assert api.pick("yellow cube") == "picked"
    out = capsys.readouterr().out
    assert "going straight" not in out and "[locate]" in out and s.vision_calls == 2


def test_prompt_rules_follow_the_switch():
    on = prompts.task_rules({"behaviour": {"pick_from_sighting": True}})
    off = prompts.task_rules({"behaviour": {"pick_from_sighting": False}})
    assert 'Do NOT look("home_look") before a pick' in on and "{MOVE_RULE}" not in on
    assert 'look("home_look") (or search())' in off and "Do NOT look" not in off
    assert "refused: blocked" in on and "refused: blocked" in off


# ------------------------------------------------------------------ jaw_clearance_check / narrow_open_when_tight
def test_jaw_footprint_geometry():
    jaw = {"fixed_thickness": 0.010, "moving_thickness": 0.010, "finger_width": 0.022, "margin": 0.005}
    obj = [("red cube", "object", (0.080, 0.0), 0.0177)]
    # jaws closing along +x, cube half 12.5 mm, fixed-jaw clearance 6 mm
    assert motion.jaw_blockers((1, 0), (0, 0), 0.0125, 0.006, 0.140, jaw, obj)        # fully open: moving jaw hits
    assert not motion.jaw_blockers((1, 0), (0, 0), 0.0125, 0.006, 0.056, jaw, obj)    # narrow: clear
    assert not motion.jaw_blockers((0, 1), (0, 0), 0.0125, 0.006, 0.140, jaw, obj)    # jaws across it: clear
    assert not motion.jaw_blockers((-1, 0), (0, 0), 0.0125, 0.006, 0.140, jaw, obj)   # fixed jaw side: clear
    assert motion.gap_for_open({25: 55, 40: 90, 100: 140}, 40) == 90
    assert abs(motion.open_for_gap({25: 55, 40: 90, 100: 140}, 56) - 25.4) < 0.1


def _surround(s, c_mm, obj_mm, cup_mm):
    """Other objects at -x / +y and the cups at +x / -y around the target (at obj_mm / cup_mm)."""
    sighting(s, "red cube", (c_mm[0] - obj_mm, c_mm[1]), yaw=0.0, how="locate")
    sighting(s, "pencil sharpener", (c_mm[0], c_mm[1] + obj_mm), yaw=0.0, how="locate", z=12.0)
    s.cups_seen["brown cup"] = ([c_mm[0] + cup_mm, c_mm[1]], time.time(), "scene")
    s.cups_seen["red cup"] = ([c_mm[0], c_mm[1] - cup_mm], time.time(), "scene")


def test_tight_spot_opens_narrower(make, capsys):
    s, true_xy = make()
    _surround(s, true_xy * 1000, obj_mm=80.0, cup_mm=100.0)
    r = api.pick("yellow cube", into="brown cup")
    out = capsys.readouterr().out
    assert r == "picked" and "opening only to" in out
    import json
    plans = [json.loads(l) for l in (s.run_dir / "skills.jsonl").read_text().splitlines()]
    steps = [st for p in plans if p.get("skill") == "plan" for st in p["steps"]]
    descend = [st for st in steps if st["kind"] == "descend"]
    assert descend and all(st["q_end"][5] < 40 for st in descend)    # went down beside the cube only narrow open


def test_tight_spot_refused_when_narrow_is_switched_off(make):
    s, true_xy = make()
    s.beh.narrow_open_when_tight = False
    _surround(s, true_xy * 1000, obj_mm=80.0, cup_mm=100.0)
    r = api.pick("yellow cube", into="brown cup")
    assert r.startswith("refused: blocked") and s.arm.moves == []


def test_boxed_in_is_refused_before_moving(make):
    s, true_xy = make()
    _surround(s, true_xy * 1000, obj_mm=45.0, cup_mm=75.0)
    r = api.pick("yellow cube", into="brown cup")
    assert r.startswith("refused: blocked") and "(also with a narrower opening)" in r
    assert "pick it first" in r and "Nothing moved" in r
    assert s.arm.moves == [] and s.held is None


def test_jaw_check_switched_off_ignores_neighbours(make):
    s, true_xy = make()
    s.beh.jaw_clearance_check = False
    _surround(s, true_xy * 1000, obj_mm=45.0, cup_mm=75.0)
    assert api.pick("yellow cube", into="brown cup") == "picked"       # as before: no neighbour check


# ------------------------------------------------------------------ prefer_small_wrist_turn
def test_place_keeps_the_wrist_roll_when_allowed(make):
    s, true_xy = make()
    assert api.pick("yellow cube") == "picked"
    roll0 = float(s.q6()[4])
    assert api.place_in("brown cup") == "placed"
    rolls = [q[4] for path in s.arm.moves[-4:] for q in path]
    assert max(abs(r - roll0) for r in rolls) < 90


def test_every_switch_defaults_off_without_the_config_section(make):
    s, _ = make(behaviour={})
    b = s.beh
    assert not (b.pick_ik_seeds or b.pick_from_sighting or b.prefer_small_wrist_turn or b.jaw_clearance_check
                or b.narrow_open_when_tight)
