"""Closed-loop A/B evaluation manifest on the 12 held-out counterfactual layouts (never in any training data).

    python finetune/build_heldout_eval_manifest.py

12 layouts (6 familiar, 6 expanded) x {original, swapped} x 3 instructions = 72 episodes, in the format of
eval_manifest_sharpener_cube.py / validation/metrics.py:
- the layout is from heldout_eval_layouts.json. counterfactual.objects_for applies: original = red at A, swapped = red
  at B, the sharpener fixed; cube yaw 0; cups at their nominal positions.
- the start pose is the real rest pose (as in the synthetic data).
- the seed (policy-server flow-matching noise) depends only on (layout, task). Both arrangements and every policy see
  the same noise, so a paired comparison differs only in the cube colours, or only in the policy.
Writes $EVAL_ROOT/heldout_eval_manifest.json.
"""
import os
import json
from pathlib import Path

SRC = Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1] / "data/sim_cf_v3_v6flat_v3c")) / "manifest/heldout_eval_layouts.json"
OUT = Path(os.environ.get("EVAL_ROOT", Path(__file__).resolve().parents[1] / "data/ab_cf_v6flat_v3c")) / "heldout_eval_manifest.json"
TASKS = [("Pick up the red cube and place it in the brown cup.", "red_cube", "brown_cup"),
         ("Pick up the yellow cube and place it in the brown cup.", "yellow_cube", "brown_cup"),
         ("Pick up the pencil sharpener and place it in the red cup.", "sharpener", "red_cup")]

H = json.load(open(SRC))
cups = {k: [float(v[0]), float(v[1])] for k, v in H["cups_nominal_xy"].items()}
eps = []
for li, g in enumerate(H["layouts"]):
    assert g["status"] == "ok"
    A, B = [float(v) for v in g["pos_A"][:2]], [float(v) for v in g["pos_B"][:2]]
    for arr in ("original", "swapped"):
        red, yel = (A, B) if arr == "original" else (B, A)
        objs = {"red_cube": red + [0.0], "yellow_cube": yel + [0.0], "sharpener": [float(v) for v in g["sharpener"]]}
        for ti, (instr, target, dest) in enumerate(TASKS):
            eps.append({
                "id": f"{g['gid']}_{arr}_t{ti}", "episode": li * 100 + (arr == "swapped") * 10 + ti,
                "task_index": ti, "instruction": instr, "target": target, "destination": dest,
                "scene_type": "cf_heldout", "n_objects": 3, "cube_order": f"red_at_{'A' if arr == 'original' else 'B'}",
                "seed": 700000 + li * 10 + ti,
                "initial_joints_real_deg": [float(v) for v in H["rest_pose_real"]],
                "initial_joints_sim_rad": [float(v) for v in H["q_rest_sim"]],
                "initial_gripper_real": float(H["rest_pose_real"][5]),
                "layout": {"objects": objs, "cups": cups},
                "gid": g["gid"], "subset": g["subset"], "arrangement": arr, "pair_type": g.get("pair_type"),
                "cells": g.get("cells"), "pos_A": A, "pos_B": B, "red_at": "A" if arr == "original" else "B",
            })
man = {"_doc": __doc__, "source": str(SRC), "twin": "v6flat_v3c (SO101_JOINTS v3, ACTUATOR v3, MAT v2, OBJECTS v2b, "
       "WRIST_CAMERA v3c, APPEARANCE v2 nominal, no domain randomisation)", "n": len(eps), "episodes": eps}
OUT.parent.mkdir(parents=True, exist_ok=True)
assert not OUT.exists(), f"{OUT} exists"
OUT.write_text(json.dumps(man, indent=1))
print(f"{len(eps)} episodes -> {OUT}")
