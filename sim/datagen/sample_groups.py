"""Sample and pre-validate counterfactual layout groups for the twin v6 scripted generator (WSL, numpy, no Isaac).

Slots: F00..F{nF-1} familiar (real-demo band), E00..E{nE-1} expanded (wide box; each slot has a fixed pair of coverage
cells, counterfactual.expanded_schedule, so a failed group is replaced in the same region and coverage quotas hold).
Every slot gets `--alts` alternative groups (a, b, c, ...); the generator runs them in order until one completes.
Held-out evaluation layouts (H-F.., H-E..) are sampled from separate seeds and never enter the training manifest.

Per group: cube positions A and B (x, y, yaw), sharpener pose; nominal cups (placement.CUPS_XY, objects v2b);
constraints of placement.py (objects >= 5 cm apart, 8 cm from cup centres, 4.5 cm from the rest-jaw point);
a shared survey seed whose human survey pose sees all three objects (lens model v3b: >= 80 % of the camera-facing
surface samples inside the 480x640 image, 8 px from the border and off the jaws, at the start and end of the hold);
and, for each of the six episodes, up to 3 branch seeds whose plans pass IK, joint limits, speed and the human
posture envelope. Appearance parameters per group (counterfactual.sample_appearance).

    SO101_JOINTS=v3 SO101_MAT=v4 SO101_OBJECTS=v2b SO101_ACTUATOR=v3 python sample_groups.py --out <dir>
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from multiprocessing import Pool

import numpy as np

import twin  # noqa: E402

assert twin.joint_map.JOINTS_VERSION == "v3" and twin.mat_profile.MAT_VERSION == "v4" and twin.placement.OBJECTS_VERSION == "v2b"
cf = twin._load("counterfactual")
sc = twin._load("scripted")
pl = twin.placement
STATS = str(Path(__file__).resolve().parents[1] / "isaac/assets/scenes/so101_sharpener_cube" / "demo_stats.json")
MASTER = 20261209
MARGIN_PX, VIS_FRAC = 8, 0.8
N_BRANCH, MAX_BRANCH_TRIES, MAX_SURVEY_TRIES, MAX_LAYOUT_TRIES = 3, 10, 40, 25
CUBE_YAW_FIXED = 0.0  # rad: cubes axis-aligned as in the real layouts (yaw ~0); only positions + sharpener yaw vary
_W = {}


def worker():
    if not _W:
        import cv2
        from visual import JAW_ZONE

        _W["kin"] = twin.make_kin()
        _W["cam"] = twin.WristCameraV3(_W["kin"], "v3b")
        _W["P"] = cf.configure_planner(sc.ScriptedPickPlace(_W["kin"], STATS))
        _W["jaw"] = JAW_ZONE
        _W["q_rest"] = twin.joint_map.real_to_sim(cf.REST_POSE_REAL)
        _W["samples"] = {n: cf.surface_samples(n) for n in ("red_cube", "yellow_cube", "sharpener")}
    return _W


def lift(x):
    return float(twin.mat_profile.lift(np.array([x]))[0])


def ok_pos(p, placed):
    return (all(np.linalg.norm(p - q) >= pl.MIN_SEP for q in placed) and np.linalg.norm(p - pl.REST_TIP_XY) >= pl.REST_KEEPOUT
            and all(np.linalg.norm(p - np.asarray(c)) >= pl.CUP_KEEPOUT for c in pl.CUPS_XY.values()))


def draw(rng, box, placed, tries=400):
    for _ in range(tries):
        p = rng.uniform(box[0], box[1])
        if ok_pos(p, placed):
            return p
    return None


def sample_positions(rng, subset, cells):
    for _ in range(200):
        if subset == "familiar":
            a = draw(rng, cf.FAMILIAR["cube"], [])
            b = None if a is None else draw(rng, cf.FAMILIAR["cube"], [a])
            s = None if b is None else draw(rng, cf.FAMILIAR["sharpener"], [a, b])
        else:
            ca, cb = cells if rng.random() < 0.5 else cells[::-1]  # which cell is called A is arbitrary
            a = draw(rng, cf.cell_box(ca), [])
            b = None if a is None else draw(rng, cf.cell_box(cb), [a])
            s = None if b is None else draw(rng, cf.WIDE, [a, b])
        if s is not None:
            yaw = lambda: CUBE_YAW_FIXED  # noqa: E731  cube orientation is not randomised (user spec 2026-12-09)
            sy = math.atan2(s[1], s[0]) + math.pi / 2 + rng.uniform(-1, 1) * pl.SHARPENER_YAW_JITTER
            return [float(a[0]), float(a[1]), yaw()], [float(b[0]), float(b[1]), yaw()], [float(s[0]), float(s[1]), float(sy)]
    return None


def world_samples(name, pose):
    pts, nrm = worker()["samples"][name]
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return pts @ R.T + [x, y, lift(x) + cf.HALF_HEIGHT[name]], nrm @ R.T


def visibility(q_sim, objects):
    """{name: fraction of camera-facing surface samples visible} at arm pose q_sim (lens model v3b, no occlusion)."""
    W = worker()
    state = twin.joint_map.sim_to_real(np.append(q_sim[:5], 2.0))
    c, _ = W["cam"].pose(state)
    out = {}
    for name, pose in objects.items():
        p, n = world_samples(name, pose)
        front = ((c - p) * n).sum(1) > 0
        uv = W["cam"].project(state, p[front])
        ok = np.isfinite(uv).all(1)
        u, v = np.where(ok, uv[:, 0], -1), np.where(ok, uv[:, 1], -1)
        ok &= (u >= MARGIN_PX) & (u <= 479 - MARGIN_PX) & (v >= MARGIN_PX) & (v <= 639 - MARGIN_PX)
        ui, vi = np.clip(np.round(u).astype(int), 0, 479), np.clip(np.round(v).astype(int), 0, 639)
        ok &= ~W["jaw"][vi, ui]
        out[name] = round(float(ok.mean()), 3)
    return out


def plan(group, k, branch_seed):
    W = worker()
    arr, task = cf.EPISODES[k]
    objs = cf.objects_for(group, arr)
    obj, cup = cf.TASKS[task]
    return W["P"].plan(np.random.default_rng(branch_seed), W["q_rest"], obj, objs[obj], cup, pl.CUPS_XY[cup],
                       shared_seed=group["survey_seed"], obj_z=lift(objs[obj][0]) + cf.HALF_HEIGHT[obj])


def build_group(spec):
    """spec: dict(gid, subset, slot, alt, cells, seed_key). Returns a group dict (status ok) or a failure record."""
    t0 = time.time()
    rng = np.random.default_rng(spec["seed_key"])
    reasons = {"layout": 0, "survey_visibility": 0, "branch_infeasible": 0}
    for _ in range(MAX_LAYOUT_TRIES):
        pos = sample_positions(rng, spec["subset"], spec.get("cells"))
        if pos is None:
            reasons["layout"] += 1
            continue
        group = dict(spec, pos_A=pos[0], pos_B=pos[1], sharpener=pos[2])
        objs = cf.objects_for(group, "original")
        # shared survey whose pose sees all three objects (start and end of the hold)
        vis = None
        for _s in range(MAX_SURVEY_TRIES):
            group["survey_seed"] = int(rng.integers(2**31 - 1))
            try:
                p0 = plan(group, 0, int(rng.integers(2**31 - 1)))
            except sc.PlanError:
                try:
                    p0 = plan(group, 2, int(rng.integers(2**31 - 1)))
                except sc.PlanError:
                    continue
            a, b = p0.phases["survey"]
            v0, v1 = visibility(p0.q[a], objs), visibility(p0.q[b], objs)
            if min(v0.values()) >= VIS_FRAC and min(v1.values()) >= VIS_FRAC:
                vis = {"hold_start": v0, "hold_end": v1, "survey_deg": p0.info["survey_deg"], "shared_end": b,
                       "hold_frames": b - a + 1}
                break
        if vis is None:
            reasons["survey_visibility"] += 1
            continue
        seeds, fail = [], False
        for k in range(6):
            got = []
            for _t in range(MAX_BRANCH_TRIES):
                s = int(rng.integers(2**31 - 1))
                try:
                    plan(group, k, s)
                    got.append(s)
                    if len(got) == N_BRANCH:
                        break
                except sc.PlanError:
                    pass
            if not got:
                fail = True
                break
            seeds.append(got)
        if fail:
            reasons["branch_infeasible"] += 1
            continue
        a, b = np.array(group["pos_A"][:2]), np.array(group["pos_B"][:2])
        group.update(status="ok", branch_seeds=seeds, survey_check=vis, appearance=cf.sample_appearance(rng),
                     cube_distance=round(float(np.linalg.norm(a - b)), 4),
                     pair_type=cf.pair_type(spec["cells"][0], spec["cells"][1]) if spec.get("cells") else
                     ("depth" if abs(a[0] - b[0]) > abs(a[1] - b[1]) else "lateral"),
                     rejections_before=reasons, sample_s=round(time.time() - t0, 1))
        return group
    return dict(spec, status="failed", rejections_before=reasons, sample_s=round(time.time() - t0, 1))


def specs(n_f, n_e, alts, heldout=False):
    out = []
    sched = cf.expanded_schedule(n_e)
    code = {"familiar": 2 if heldout else 0, "expanded": 3 if heldout else 1}
    pre = "H-" if heldout else ""
    for subset, n in (("familiar", n_f), ("expanded", n_e)):
        for slot in range(n):
            for alt in range(alts):
                gid = f"{pre}{subset[0].upper()}{slot:02d}{'abcdefgh'[alt]}"
                out.append(dict(gid=gid, subset=subset, slot=f"{pre}{subset[0].upper()}{slot:02d}", alt=alt,
                                cells=list(sched[slot]) if subset == "expanded" else None,
                                seed_key=[MASTER, code[subset], slot, alt]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_familiar", type=int, default=20)
    ap.add_argument("--n_expanded", type=int, default=20)
    ap.add_argument("--alts", type=int, default=4)
    ap.add_argument("--n_heldout", type=int, default=6, help="held-out eval layouts per subset")
    ap.add_argument("--procs", type=int, default=18)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    train, held = specs(args.n_familiar, args.n_expanded, args.alts), specs(args.n_heldout, args.n_heldout, 1, heldout=True)
    t0 = time.time()
    # incremental: every finished group is appended to groups_partial.jsonl (a restart resumes), alternates "a" first
    part = os.path.join(args.out, "groups_partial.jsonl")
    done = {}
    if os.path.exists(part):
        for line in open(part):
            g = json.loads(line)
            done[g["gid"]] = g
    todo = sorted((s for s in train + held if s["gid"] not in done), key=lambda s: (s["alt"], s["gid"]))
    print(f"{len(done)} groups already sampled, {len(todo)} to go, {args.procs} processes", flush=True)
    with Pool(args.procs, maxtasksperchild=8) as p, open(part, "a") as fh:
        for g in p.imap_unordered(build_group, todo, chunksize=1):
            done[g["gid"]] = g
            fh.write(json.dumps(g, default=float) + "\n")
            fh.flush()
            print(f"[{time.strftime('%H:%M:%S')}] {len(done)}/{len(train) + len(held)} {g['gid']} {g['status']} "
                  f"{g['sample_s']} s {g['rejections_before']}", flush=True)
    tr, he = [done[s["gid"]] for s in train], [done[s["gid"]] for s in held]
    W = worker()
    common = {
        "_doc": __doc__,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "twin": {"SO101_JOINTS": "v3", "SO101_ACTUATOR": "v3", "SO101_MAT": "v4", "SO101_OBJECTS": "v2b",
                 "SO101_WRIST_CAMERA": "v3b", "SO101_APPEARANCE": "v2", "replay_reference": "independent/replay_corrected_v6_cove"},
        "cups_nominal_xy": {k: list(v) for k, v in pl.CUPS_XY.items()},
        "rest_pose_real": cf.REST_POSE_REAL, "q_rest_sim": W["q_rest"].tolist(),
        "familiar_band": {k: v.tolist() for k, v in cf.FAMILIAR.items()}, "wide_band": cf.WIDE.tolist(),
        "cells": {c: cf.cell_box(c).tolist() for c in cf.CELLS},
        "constraints": {"min_sep": pl.MIN_SEP, "cup_keepout": pl.CUP_KEEPOUT, "rest_tip_xy": pl.REST_TIP_XY.tolist(),
                        "rest_keepout": pl.REST_KEEPOUT, "cube_yaw_deg": "fixed 0 (not randomised)",
                        "sharpener_yaw_jitter_deg": math.degrees(pl.SHARPENER_YAW_JITTER),
                        "survey_visibility": {"margin_px": MARGIN_PX, "min_visible_fraction": VIS_FRAC}},
        "planner_human_ranges_v3": cf.HUMAN_V3, "appearance_ranges": cf.APPEARANCE_RANGES,
        "episodes": [{"k": k + 1, "arrangement": a, "task_index": t, "target": cf.TASKS[t][0], "cup": cf.TASKS[t][1]}
                     for k, (a, t) in enumerate(cf.EPISODES)],
    }
    json.dump(dict(common, groups=tr), open(os.path.join(args.out, "groups_manifest.json"), "w"), indent=1, default=float)
    json.dump(dict(common, layouts=he, _note="Held-out evaluation layouts: never used for training data."),
              open(os.path.join(args.out, "heldout_eval_layouts.json"), "w"), indent=1, default=float)
    from collections import Counter
    st = Counter((g["subset"], g["status"]) for g in tr)
    print(f"sampled {len(tr)} training groups + {len(he)} held-out in {(time.time() - t0) / 60:.1f} min: {dict(st)}")
    for slot in sorted({g["slot"] for g in tr}):
        gs = [g for g in tr if g["slot"] == slot]
        okk = [g for g in gs if g["status"] == "ok"]
        print(f"  {slot} cells {gs[0]['cells']}: {len(okk)}/{len(gs)} alternates ok"
              + ("" if okk else f"  FAILED {gs[0]['rejections_before']}"))
    print("held-out:", Counter(g["status"] for g in he))


if __name__ == "__main__":
    main()
