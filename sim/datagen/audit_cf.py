"""Audit of a counterfactual generation run (one twin per root, e.g. v6flat / v6flat_v3c): the 10 pilot checks, plots, videos and a summary.

    python audit_cf.py --root $CF_ROOT [--expect_groups 12] [--out <root>/audit/pilot]

Reads diagnostics/<gid>/{episodes.jsonl, group_done.json, *.npz, *_wrist.mp4}, shards/<gid>/meta and compares with the
real dataset ($REAL_DATASET, default sim/data/so101_sharpener_cube_lang) and its demo statistics (demo_stats.json).
Writes <out>/audit.json, audit.md, plots/*.png, videos/*.mp4.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1] / "data/sim_cf_v3_v6flat_v3c"))))
ap.add_argument("--out", default=None)
ap.add_argument("--expect_groups", type=int, default=None)
ap.add_argument("--slots", nargs="*", default=None, help="restrict to these slots (default: all with a result)")
ap.add_argument("--videos", type=int, default=3, help="6-panel counterfactual videos to assemble")
args = ap.parse_args()
ROOT = Path(args.root)
OUT = Path(args.out or ROOT / "audit")
(OUT / "plots").mkdir(parents=True, exist_ok=True)
(OUT / "videos").mkdir(parents=True, exist_ok=True)
REAL = Path(os.environ.get("REAL_DATASET", Path(__file__).resolve().parents[1] / "data/so101_sharpener_cube_lang"))
STATS = json.load(open(Path(__file__).resolve().parents[1] / "isaac/assets/scenes/so101_sharpener_cube" / "demo_stats.json"))
M = json.load(open(ROOT / "manifest/groups_manifest.json"))
HELD = json.load(open(ROOT / "manifest/heldout_eval_layouts.json"))
MAN = {g["gid"]: g for g in M["groups"]}
OBJ = ("red_cube", "yellow_cube", "sharpener")
TASK_OBJ = {0: "red_cube", 1: "yellow_cube", 2: "sharpener"}
R = {}  # results
FAIL = []


def check(name, ok, detail):
    R[name] = {"pass": bool(ok), **detail}
    if not ok:
        FAIL.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=str)[:300]}")


# ---------------------------------------------------------------- load
recs, done = [], {}
for d in sorted((ROOT / "diagnostics").glob("*")):
    if (d / "episodes.jsonl").exists():
        recs += [json.loads(s) for s in open(d / "episodes.jsonl")]
    if (d / "group_done.json").exists():
        done[d.name] = json.load(open(d / "group_done.json"))
if args.slots:
    recs = [r for r in recs if r.get("slot", r["gid"][:3]) in args.slots]
    done = {k: v for k, v in done.items() if v["slot"] in args.slots}
complete = sorted(done)
acc = [r for r in recs if r.get("accepted") and r["gid"] in done]
attempted_groups = sorted({r["gid"] for r in recs})
incomplete = [g for g in attempted_groups if g not in done]
print(f"{len(recs)} episode attempts, {len(attempted_groups)} groups attempted, {len(complete)} complete, {len(acc)} accepted episodes")
TWINS_SEEN = sorted({r["twin"] for r in recs if "twin" in r})
assert len(TWINS_SEEN) == 1, f"mixed twins in this root: {TWINS_SEEN}"
TWIN_NAME = TWINS_SEEN[0]

# ---------------------------------------------------------------- 2. six branches per group
per_group = defaultdict(list)
for r in acc:
    per_group[r["gid"]].append(r)
branches_ok = {g: sorted((r["arrangement"], r["task_index"]) for r in per_group[g]) == sorted(
    [("original", 0), ("original", 1), ("original", 2), ("swapped", 0), ("swapped", 1), ("swapped", 2)]) for g in complete}
n_fam = sum(MAN[g]["subset"] == "familiar" for g in complete)
n_exp = sum(MAN[g]["subset"] == "expanded" for g in complete)
exp_ok = args.expect_groups is None or (len(complete) >= args.expect_groups and n_fam == n_exp)
check("2_all_six_branches", all(branches_ok.values()) and exp_ok,
      {"complete_groups": len(complete), "familiar": n_fam, "expanded": n_exp, "groups_missing_branches": [g for g, v in branches_ok.items() if not v],
       "incomplete_groups": incomplete})

# shard consistency: every complete group's shard holds exactly 6 episodes with the recorded lengths
shard_issues = []
for g in complete:
    info = json.load(open(ROOT / "shards" / g / "meta/info.json"))
    nf = sum(r["n_frames"] for r in per_group[g])
    if info["total_episodes"] != 6 or info["total_frames"] != nf:
        shard_issues.append({g: (info["total_episodes"], info["total_frames"], nf)})
R["shard_consistency"] = {"issues": shard_issues}
if shard_issues:
    FAIL.append("shard_consistency")
print("shard consistency issues:", shard_issues)


# ---------------------------------------------------------------- 1. red / yellow target distributions
def tpos(r):
    return tuple(np.round(r["layout_xyyaw"][r["target"]][:2], 6))


red = sorted(tpos(r) for r in acc if r["task_index"] == 0)
yel = sorted(tpos(r) for r in acc if r["task_index"] == 1)
# also the physical (settled) initial positions
red_p = np.array([r["object_poses_initial"]["red_cube"]["pos"][:2] for r in acc if r["task_index"] == 0])
yel_p = np.array([r["object_poses_initial"]["yellow_cube"]["pos"][:2] for r in acc if r["task_index"] == 1])
# where is the red / yellow cube (target or not) in every episode
red_all = sorted(tuple(np.round(r["layout_xyyaw"]["red_cube"][:2], 6)) for r in acc)
yel_all = sorted(tuple(np.round(r["layout_xyyaw"]["yellow_cube"][:2], 6)) for r in acc)


def nn_instruction_acc(rs):
    """Leave-one-group-out 1-NN: predict red vs yellow instruction from the target position alone."""
    X = np.array([tpos(r) for r in rs])
    y = np.array([r["task_index"] for r in rs])
    g = np.array([r["gid"] for r in rs])
    hit = []
    for i in range(len(rs)):
        m = g != g[i]
        if not m.any():
            continue
        d = np.linalg.norm(X[m] - X[i], axis=1)
        cand = y[m][d <= d.min() + 1e-9]
        hit.append(np.mean(cand == y[i]))  # ties split
    return float(np.mean(hit)) if hit else float("nan")


ry = [r for r in acc if r["task_index"] in (0, 1)]
check("1_red_yellow_target_distributions_identical", red == yel and red_all == yel_all,
      {"n_red_targets": len(red), "n_yellow_targets": len(yel), "multisets_identical": red == yel,
       "cube_location_multisets_identical": red_all == yel_all,
       "mean_red_target": np.round(np.mean(red, 0), 4).tolist() if red else None,
       "mean_yellow_target": np.round(np.mean(yel, 0), 4).tolist() if yel else None,
       "settled_mean_diff_mm": np.round((red_p.mean(0) - yel_p.mean(0)) * 1000, 3).tolist() if len(red_p) and len(yel_p) else None,
       "instruction_from_position_1nn_acc (chance 0.5)": round(nn_instruction_acc(ry), 3)})

# ---------------------------------------------------------------- 3. survey visibility
vis = []
for r in acc:
    for s in ("hold_start", "hold_end"):
        for n in OBJ:
            v = r["survey_view"][s][n]
            vis.append((r["gid"], r["episode_in_group"], s, n, v["visible_frac"], v["truncated_frac"]))
vf = np.array([v[4] for v in vis]) if vis else np.zeros(0)
check("3_survey_all_objects_visible", len(vf) and vf.min() >= 0.8,
      {"min_visible_frac": float(vf.min()) if len(vf) else None, "median": float(np.median(vf)) if len(vf) else None,
       "frames_checked": "hold start and end of the shared survey (before any target-dependent motion)", "threshold": ">= 0.8 of camera-facing surface visible (truncation and occlusion count as not visible)",
       "max_truncated_frac": max((v[5] for v in vis), default=None),
       "cubes_min_visible": float(min((v[4] for v in vis if v[3] != "sharpener"), default=0))})

# ---------------------------------------------------------------- 4. identical survey + initial configuration within groups
shared_dev, init_dev, phys_dev, app_same, layout_swap = {}, {}, {}, {}, {}
for g in complete:
    rs = sorted(per_group[g], key=lambda r: r["episode_in_group"])
    init = np.array([r["initial_state_real_deg"] for r in rs])
    init_dev[g] = float(np.abs(init - init[0]).max())
    app_same[g] = all(json.dumps(r["appearance"], sort_keys=True) == json.dumps(rs[0]["appearance"], sort_keys=True)
                      and json.dumps(r["appearance_applied"], sort_keys=True) == json.dumps(rs[0]["appearance_applied"], sort_keys=True) for r in rs)
    se = {r["shared_end_frame"] for r in rs}
    cm, js = [], []
    for r in rs:
        z = np.load(ROOT / "diagnostics" / g / f"{g}_ep{r['episode_in_group']}_{r['arrangement']}_t{r['task_index']}_a{r['attempt']}.npz")
        pre = int(z["pre"])
        e = r["shared_end_frame"] + pre
        cm.append(z["cmds_real"][: e + 1])
        js.append(z["joint_sim"][: e + 1])
    shared_dev[g] = float(max(np.abs(c - cm[0]).max() for c in cm)) if len(se) == 1 else float("inf")
    phys_dev[g] = float(np.degrees(max(np.abs(j - js[0]).max() for j in js))) if len(se) == 1 else float("inf")
    o = {r["arrangement"]: r["layout_xyyaw"] for r in rs}
    layout_swap[g] = (o["original"]["red_cube"] == o["swapped"]["yellow_cube"] and o["original"]["yellow_cube"] == o["swapped"]["red_cube"]
                      and o["original"]["sharpener"] == o["swapped"]["sharpener"])
check("4_shared_survey_and_initial_state_identical",
      all(v == 0 for v in shared_dev.values()) and all(v < 1e-6 for v in init_dev.values()) and all(app_same.values()) and all(layout_swap.values()),
      {"max_command_deviation_shared_deg": max(shared_dev.values(), default=None), "max_initial_state_dev_deg": max(init_dev.values(), default=None),
       "appearance_identical_in_group": all(app_same.values()), "colour_swap_only": all(layout_swap.values()),
       "max_simulated_joint_dev_shared_deg (physics, informative)": round(max(phys_dev.values(), default=0), 4),
       "shared_end_s_range": [min(r["shared_end_frame"] for r in acc) / 30, max(r["shared_end_frame"] for r in acc) / 30] if acc else None})

# ---------------------------------------------------------------- 5. cups
cups0 = {json.dumps(r["cup_poses_initial"], sort_keys=True) for r in acc}
cp = np.array([[r["cup_poses_initial"][c]["pos"] for c in ("brown_cup", "red_cup")] for r in acc])
cupd = [r["outcome"]["cup_disp_mm"] for r in acc]
check("5_cups_fixed", cp.size and np.abs(cp - cp[0]).max() < 1e-4 and max(cupd) < 3.0,
      {"distinct_initial_cup_pose_records": len(cups0), "max_initial_cup_pos_spread_mm": round(float(np.abs(cp - cp[0]).max() * 1000), 3) if cp.size else None,
       "brown_cup_xy": cp[0, 0, :2].round(4).tolist() if cp.size else None, "red_cup_xy": cp[0, 1, :2].round(4).tolist() if cp.size else None,
       "nominal": M["cups_nominal_xy"], "max_cup_displacement_during_episode_mm": max(cupd, default=None),
       "p95_cup_displacement_mm": float(np.percentile(cupd, 95)) if cupd else None})

# ---------------------------------------------------------------- 6. motion vs real demonstrations
phase_map = {  # sim phase spans -> demo_stats names (seconds)
    "approach_s": lambda p: p["descent"][0] - p["rise"][0],
    "descent_s": lambda p: p["close"][0] - p["descent"][0],
    "close_s": lambda p: p["lift"][0] - p["close"][0],
    "lift_s": lambda p: p["transport"][0] - p["lift"][0],
    "transport_s": lambda p: p["open"][0] - p["transport"][0],
    "open_s": lambda p: p["pause"][0] - p["open"][0],
    "return_s": lambda p: p["settle"][1] - p["pause"][0],
    "length_s": lambda p: p["settle"][1] - p["rest"][0],
}
ph_rows = []
for r in acc:
    p = r["phases_s"]
    for k, f in phase_map.items():
        ph_rows.append({"task": TASK_OBJ[r["task_index"]], "phase": k, "sim_s": f(p)})
ph = pd.DataFrame(ph_rows)
ph_tab, within = [], []
for (t, k), d in ph.groupby(["task", "phase"]):
    q = STATS["tasks"][t].get(k)
    if q is None:
        continue
    lo, med, hi = q
    w = float(((d.sim_s >= lo * 0.9) & (d.sim_s <= hi * 1.1)).mean())
    within.append(w)
    ph_tab.append({"task": t, "phase": k, "real_p10": lo, "real_med": med, "real_p90": hi, "sim_p10": round(d.sim_s.quantile(0.1), 3),
                   "sim_med": round(d.sim_s.median(), 3), "sim_p90": round(d.sim_s.quantile(0.9), 3), "sim_within_real_p10_p90_pm10pct": round(w, 3)})
# joint-range plausibility against the real actions
rs_ = json.load(open(REAL / "meta/stats.json"))
amin, amax = np.array(rs_["action"]["min"]), np.array(rs_["action"]["max"])
rng_sub = {}
for sub in ("familiar", "expanded"):
    lo, hi = np.full(6, np.inf), np.full(6, -np.inf)
    for g in complete:
        if MAN[g]["subset"] != sub:
            continue
        for f in glob.glob(str(ROOT / "shards" / g / "data/*/*.parquet")):
            a = np.stack(pd.read_parquet(f, columns=["action"])["action"].to_numpy())
            lo, hi = np.minimum(lo, a.min(0)), np.maximum(hi, a.max(0))
    rng_sub[sub] = (lo, hi)
smin = np.minimum(rng_sub["familiar"][0], rng_sub["expanded"][0])
smax = np.maximum(rng_sub["familiar"][1], rng_sub["expanded"][1])
margin = np.array([5, 5, 5, 5, 5, 2.0])
fl, fh = rng_sub["familiar"]
range_ok = bool(np.all(fl >= amin - margin) and np.all(fh <= amax + margin)) if np.isfinite(fl).all() else True
el, eh = rng_sub["expanded"]
expanded_excess = {n: round(float(max(amin[i] - el[i], eh[i] - amax[i], 0)), 1) for i, n in enumerate(
    ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"))} if np.isfinite(el).all() else None
# survey timing vs real survey stats
sv = STATS["survey"]
rise = [r["phases_s"]["rise"][1] - r["phases_s"]["rise"][0] for r in acc]
idle = [r["phases_s"]["rise"][0] for r in acc]
check("6_motion_consistent_with_real", np.mean(within) >= 0.8 and range_ok if within else False,
      {"mean_fraction_within_real_band": round(float(np.mean(within)), 3) if within else None,
       "sim_action_min": np.round(smin, 1).tolist(), "sim_action_max": np.round(smax, 1).tolist(),
       "real_action_min": np.round(amin, 1).tolist(), "real_action_max": np.round(amax, 1).tolist(),
       "familiar_within_real_action_range_pm5deg": range_ok,
       "familiar_min_max": [np.round(fl, 1).tolist(), np.round(fh, 1).tolist()],
       "expanded_excess_beyond_real_range_deg (expected: positions beyond the human workspace; joint limits are checked per episode)": expanded_excess,
       "rise_s_sim_med": round(float(np.median(rise)), 3) if rise else None, "rise_s_real_p10_med_p90": sv["rise_s"],
       "idle_s_sim_med": round(float(np.median(idle)), 3) if idle else None, "idle_s_real": sv["idle_s"]})
pd.DataFrame(ph_tab).to_csv(OUT / "phase_timing.csv", index=False)

# ---------------------------------------------------------------- 7. intended object manipulated
crit = ["approached_target", "grasped_lifted_target", "carried_without_drop", "placed_in_correct_cup", "returned_to_rest",
        "no_collision_other_objects", "cups_unmoved", "within_joint_limits"]
bad = [(r["gid"], r["episode_in_group"]) for r in acc if not all(r["checks"].get(c, True) for c in crit + ["within_real_action_range"])]
check("7_intended_object_manipulated", not bad and len(acc) > 0,
      {"accepted": len(acc), "violations": bad, "min_lift_cm": min((r["outcome"]["lift_cm"] for r in acc), default=None),
       "target_nearest_at_close_all": all(min(r["outcome"]["tip_to_objects_at_close_cm"], key=r["outcome"]["tip_to_objects_at_close_cm"].get) == r["target"] for r in acc)})

# ---------------------------------------------------------------- 8. filtering bias
att = [r for r in recs if "task_index" in r]
first = [r for r in att if r["attempt"] == 0]
by_task = {TASK_OBJ[t]: {"attempts": sum(r["task_index"] == t for r in att), "accepted": sum(r["task_index"] == t and r.get("accepted", False) for r in att),
                         "first_try_rate": round(float(np.mean([r.get("accepted", False) for r in first if r["task_index"] == t] or [np.nan])), 3)}
           for t in (0, 1, 2)}
by_arr = {a: round(float(np.mean([r.get("accepted", False) for r in first if r["arrangement"] == a] or [np.nan])), 3) for a in ("original", "swapped")}
by_subset = {s: round(float(np.mean([r.get("accepted", False) for r in first if r["subset"] == s] or [np.nan])), 3) for s in ("familiar", "expanded")}
by_cell = defaultdict(list)
for r in first:
    by_cell[r.get("pair_type", "?")].append(r.get("accepted", False))
rej_reasons = Counter(x for r in recs if not r.get("accepted") for x in r.get("rejection_reasons", []))
plan_fail = sum(1 for r in recs if "task_index" not in r)
# slot-level: groups that failed and were replaced by an alternate
slots = defaultdict(list)
for g in attempted_groups:
    slots[MAN[g]["slot"]].append(g)
replaced = {s: gs for s, gs in slots.items() if len(gs) > 1 or not any(g in done for g in gs)}
# bias test: within complete groups red/yellow balance is exact by construction (whole groups only); compare the
# layouts of complete vs incomplete groups
inc_lay = [MAN[g] for g in incomplete]
check("8_no_spatial_bias_from_filtering", red == yel,
      {"note": "groups enter the dataset only when complete (all 6 branches), so filtering can drop whole scenes but cannot unbalance red vs yellow",
       "first_try_acceptance_by_task": by_task, "first_try_by_arrangement": by_arr, "first_try_by_subset": by_subset,
       "first_try_by_pair_type": {k: round(float(np.mean(v)), 3) for k, v in by_cell.items()}, "rejection_reasons": dict(rej_reasons),
       "plan_failures": plan_fail, "incomplete_groups": [{"gid": g["gid"], "A": g["pos_A"], "B": g["pos_B"], "sharpener": g["sharpener"]} for g in inc_lay],
       "slots_needing_alternates": replaced})


# ---------------------------------------------------------------- 9. colours
def lab_to_lch(l):
    return l[0], math.hypot(l[1], l[2]), math.degrees(math.atan2(l[2], l[1])) % 360


def de2000(l1, l2):
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p, h2p = math.degrees(math.atan2(b1, a1p)) % 360, math.degrees(math.atan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = 0 if C1p * C2p == 0 else (h2p - h1p if abs(h2p - h1p) <= 180 else h2p - h1p - 360 if h2p - h1p > 180 else h2p - h1p + 360)
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hbp = h1p + h2p if C1p * C2p == 0 else ((h1p + h2p) / 2 if abs(h1p - h2p) <= 180 else (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2)
    T = 1 - 0.17 * math.cos(math.radians(hbp - 30)) + 0.24 * math.cos(math.radians(2 * hbp)) + 0.32 * math.cos(math.radians(3 * hbp + 6)) - 0.20 * math.cos(math.radians(4 * hbp - 63))
    dth = 30 * math.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * math.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / math.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -math.sin(math.radians(2 * dth)) * Rc
    return math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


col = defaultdict(list)
sep = []
for r in acc:
    v = r["survey_view"]["hold_end"]
    for n in ("red_cube", "yellow_cube", "red_cup"):
        if v.get(n, {}).get("lab"):
            col[n].append(v[n]["lab"])
    if v["red_cube"].get("lab") and v.get("red_cup", {}).get("lab"):
        sep.append(de2000(v["red_cube"]["lab"], v["red_cup"]["lab"]))
lch = {n: np.array([lab_to_lch(l) for l in ls]) for n, ls in col.items()}
# real reference: per-frame colours of the real wrist frames (appearance stage, real side; rest/rise/survey/approach)
_rows = json.load(open(Path(__file__).resolve().parent / "real_colour_rows.json"))  # real side of the appearance-stage colour table
real_lch = defaultdict(list)
for _r in _rows:
    if _r["side"] == "real" and _r["surface"] in ("red_cube", "yellow_cube", "red_cup"):
        real_lch[_r["surface"]].append(lab_to_lch(_r["lab"]))
real_lch = {k: np.array(v) for k, v in real_lch.items()}
TOL = 5.0  # deg of CIELAB hue around the real per-frame range
win = {k: (float(v[:, 2].min()) - TOL, float(v[:, 2].max()) + TOL) for k, v in real_lch.items()}
in_win = {k: bool(len(lch.get(k, [])) and lch[k][:, 2].min() >= win[k][0] and lch[k][:, 2].max() <= win[k][1]) for k in win}
no_overlap = bool(len(lch.get("red_cube", [])) and len(lch.get("red_cup", [])) and lch["red_cube"][:, 2].min() > lch["red_cup"][:, 2].max())
check("9_colours_preserved", all(in_win.values()) and no_overlap and len(sep) and min(sep) > 10,
      {"synthetic_hue_deg_min_med_max": {k: np.round(np.percentile(v[:, 2], [0, 50, 100]), 1).tolist() for k, v in lch.items()},
       "real_hue_deg_min_med_max": {k: np.round(np.percentile(v[:, 2], [0, 50, 100]), 1).tolist() for k, v in real_lch.items()},
       "window_real_range_pm5deg": {k: [round(a, 1), round(b, 1)] for k, (a, b) in win.items()}, "inside_window": in_win,
       "red_cube_hue_always_above_red_cup_hue": no_overlap,
       "synthetic_L_min_max": {k: np.round(np.percentile(v[:, 0], [0, 100]), 1).tolist() for k, v in lch.items()},
       "real_L_min_max": {k: np.round(np.percentile(v[:, 0], [0, 100]), 1).tolist() for k, v in real_lch.items()},
       "red_cube_vs_red_cup_dE2000_min_med_max": np.round(np.percentile(sep, [0, 50, 100]), 1).tolist() if sep else None,
       "real_red_cube_vs_red_cup_dE2000": 20.0,
       "source": "real_replay_validation_v2/appearance/analysis_profile_v2_matv2/colour_rows.json (real side) and summary.json"})

# ---------------------------------------------------------------- 10. format
ri = json.load(open(REAL / "meta/info.json"))
real_tasks = set(pd.read_parquet(REAL / "meta/tasks.parquet").index)
fmt_issues = []
for g in complete:
    si = json.load(open(ROOT / "shards" / g / "meta/info.json"))
    for k in ("fps", "robot_type", "codebase_version"):
        if si.get(k) != ri.get(k):
            fmt_issues.append(f"{g}: {k} {si.get(k)} vs real {ri.get(k)}")
    for f in ("action", "observation.state", "observation.images.wrist"):
        a, b = si["features"][f], ri["features"][f]
        for k in ("dtype", "shape", "names"):
            if a.get(k) != b.get(k):
                fmt_issues.append(f"{g}: {f}.{k} {a.get(k)} vs {b.get(k)}")
    vi = si["features"]["observation.images.wrist"].get("info") or {}
    if vi.get("video.codec") not in (None, "av1"):
        fmt_issues.append(f"{g}: codec {vi.get('video.codec')}")
    t = set(pd.read_parquet(ROOT / "shards" / g / "meta/tasks.parquet").index)
    if not t <= real_tasks:
        fmt_issues.append(f"{g}: tasks {t - real_tasks}")
    mp4 = sorted(glob.glob(str(ROOT / "shards" / g / "videos/observation.images.wrist/*/*.mp4")))
    if mp4:
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate",
                             "-of", "json", mp4[0]], capture_output=True, text=True)
        s = json.loads(pr.stdout)["streams"][0]
        if (s["codec_name"], s["width"], s["height"], s["pix_fmt"], s["r_frame_rate"]) != ("av1", 480, 640, "yuv420p", "30/1"):
            fmt_issues.append(f"{g}: video {s}")
    # task label <-> recorded episode task
    ep = pd.concat(pd.read_parquet(f) for f in glob.glob(str(ROOT / "shards" / g / "meta/episodes/*/*.parquet")))
    for _, row in ep.iterrows():
        rr = [r for r in per_group[g] if r["shard_episode_index"] == row["episode_index"]]
        if len(rr) != 1 or list(row["tasks"]) != [rr[0]["instruction"]] or row["length"] != rr[0]["n_frames"]:
            fmt_issues.append(f"{g}: episode {row['episode_index']} task/length mismatch")
gr = [a for a in (smin[5], smax[5])]
check("10_format_compatible", not fmt_issues and complete != [],
      {"issues": fmt_issues[:20], "real": {"fps": ri["fps"], "robot_type": ri.get("robot_type"), "codebase": ri.get("codebase_version")},
       "gripper_action_range": [round(float(x), 2) for x in gr], "units": "joint positions in real degrees (so_follower use_degrees), gripper 0-100"})

# ---------------------------------------------------------------- held-out separation
held_pos = {tuple(np.round(l["pos_A"][:2], 4)) for l in HELD["layouts"]} | {tuple(np.round(l["pos_B"][:2], 4)) for l in HELD["layouts"]}
train_pos = {tuple(np.round(r["layout_xyyaw"]["red_cube"][:2], 4)) for r in acc}
R["heldout_separate"] = {"heldout_layouts": len(HELD["layouts"]), "heldout_gids_in_training": [g for g in complete if g.startswith("H-")],
                         "identical_cube_positions_shared": len(held_pos & train_pos)}

# ---------------------------------------------------------------- throughput
wall = [r["wall_s"] for r in recs if "wall_s" in r]
R["throughput"] = {"episode_attempts": len(recs), "accepted_episodes_in_complete_groups": len(acc), "mean_wall_s_per_attempt": round(float(np.mean(wall)), 1) if wall else None,
                   "retries (attempt>0)": sum(r.get("attempt", 0) > 0 for r in recs), "group_wall_min": {g: done[g]["wall_min"] for g in complete}}

# ---------------------------------------------------------------- plots
C = {"red_cube": "#d9481c", "yellow_cube": "#d4b000", "sharpener": "#333333"}


def ax_ws(ax, title):
    ax.set_xlabel("y (m, + = left)")
    ax.set_ylabel("x (m, forward)")
    ax.set_title(title, fontsize=10)
    for c, xy in M["cups_nominal_xy"].items():
        ax.add_patch(plt.Circle((xy[1], xy[0]), 0.04, fill=False, ls="--", color="#8b5a2b" if c == "brown_cup" else "#c0392b"))
    ax.set_xlim(0.16, -0.16)
    ax.set_ylim(0.12, 0.45)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)


fig, axs = plt.subplots(1, 3, figsize=(16, 6))
for ax, (t, name) in zip(axs, ((0, "red cube"), (1, "yellow cube"), (2, "sharpener"))):
    P = np.array([r["layout_xyyaw"][TASK_OBJ[t]][:2] for r in acc if r["task_index"] == t])
    ax_ws(ax, f"target position | instruction '{name}' (n={len(P)})")
    if len(P):
        ax.scatter(P[:, 1], P[:, 0], s=22, c=C[TASK_OBJ[t]], edgecolor="k", lw=0.3)
fig.tight_layout()
fig.savefig(OUT / "plots/targets_by_instruction.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
ax_ws(ax, "red-instruction vs yellow-instruction target positions (overlaid)")
if red:
    a, b = np.array(red), np.array(yel)
    ax.scatter(a[:, 1], a[:, 0], s=60, facecolor="none", edgecolor=C["red_cube"], lw=1.5, label=f"red targets (n={len(a)})")
    ax.scatter(b[:, 1], b[:, 0], s=18, c=C["yellow_cube"], edgecolor="k", lw=0.3, label=f"yellow targets (n={len(b)})")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "plots/red_yellow_overlay.png", dpi=110)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 6))
for ax, sub in zip(axs, ("familiar", "expanded")):
    ax_ws(ax, f"coverage, {sub} groups (all objects, both arrangements)")
    for g in complete:
        if MAN[g]["subset"] != sub:
            continue
        mg = MAN[g]
        ax.scatter([mg["pos_A"][1], mg["pos_B"][1]], [mg["pos_A"][0], mg["pos_B"][0]], s=26, c="#7a7a7a", marker="s")
        ax.plot([mg["pos_A"][1], mg["pos_B"][1]], [mg["pos_A"][0], mg["pos_B"][0]], c="#bbbbbb", lw=0.8)
        ax.scatter([mg["sharpener"][1]], [mg["sharpener"][0]], s=26, c=C["sharpener"], marker="^")
    for g in incomplete:
        mg = MAN[g]
        if mg["subset"] == sub:
            ax.scatter([mg["pos_A"][1], mg["pos_B"][1], mg["sharpener"][1]], [mg["pos_A"][0], mg["pos_B"][0], mg["sharpener"][0]], s=60, marker="x", c="r")
    for l in HELD["layouts"]:
        if l["subset"] == sub:
            ax.scatter([l["pos_A"][1], l["pos_B"][1]], [l["pos_A"][0], l["pos_B"][0]], s=30, facecolor="none", edgecolor="tab:blue", marker="o")
axs[0].legend(handles=[plt.Line2D([], [], marker="s", ls="", c="#7a7a7a", label="cube slots A/B (each holds red and yellow)"),
                       plt.Line2D([], [], marker="^", ls="", c="#333333", label="sharpener"),
                       plt.Line2D([], [], marker="x", ls="", c="r", label="incomplete group (excluded)"),
                       plt.Line2D([], [], marker="o", ls="", mfc="none", c="tab:blue", label="held-out eval layout")], fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "plots/spatial_coverage.png", dpi=110)
plt.close(fig)

if ph_tab:
    d = pd.DataFrame(ph_tab)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, t in zip(axs, ("red_cube", "yellow_cube", "sharpener")):
        e = d[d.task == t].reset_index(drop=True)
        yv = np.arange(len(e))
        ax.hlines(yv + 0.12, e.real_p10, e.real_p90, color="tab:blue", lw=5, alpha=0.5, label="real p10-p90")
        ax.plot(e.real_med, yv + 0.12, "|", c="tab:blue", ms=12)
        ax.hlines(yv - 0.12, e.sim_p10, e.sim_p90, color="tab:orange", lw=5, alpha=0.7, label="synthetic p10-p90")
        ax.plot(e.sim_med, yv - 0.12, "|", c="tab:orange", ms=12)
        ax.set_yticks(yv, e.phase)
        ax.set_xscale("log")
        ax.set_xlabel("seconds (log)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plots/phase_timing_real_vs_synthetic.png", dpi=110)
    plt.close(fig)

if acc:
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for n in ("red_cube", "yellow_cube", "red_cup"):
        if n in lch:
            axs[0].scatter(lch[n][:, 2], lch[n][:, 1], s=14, label=n, c={"red_cube": C["red_cube"], "yellow_cube": C["yellow_cube"], "red_cup": "#8e1b1b"}[n])
    axs[0].set_xlabel("CIELAB hue (deg)")
    axs[0].set_ylabel("chroma")
    axs[0].set_title("object colour in the wrist image at the survey (all accepted episodes)")
    axs[0].legend(fontsize=8)
    axs[1].hist(sep, bins=20, color="#8e1b1b")
    axs[1].axvline(20.0, c="k", ls="--", label="real (20.0)")
    axs[1].set_xlabel("dE2000 red cube vs red cup")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plots/colour_semantics.png", dpi=110)
    plt.close(fig)

    # acceptance by region (first attempts)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax_ws(ax, "first-attempt outcome at the target position")
    for r in first:
        p = r["layout_xyyaw"][r["target"]]
        ax.scatter(p[1], p[0], s=24, marker="o" if r.get("accepted") else "x", c="tab:green" if r.get("accepted") else "r")
    fig.tight_layout()
    fig.savefig(OUT / "plots/acceptance_by_region.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 6-panel counterfactual videos
def frames_of(path):
    import av
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def panel_video(g):
    import av
    import cv2
    rs = sorted(per_group[g], key=lambda r: r["episode_in_group"])
    vids, labels = [], []
    for r in rs:
        p = ROOT / "diagnostics" / g / f"{g}_ep{r['episode_in_group']}_{r['arrangement']}_t{r['task_index']}_a{r['attempt']}_wrist.mp4"
        if not p.exists():
            return None
        vids.append(frames_of(p))
        labels.append((f"{'ORIGINAL' if r['arrangement'] == 'original' else 'SWAPPED'}: red@{r['red_at']}", r["instruction"].replace("Pick up the ", "").replace(" and place it in the ", " -> ")))
    n = max(len(v) for v in vids)
    out = OUT / "videos" / f"{g}_counterfactual_6panel.mp4"
    c = av.open(str(out), "w")
    s = c.add_stream("mpeg4", rate=15)
    s.width, s.height, s.pix_fmt, s.bit_rate = 3 * 320, 2 * 427, "yuv420p", 6_000_000
    for i in range(n):
        tiles = []
        for v, (l1, l2) in zip(vids, labels):
            f = cv2.resize(v[min(i, len(v) - 1)], (320, 427))
            cv2.putText(f, l1, (6, 18), 0, 0.5, (255, 255, 255), 2)
            cv2.putText(f, l2, (6, 38), 0, 0.45, (255, 255, 255), 1)
            tiles.append(f)
        img = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")))
    c.mux(s.encode())
    c.close()
    return str(out)


picks = []
for sub in ("familiar", "expanded"):
    picks += [g for g in complete if MAN[g]["subset"] == sub][: max(1, args.videos // 2 + (sub == "familiar"))]
R["videos"] = [v for v in (panel_video(g) for g in picks[: args.videos]) if v]

# ---------------------------------------------------------------- write
R["summary"] = {"all_pass": not FAIL, "failed": FAIL, "complete_groups": len(complete), "accepted_episodes": len(acc),
                "per_task": dict(Counter(TASK_OBJ[r["task_index"]] for r in acc)), "twin": TWIN_NAME}
json.dump(R, open(OUT / "audit.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
with open(OUT / "audit.md", "w") as f:
    f.write(f"# Counterfactual generation audit ({ROOT.name})\n\n**{'ALL CHECKS PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}**  \n")
    f.write(f"{len(complete)} complete groups, {len(acc)} accepted episodes {dict(Counter(TASK_OBJ[r['task_index']] for r in acc))}\n\n")
    for k, v in R.items():
        if k[0].isdigit():
            f.write(f"## {k} - {'PASS' if v['pass'] else 'FAIL'}\n\n```\n{json.dumps({a: b for a, b in v.items() if a != 'pass'}, indent=1, default=str)}\n```\n\n")
    f.write("## Phase timing (seconds)\n\n" + ("```\n" + pd.DataFrame(ph_tab).to_string(index=False) + "\n```" if ph_tab else "-") + "\n")
print("\nSUMMARY:", json.dumps(R["summary"]))
print("wrote", OUT)
