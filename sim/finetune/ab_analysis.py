"""A/B analysis of closed-loop runs on the held-out counterfactual layouts (finetune/build_heldout_eval_manifest.py).

    python finetune/ab_analysis.py --runs A=<run dir> B=<run dir> [C=...] --out <dir>

Runs validation/metrics.py on every run that has no episode_results.csv yet, then, per policy:
- colour-conditioned target selection: correct_selection on the cube instructions (red / yellow), overall and by
  arrangement;
- paired colour-swap correctness: per (layout, cube instruction), the policy selects the instructed cube in BOTH the
  original and the swapped arrangement (the cubes trade positions, everything else is identical, same noise seed);
- position-shortcut signature: per (layout, cube instruction), the selected POSITION (A or B) is the same in both
  arrangements, i.e. the policy follows position rather than colour (1 = pure position, 0 = always follows colour);
- grasp success (target grasped), placement success (twin success term), wrong picks; per task;
- spatial generalisation: every rate split by familiar vs expanded layouts;
- policy B vs A on the same 72 episodes: discordant pairs and an exact two-sided McNemar p-value.
Wilson 95% intervals throughout. With 12 layouts the intervals are wide: read differences with them.
"""
import os
import argparse
import csv
import json
import subprocess
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAN = Path(os.environ.get("EVAL_ROOT", Path(__file__).resolve().parents[1] / "data/ab_cf_v6flat_v3c")) / "heldout_eval_manifest.json"


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0.0), 3), round(min(c + h, 1.0), 3)]


def rate(xs):
    xs = [bool(x) for x in xs]
    return {"k": sum(xs), "n": len(xs), "rate": round(sum(xs) / len(xs), 3) if xs else None, "ci95": wilson(sum(xs), len(xs))}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n), 4)


def load(run):
    run = Path(run)
    if not (run / "episode_results.csv").exists():
        subprocess.run([sys.executable, str(HERE.parent / "validation/metrics.py"), "--run", str(run), "--manifest", str(MAN)],
                       check=True, stdout=subprocess.DEVNULL)
    man = {e["id"]: e for e in json.load(open(MAN))["episodes"]}
    rows = {}
    for r in csv.DictReader(open(run / "episode_results.csv")):
        e = man[r["id"]]
        r.update({k: e[k] for k in ("gid", "subset", "arrangement", "red_at")})
        for k in ("correct_selection", "grasped", "placed", "end_to_end", "wrong_pick", "reached", "lifted"):
            r[k] = r[k] == "True"
        r["task_index"] = int(r["task_index"])
        # which position (A/B) the selected cube was at
        sel = r["selected"]
        r["selected_pos"] = None
        if sel in ("red_cube", "yellow_cube"):
            r["selected_pos"] = r["red_at"] if sel == "red_cube" else ("B" if r["red_at"] == "A" else "A")
        rows[r["id"]] = r
    return rows


def summarise(rows):
    R = list(rows.values())
    out = {"n_episodes": len(R)}
    for subset in ("all", "familiar", "expanded"):
        S = [r for r in R if subset == "all" or r["subset"] == subset]
        cube = [r for r in S if r["task_index"] in (0, 1)]
        pairs, swap_ok, same_pos = {}, [], []
        for r in cube:
            pairs.setdefault((r["gid"], r["task_index"]), {})[r["arrangement"]] = r
        for (g, t), p in sorted(pairs.items()):
            if len(p) == 2:
                swap_ok.append(p["original"]["correct_selection"] and p["swapped"]["correct_selection"])
                if p["original"]["selected_pos"] and p["swapped"]["selected_pos"]:
                    same_pos.append(p["original"]["selected_pos"] == p["swapped"]["selected_pos"])
        out[subset] = {
            "colour_target_selection": rate([r["correct_selection"] for r in cube]),
            "colour_target_selection_by_arrangement": {a: rate([r["correct_selection"] for r in cube if r["arrangement"] == a])
                                                       for a in ("original", "swapped")},
            "colour_target_selection_by_instruction": {n: rate([r["correct_selection"] for r in cube if r["task_index"] == t])
                                                       for t, n in ((0, "red"), (1, "yellow"))},
            "paired_colour_swap_correct": rate(swap_ok),
            "position_shortcut_same_position_across_swap": rate(same_pos),
            "grasp_success": {n: rate([r["grasped"] for r in S if r["task_index"] == t]) for t, n in ((0, "red"), (1, "yellow"), (2, "sharpener"))}
                             | {"all": rate([r["grasped"] for r in S])},
            "placement_success": {n: rate([r["placed"] for r in S if r["task_index"] == t]) for t, n in ((0, "red"), (1, "yellow"), (2, "sharpener"))}
                                 | {"all": rate([r["placed"] for r in S])},
            "sharpener_selection": rate([r["correct_selection"] for r in S if r["task_index"] == 2]),
            "wrong_pick": rate([r["wrong_pick"] for r in S]),
        }
    return out


def compare(a, b):
    ids = sorted(set(a) & set(b))
    out = {"n_common_episodes": len(ids)}
    for k in ("correct_selection", "grasped", "placed"):
        bb = sum(1 for i in ids if b[i][k] and not a[i][k])   # B right, A wrong
        cc = sum(1 for i in ids if a[i][k] and not b[i][k])   # A right, B wrong
        out[k] = {"B_only": bb, "A_only": cc, "both": sum(1 for i in ids if a[i][k] and b[i][k]), "mcnemar_p": mcnemar(bb, cc)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir; the first is the reference (A)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = dict(s.split("=", 1) for s in args.runs)
    data = {n: load(d) for n, d in runs.items()}
    res = {"manifest": str(MAN), "runs": runs, "per_policy": {n: summarise(r) for n, r in data.items()}}
    ref = next(iter(data))
    res["vs_" + ref] = {n: compare(data[ref], r) for n, r in data.items() if n != ref}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ab_results.json").write_text(json.dumps(res, indent=1))
    lines = ["| metric | subset | " + " | ".join(data) + " |", "|---|---|" + "---|" * len(data)]
    for m, key in (("colour target selection", "colour_target_selection"), ("paired colour-swap correct", "paired_colour_swap_correct"),
                   ("position shortcut (same pos.)", "position_shortcut_same_position_across_swap")):
        for s in ("all", "familiar", "expanded"):
            lines.append(f"| {m} | {s} | " + " | ".join(
                f"{res['per_policy'][n][s][key]['k']}/{res['per_policy'][n][s][key]['n']} ({res['per_policy'][n][s][key]['rate']})" for n in data) + " |")
    for m, key in (("grasp success", "grasp_success"), ("placement success", "placement_success")):
        for s in ("all", "familiar", "expanded"):
            lines.append(f"| {m} | {s} | " + " | ".join(
                f"{res['per_policy'][n][s][key]['all']['k']}/{res['per_policy'][n][s][key]['all']['n']} ({res['per_policy'][n][s][key]['all']['rate']})" for n in data) + " |")
    (out / "ab_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(res["vs_" + ref], indent=1))


if __name__ == "__main__":
    main()
