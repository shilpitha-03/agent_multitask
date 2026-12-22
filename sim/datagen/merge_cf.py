"""Merge the complete counterfactual groups of a run into one LeRobot dataset (synthetic only, no real data mixed in).

    python merge_cf.py --root $CF_ROOT --name so101_cf_v6flat_v3c_40g [--slots F00 ...]

- Only groups with diagnostics/<gid>/group_done.json (all 6 branches accepted) are used; shards are copied to a staging
  folder (the originals stay untouched) and the Isaac recorder's duplicate "video_info" is stripped there, as in
  finetune/build_mix.py, so the features equal the real dataset's.
- Writes <root>/lerobot/<name>/ plus, next to the LeRobot meta: cf_episodes.jsonl (one row per merged episode: group,
  arrangement, task, instruction, layout, cup poses, survey id, appearance, phases, ...) and cf_splits.json (train/val
  by whole groups; the 12 held-out layouts are listed as eval only and never generated into this dataset).
"""
import os
import argparse
import json
import random
import shutil
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1] / "data/sim_cf_v3_v6flat_v3c"))))
ap.add_argument("--name", required=True)
ap.add_argument("--slots", nargs="*", default=None)
ap.add_argument("--val_groups_per_subset", type=int, default=2)
args = ap.parse_args()
ROOT = Path(args.root)
REAL = Path(os.environ.get("REAL_DATASET", Path(__file__).resolve().parents[1] / "data/so101_sharpener_cube_lang"))
out = ROOT / "lerobot" / args.name
assert not out.exists(), f"{out} exists: use a new versioned name"
stage = ROOT / "lerobot" / f"_staging_{args.name}"
real_meta = LeRobotDatasetMetadata("shilpitha-03/so101_sharpener_cube_lang", root=REAL)

groups, twins_seen = [], set()
for d in sorted((ROOT / "diagnostics").glob("*")):
    if not (d / "group_done.json").exists():
        continue
    gd = json.load(open(d / "group_done.json"))
    if args.slots and gd["slot"] not in args.slots:
        continue
    twins_seen.add(gd.get("twin", "v6flat"))
    groups.append(d.name)
assert len(twins_seen) == 1, f"mixed twins in this root: {twins_seen}"  # one environment version per dataset
groups.sort(key=lambda g: (g[0] != "F", g))
print(f"{len(groups)} complete groups: {groups}")

roots, ids, rows = [], [], []
offset = 0
for i, g in enumerate(groups):
    s = stage / g
    if not s.exists():
        shutil.copytree(ROOT / "shards" / g, s)
    ip = s / "meta/info.json"
    info = json.loads(ip.read_text())
    for k, f in info["features"].items():
        if "video_info" in f and k in real_meta.features and "video_info" not in real_meta.features[k]:
            del f["video_info"]
    ip.write_text(json.dumps(info, indent=4))
    meta = LeRobotDatasetMetadata(f"cf/{g}", root=s)
    assert meta.fps == real_meta.fps and meta.total_episodes == 6, (g, meta.fps, meta.total_episodes)
    for k, f in real_meta.features.items():
        assert k in meta.features and list(meta.features[k]["shape"]) == list(f["shape"]), (g, k)
    roots.append(s)
    ids.append(f"cf/{g}")
    recs = [json.loads(x) for x in open(ROOT / "diagnostics" / g / "episodes.jsonl")]
    acc = sorted((r for r in recs if r.get("accepted")), key=lambda r: r["shard_episode_index"])
    assert [r["shard_episode_index"] for r in acc] == list(range(6)), g
    for r in acc:
        rows.append({"episode_index": offset + r["shard_episode_index"], **{k: r[k] for k in (
            "gid", "slot", "subset", "pair_type", "cells", "episode_in_group", "arrangement", "red_at", "task_index", "instruction", "target", "cup",
            "attempt", "branch_seed", "survey_seed", "survey_trajectory_id", "n_frames", "phases_frames", "phases_s", "shared_end_frame",
            "layout_xyyaw", "object_poses_initial", "cup_poses_initial", "initial_state_real_deg", "appearance", "appearance_applied",
            "survey_view", "outcome", "twin", "twin_env", "scene_usd")}})
    offset += 6

aggregate_datasets(ids, f"local/{args.name}", roots=roots, aggr_root=out)
meta = LeRobotDatasetMetadata(f"local/{args.name}", root=out)
assert meta.total_episodes == len(rows), (meta.total_episodes, len(rows))
with open(out / "meta" / "cf_episodes.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

# splits by whole groups (deterministic), balanced over subsets
rng = random.Random(20261209)
val = []
for sub in ("familiar", "expanded"):
    gs = sorted({r["gid"] for r in rows if r["subset"] == sub})
    rng.shuffle(gs)
    val += sorted(gs[: args.val_groups_per_subset])
split = {"_doc": "Train/val by whole counterfactual groups (all 6 branches of a scene stay together). Held-out layouts "
                 "(manifest/heldout_eval_layouts.json) are evaluation-only and are not in this dataset.",
         "train_groups": sorted({r["gid"] for r in rows} - set(val)), "val_groups": val,
         "train_episodes": [r["episode_index"] for r in rows if r["gid"] not in val],
         "val_episodes": [r["episode_index"] for r in rows if r["gid"] in val],
         "heldout_eval_layouts": [l["gid"] for l in json.load(open(ROOT / "manifest/heldout_eval_layouts.json"))["layouts"]]}
(out / "meta" / "cf_splits.json").write_text(json.dumps(split, indent=1))
print(f"merged {meta.total_episodes} episodes, {meta.total_frames} frames -> {out}; tasks {list(meta.tasks.index)}")
print(f"val groups {val}")
