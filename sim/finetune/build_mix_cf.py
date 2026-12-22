"""Training mix for fine-tuning shilpitha-03/smolvla_sharpener_cube on real + counterfactual synthetic demos.

    python finetune/build_mix_cf.py

- Aggregates (LeRobot 0.7 aggregate_datasets): real dataset, an identical second copy of it, then the final
  counterfactual dataset so101_cf_v6flat_v3c_40g (240 episodes). The originals are only read.
- episodes.json, used as --dataset.episodes: the 120 accepted real episodes (5 excluded: 8, 60, 63, 71, 85) in both
  copies, then the 216 synthetic train episodes (36 groups), then the 24 synthetic val episodes (4 groups) LAST.
  lerobot's eval split holds out the last ceil(n * eval_split) episodes per task. Each task has 80 + 72 + 8 = 160
  episodes, so eval_split 0.0499 holds out exactly the 8 val episodes per task (checked below).
- meta/stats.json: observation.state and action are set to the real dataset's stats. These are the stats in
  Shilpitha's normalizer (checked equal to 4e-6). Without this, lerobot-train would renormalise with the mix's stats.
  The aggregated stats are kept as meta/stats_aggregated_unused.json.
- The 12 held-out evaluation layouts were never generated into the synthetic dataset.
"""
import os
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
REAL = HERE.parent / "data" / "so101_sharpener_cube_lang"
REAL_COPY = HERE.parent / "data" / "_real_copy1"  # byte copy of REAL (aggregate needs distinct roots)
CF = Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1] / "data/sim_cf_v3_v6flat_v3c")) / "lerobot/so101_cf_v6flat_v3c_40g"
OUT = HERE.parent / "data" / "mix_real2x_cf_v6flat_v3c"
CKPT = Path.home() / (".cache/huggingface/hub/models--shilpitha-03--smolvla_sharpener_cube/snapshots/"
                      "7f1de1c9e7ed9c3f088f6f9d5d64dc8c8a90a79d")
EXCLUDED = [8, 60, 63, 71, 85]
EVAL_SPLIT = 0.0499

assert not OUT.exists(), f"{OUT} exists: use a new name"
real = LeRobotDatasetMetadata("shilpitha-03/so101_sharpener_cube_lang", root=REAL)
copy = LeRobotDatasetMetadata("real/copy1", root=REAL_COPY)
cf = LeRobotDatasetMetadata("local/so101_cf_v6flat_v3c_40g", root=CF)
assert copy.total_episodes == real.total_episodes and copy.total_frames == real.total_frames
assert {k: (v["dtype"], list(v["shape"])) for k, v in cf.features.items()} == \
       {k: (v["dtype"], list(v["shape"])) for k, v in real.features.items()}
assert cf.fps == real.fps and cf.robot_type == real.robot_type

aggregate_datasets(["real/copy0", "real/copy1", "cf/v6flat_v3c"], "local/so101_mix_real2x_cf_v6flat_v3c",
                   roots=[REAL, REAL_COPY, CF], aggr_root=OUT)
mix = LeRobotDatasetMetadata("local/so101_mix_real2x_cf_v6flat_v3c", root=OUT)
n_real = real.total_episodes
assert mix.total_episodes == 2 * n_real + cf.total_episodes

# episode lists
splits = json.load(open(CF / "meta/cf_splits.json"))
rows = [json.loads(l) for l in open(CF / "meta/cf_episodes.jsonl")]
val_groups = set(splits["val_groups"])
sim_train = [2 * n_real + r["episode_index"] for r in rows if r["gid"] not in val_groups]
sim_val = [2 * n_real + r["episode_index"] for r in rows if r["gid"] in val_groups]
real_used = [e for e in range(n_real) if e not in EXCLUDED]
real_eps = real_used + [n_real + e for e in real_used]
eps = real_eps + sim_train + sim_val
assert len(real_eps) == 240 and len(sim_train) == 216 and len(sim_val) == 24 and len(set(eps)) == len(eps)

# the episodes must be the right ones: real copies identical to the source, synthetic rows match cf_episodes.jsonl
me, re_, ce = mix.episodes, real.episodes, cf.episodes
for k in range(2):
    for e in real_used:
        assert me["length"][k * n_real + e] == re_["length"][e] and me["tasks"][k * n_real + e] == re_["tasks"][e]
for r in rows:
    i = 2 * n_real + r["episode_index"]
    assert me["length"][i] == ce["length"][r["episode_index"]] and me["tasks"][i][0] == r["instruction"], r["gid"]

# lerobot's eval split (factory.make_train_eval_datasets) applied to this list must give exactly sim_val
by_task = {}
for e in eps:
    by_task.setdefault(me["tasks"][e][0], []).append(e)
held = [e for v in by_task.values() for e in v[len(v) - math.ceil(len(v) * EVAL_SPLIT):]]
assert sorted(held) == sorted(sim_val), "eval split would not hold out exactly the synthetic val episodes"

# normalisation: pin state/action stats to the real dataset's (= Shilpitha's normalizer)
stats_path = OUT / "meta/stats.json"
shutil.copy(stats_path, OUT / "meta/stats_aggregated_unused.json")
stats = json.load(open(stats_path))
real_stats = json.load(open(REAL / "meta/stats.json"))
norm = load_file(str(CKPT / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
for k in ("observation.state", "action"):
    stats[k] = real_stats[k]
    for m in ("mean", "std"):
        assert np.allclose(np.array(stats[k][m]), norm[f"{k}.{m}"], atol=1e-4), (k, m)
stats_path.write_text(json.dumps(stats, indent=4))

frames = lambda L: int(sum(me["length"][e] for e in L))  # noqa: E731
f_real, f_train, f_val = frames(real_eps), frames(sim_train), frames(sim_val)
manifest = {
    "mix": str(OUT), "repo_id": "local/so101_mix_real2x_cf_v6flat_v3c",
    "sources": {"real": str(REAL), "real_copy": str(REAL_COPY), "synthetic": str(CF)},
    "excluded_real_episodes": EXCLUDED, "eval_split": EVAL_SPLIT,
    "episodes": {"real_2x": len(real_eps), "synthetic_train": len(sim_train), "synthetic_val": len(sim_val)},
    "frames": {"real_2x": f_real, "synthetic_train": f_train, "synthetic_val": f_val},
    "expected_real_frame_share_in_training": round(f_real / (f_real + f_train), 4),
    "train_tasks": dict(Counter(me["tasks"][e][0] for e in real_eps + sim_train)),
    "val_tasks": dict(Counter(me["tasks"][e][0] for e in sim_val)),
    "val_groups": sorted(val_groups), "real_episode_index_upper_bound_exclusive": 2 * n_real,
    "normalization": "state/action stats = real dataset stats = shilpitha-03/smolvla_sharpener_cube normalizer",
    "heldout_eval_layouts": "not in this mix (never generated): sim_cf_v3_v6flat_v3c/manifest/heldout_eval_layouts.json",
}
(OUT / "episodes.json").write_text(json.dumps(eps))
(OUT / "sim_val_episodes.json").write_text(json.dumps(sim_val))
(OUT / "mix_manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(manifest, indent=1))
