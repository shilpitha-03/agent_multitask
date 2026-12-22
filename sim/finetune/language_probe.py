"""Offline language-sensitivity probe on counterfactual groups.

In a counterfactual group, the red-cube and yellow-cube episodes of one arrangement share the same observation up to
the end of the survey (identical commands, state, appearance and scene). Only the instruction differs. At that frame
each policy predicts an action chunk for both instructions, with the same noise. The probe scores:

  assign_correct  ||pred_red - gt_red|| + ||pred_yel - gt_yel||  <  the swapped assignment
                  (the chunks move toward the instructed cube; gt = the recorded actions of each branch over the chunk)
  chunk_gap_deg   mean |pred_red - pred_yel| over the chunk: how much the instruction changes the prediction at all
  gt_gap_deg      the same for the recorded branches (how different the two correct continuations are)

    python finetune/language_probe.py --policies A=shilpitha-03/smolvla_sharpener_cube B=<dir> [--groups val|train]
"""
import os
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy_server import load_policy  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.utils import prepare_observation_for_inference  # noqa: E402

CF = Path(os.environ.get("CF_ROOT", Path(__file__).resolve().parents[1] / "data/sim_cf_v3_v6flat_v3c")) / "lerobot/so101_cf_v6flat_v3c_40g"

ap = argparse.ArgumentParser()
ap.add_argument("--policies", nargs="+", required=True)
ap.add_argument("--groups", default="val")
ap.add_argument("--offsets", type=int, nargs="+", default=[0], help="frames after the shared end to probe (<= 0 stays shared)")
ap.add_argument("--out", default=None)
args = ap.parse_args()

rows = [json.loads(l) for l in open(CF / "meta/cf_episodes.jsonl")]
sp = json.load(open(CF / "meta/cf_splits.json"))
groups = sp["val_groups"] if args.groups == "val" else sp["train_groups"]
by = {}
for r in rows:
    if r["gid"] in groups and r["task_index"] in (0, 1):
        by.setdefault((r["gid"], r["arrangement"]), {})[r["task_index"]] = r
ds = LeRobotDataset("local/cf", root=CF, video_backend="pyav")
starts = ds.meta.episodes["dataset_from_index"]
INSTR = {0: "Pick up the red cube and place it in the brown cup.", 1: "Pick up the yellow cube and place it in the brown cup."}

res = {}
for spec in args.policies:
    name, path = spec.split("=", 1)
    policy, pre, post = load_policy(path, "cuda")
    C = policy.config.chunk_size
    out = []
    for (gid, arr), p in sorted(by.items()):
        if len(p) < 2:
            continue
        for off in args.offsets:
            f = p[0]["shared_end_frame"] - 1 + off  # last shared frame (+ offset)
            preds, gts, states, imgs = {}, {}, {}, {}
            for t in (0, 1):
                ep = p[t]["episode_index"]
                item = ds[int(starts[ep]) + f]
                img = (item["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                states[t], imgs[t] = item["observation.state"].numpy(), img.astype(np.int16)
                obs = {"observation.state": item["observation.state"].numpy(), "observation.images.wrist": img}
                batch = prepare_observation_for_inference(obs, torch.device("cuda"), task=INSTR[t], robot_type="so_follower")
                g = torch.Generator().manual_seed(1234 + f)
                noise = torch.randn((1, C, policy.config.max_action_dim), generator=g).to("cuda")
                with torch.inference_mode():
                    preds[t] = post(policy.predict_action_chunk(pre(batch), noise=noise))[0].float().cpu().numpy()[:, :5]
                idx = [int(starts[ep]) + min(f + k, int(ds.meta.episodes["length"][ep]) - 1) for k in range(C)]
                gts[t] = np.stack([ds.hf_dataset[i]["action"].numpy() for i in idx])[:, :5]
            shared_state = float(np.abs(states[0] - states[1]).max()); shared_img = float(np.abs(imgs[0] - imgs[1]).mean())
            d = lambda a, b: float(np.abs(a - b).mean())  # noqa: E731
            right = d(preds[0], gts[0]) + d(preds[1], gts[1])
            wrong = d(preds[0], gts[1]) + d(preds[1], gts[0])
            out.append({"gid": gid, "arrangement": arr, "offset": off, "assign_correct": right < wrong,
                        "err_right": round(right, 2), "err_wrong": round(wrong, 2),
                        "chunk_gap_deg": round(d(preds[0], preds[1]), 2), "gt_gap_deg": round(d(gts[0], gts[1]), 2),
                        "obs_state_maxdiff": round(shared_state, 4), "obs_img_meandiff": round(shared_img, 3)})
    res[name] = {"n": len(out), "assign_correct": sum(o["assign_correct"] for o in out),
                 "mean_chunk_gap_deg": round(float(np.mean([o["chunk_gap_deg"] for o in out])), 2),
                 "mean_gt_gap_deg": round(float(np.mean([o["gt_gap_deg"] for o in out])), 2),
                 "max_obs_state_diff": max(o["obs_state_maxdiff"] for o in out), "max_obs_img_diff": max(o["obs_img_meandiff"] for o in out), "pairs": out}
    print(name, {k: v for k, v in res[name].items() if k != "pairs"}, flush=True)
    del policy
    torch.cuda.empty_cache()
if args.out:
    Path(args.out).write_text(json.dumps(res, indent=1))
