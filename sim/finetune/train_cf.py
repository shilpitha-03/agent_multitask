"""lerobot-train with extra logging for the counterfactual fine-tune (training itself is unchanged).

    python finetune/train_cf.py <lerobot-train arguments>   (see finetune/train_cf.sh)

Wraps lerobot.scripts.lerobot_train._preprocess_dataset_batch / update_policy to log, every --log_freq micro-steps,
to <output_dir>/cf_train_metrics.jsonl:
- micro-steps and optimizer updates actually applied (accelerator.sync_gradients);
- lr, loss, peak GPU memory (allocated and reserved), samples/s;
- the real vs synthetic share of the sampled frames (episode_index < real_episode_index_upper_bound_exclusive = real),
  in the window and cumulatively;
- a guard that no synthetic val episode is ever drawn into a training batch (it raises if one is).
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

import lerobot.scripts.lerobot_train as T

MIX = Path(os.environ.get("CF_MIX", Path(__file__).resolve().parent.parent / "data/mix_real2x_cf_v6flat_v3c"))
MAN = json.load(open(MIX / "mix_manifest.json"))
N_REAL = MAN["real_episode_index_upper_bound_exclusive"]
VAL = set(json.load(open(MIX / "sim_val_episodes.json")))
OUT = Path(next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")))
LOG_FREQ = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--log_freq=")), 100))

S = {"micro": 0, "updates": 0, "real": 0, "sim": 0, "w_real": 0, "w_sim": 0, "w_t0": time.time(), "t0": time.time(),
     "w_samples": 0, "eps": None}

_pre = T._preprocess_dataset_batch
_update = T.update_policy


def preprocess(batch, *a, **k):
    # eval batches pass through here too, but update_policy only follows a training batch
    if isinstance(batch, dict) and "episode_index" in batch:
        S["eps"] = batch["episode_index"].detach().reshape(-1).cpu().tolist()
    return _pre(batch, *a, **k)


def update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, *a, **k):
    out = _update(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, *a, **k)
    S["micro"] += 1
    if accelerator.sync_gradients:
        S["updates"] += 1
    eps = S["eps"] or []
    bad = VAL.intersection(eps)
    if bad:
        raise RuntimeError(f"synthetic val episodes {sorted(bad)} drawn into a training batch")
    n_real = sum(e < N_REAL for e in eps)
    S["real"] += n_real; S["sim"] += len(eps) - n_real
    S["w_real"] += n_real; S["w_sim"] += len(eps) - n_real; S["w_samples"] += len(eps)
    if S["micro"] % LOG_FREQ == 0:
        now = time.time()
        rec = {"micro_step": S["micro"], "optimizer_updates": S["updates"],
               "lr": optimizer.param_groups[0]["lr"], "loss": float(train_metrics.loss.val),
               "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "gpu_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
               "samples_per_s_window": round(S["w_samples"] / max(now - S["w_t0"], 1e-6), 2),
               "real_share_window": round(S["w_real"] / max(S["w_real"] + S["w_sim"], 1), 4),
               "real_share_cumulative": round(S["real"] / max(S["real"] + S["sim"], 1), 4),
               "frames_real_cumulative": S["real"], "frames_synthetic_cumulative": S["sim"],
               "elapsed_min": round((now - S["t0"]) / 60, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        OUT.mkdir(parents=True, exist_ok=True)  # lerobot creates output_dir only at the first checkpoint
        with open(OUT / "cf_train_metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        S.update(w_real=0, w_sim=0, w_samples=0, w_t0=now)
    return out


T._preprocess_dataset_batch = preprocess
T.update_policy = update_policy

if __name__ == "__main__":
    T.main()
