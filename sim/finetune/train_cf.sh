#!/usr/bin/env bash
# Fine-tune Shilpitha's original checkpoint (shilpitha-03/smolvla_sharpener_cube) on real (2x) + counterfactual
# synthetic demos (twin v6flat_v3c). Fresh optimizer and scheduler. The architecture, frozen modules, chunk size,
# camera mapping and normalisation all come from the checkpoint. Build the mix first: python finetune/build_mix_cf.py
#
#   bash finetune/train_cf.sh                  # the full run
#   STEPS=40 SAVE=20 EVAL=20 OUT=... bash finetune/train_cf.sh   # smoke test
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=shilpitha-03/smolvla_sharpener_cube
ROOT=data/mix_real2x_cf_v6flat_v3c
STEPS=${STEPS:-20000}     # micro-steps (lerobot counts micro-batches; the scheduler steps per micro-batch)
SAVE=${SAVE:-5000}
EVAL=${EVAL:-2500}        # val loss on the 24 synthetic val episodes every EVAL micro-steps
OUT=${OUT:-outputs/train/smolvla_shilpitha_ft_cf_v6flat_v3c_20k}
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
EPS=$(cat $ROOT/episodes.json)

# Hue-preserving augmentation: lerobot's default set without the hue jitter, with saturation narrowed to 0.8-1.2.
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}},
      "contrast":   {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}},
      "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.8, 1.2]}},
      "sharpness":  {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}},
      "affine":     {"weight": 1.0, "type": "RandomAffine", "kwargs": {"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]}}}'

python finetune/train_cf.py \
  --policy.path="$BASE" \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.optimizer_lr=2e-5 \
  --policy.scheduler_warmup_steps=500 \
  --policy.scheduler_decay_steps="$STEPS" \
  --policy.scheduler_decay_lr=5e-7 \
  --dataset.repo_id=local/so101_mix_real2x_cf_v6flat_v3c \
  --dataset.root="$ROOT" \
  --dataset.episodes="$EPS" \
  --dataset.eval_split=0.0499 \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs="$TFS" \
  --rename_map='{"observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=16 \
  --accelerator.gradient_accumulation.steps=2 \
  --steps="$STEPS" \
  --save_freq="$SAVE" \
  --eval_steps="$EVAL" \
  --log_freq=100 \
  --num_workers=6 \
  --seed=42 \
  --job_name=smolvla_shilpitha_ft_cf_v6flat_v3c \
  --output_dir="$OUT"
