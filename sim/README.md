# Simulation: digital twin, counterfactual synthetic demos, fine-tune and A/B

![Six wrist-camera views from one counterfactual group](../docs/images/sim_demo.gif)

*One counterfactual group in the simulated twin, seen from the wrist camera (sped up 2×). Top row: the original
scene. Bottom row: the same scene with the red and yellow cubes swapped. Columns: the three instructions.*

This folder holds the simulation side of the project. The pipeline:

1. **Digital twin.** The real SO-101 table-top scene, rebuilt in Isaac Sim 6.2 / Isaac Lab 3 on top of
   [LeIsaac](https://github.com/LightwheelAI/leisaac). The task is `so101_sharpener_cube`. The twin includes:
   - the real joint calibration;
   - a servo response model (delay plus stop-short);
   - the measured mat warp;
   - the real objects and cups;
   - the wrist camera with its real lens distortion (`wrist_camera_v3c.npz`);
   - matched appearance.
2. **Counterfactual synthetic demos.** A scripted planner copies the human demos' motion, including the
   rise-to-survey before the approach. It records groups of 6 episodes in the same scene: the 3 instructions, then
   the same 3 with the red and yellow cubes swapped. Because of the swap, position alone can't tell the policy which
   cube to pick.
3. **Fine-tune.** SmolVLA (card 3, [shilpitha-03/smolvla_sharpener_cube](https://huggingface.co/shilpitha-03/smolvla_sharpener_cube))
   was trained further on the real demos twice plus the synthetic train split. The result is card 5:
   [vanil1/smolvla_sharpener_cube_synth](https://huggingface.co/vanil1/smolvla_sharpener_cube_synth).
   Card 4's XVLA ([shilpitha-03/xvla_so101_sharpener_cube_cotrain](https://huggingface.co/shilpitha-03/xvla_so101_sharpener_cube_cotrain))
   was trained on the real demos plus synthetic demos from this twin:
   [shilpitha-03/so101_sharpener_cube_cotrain](https://huggingface.co/datasets/shilpitha-03/so101_sharpener_cube_cotrain)
   (324 episodes).
   Its training set-up is not in this folder.
4. **Closed-loop A/B** in the twin, on 72 episodes (12 held-out layouts × original/swapped × 3 instructions) never used in training. Cards 3 and 5 were compared; card 4 was not evaluated.

The data and the model are on Hugging Face:
- [vanil1/so101_sharpener_cube_lang_synth](https://huggingface.co/datasets/vanil1/so101_sharpener_cube_lang_synth):
  240 episodes, 168,472 frames.
- [vanil1/smolvla_sharpener_cube_synth](https://huggingface.co/vanil1/smolvla_sharpener_cube_synth).

> **Not validated on the physical robot.** The twin has been compared against recorded real demos (replays,
> renders, colours). It has not been checked with a policy running on the real arm, and the sim results below say
> nothing about real-robot performance.

## Results (twin v6flat_v3c, 72 held-out episodes)

| | A: card 3 (real only) | B: card 5 (real + synthetic) |
|---|---|---|
| Picks the instructed cube (cube tasks) | 20/48 | 18/48 |
| Correct in both the original and the swapped scene | 1/24 | 0/24 |
| Picks the same position in both scenes, whatever the colour (position shortcut) | 17/20 | 17/18 |
| Object placed in the right cup | 11/72 | 14/72 (McNemar p = 0.63) |

**This is a negative result.**
- Both policies choose the cube by its position, not its colour. Fine-tuning on counterfactual demos did not change
  that.
- An offline probe shows why. At the frame where the red and yellow episodes branch, switching the instruction
  moves B's predicted action by about 1°. The two branches differ by about 6°.

## Layout

```
isaac/                 copy into a LeIsaac checkout (same folder structure)
  source/leisaac/leisaac/tasks/so101_sharpener_cube/   the task: env config, twin models (servo, joints, mat, appearance),
                                                       scripted planner, counterfactual sampling, events/observations
  scripts/datagen/generate_sharpener_cube_cf.py        Isaac generator: runs layout groups from a manifest
  scripts/evaluation/eval_manifest_sharpener_cube.py   closed-loop eval of a policy served by policy_server.py
  scripts/build_so101_sharpener_cube_scene.py          builds the scene USDs (only the one twin v6flat_v3c uses is included)
  assets/scenes/so101_sharpener_cube/                  scene USD, textures, lens remaps, calibration and demo statistics
  leisaac_isaacsim62_port.patch                        changes to LeIsaac itself for Isaac Sim 6.2 / Isaac Lab 3
policy_server.py       serves a LeRobot checkpoint to the Isaac eval (127.0.0.1, multiprocessing.connection)
datagen/               sample_groups.py (layouts, numpy only), run_workers.sh (supervises Isaac workers from WSL),
                       merge_cf.py (-> LeRobot dataset), audit_cf.py (10 checks), placement_heatmap.py
finetune/              build_mix_cf.py, train_cf.sh / train_cf.py, build_heldout_eval_manifest.py, run_ab_eval.sh,
                       ab_analysis.py, language_probe.py
tools/                 make_v3_remap.py / make_v3c_remap.py: build the wrist-lens remaps from Shilpitha's intrinsics
```

## Setup

**Isaac side (Windows):**
1. Install Isaac Sim 6.2 and Isaac Lab 3.
2. Check out LeIsaac at commit `24d3bcd`, apply the port patch, and copy this folder's `isaac/` into it:
   ```
   git clone https://github.com/LightwheelAI/leisaac && cd leisaac && git checkout 24d3bcd
   git apply <this repo>/sim/isaac/leisaac_isaacsim62_port.patch
   cp -r <this repo>/sim/isaac/{source,scripts,assets} .
   ```
3. Install LeIsaac and download its SO-101 robot assets, as its own docs describe.

**Python side (WSL/Linux):**
- Python 3.12 with `lerobot[smolvla]==0.7.0`, numpy, opencv and matplotlib.
- These scripts were run from WSL and launch Isaac through `powershell.exe`.

**Environment variables:**

| Variable | Meaning | Default |
|---|---|---|
| `CF_ROOT` | output root of a generation run | `sim/data/sim_cf_v3_v6flat_v3c` |
| `EVAL_ROOT` | A/B eval folder | `sim/data/ab_cf_v6flat_v3c` |
| `REAL_DATASET` | local copy of `shilpitha-03/so101_sharpener_cube_lang` | `sim/data/so101_sharpener_cube_lang` |
| `CF_ROOT_WIN`, `EVAL_ROOT_WIN` | the same folders as Windows paths | none |
| `LEISAAC_WIN` | Windows path of the LeIsaac checkout | none |
| `LEISAAC_ENV_PS1` | PowerShell script that puts `isaaclab` on PATH | none |

**Twin selection.** The twin is chosen with `SO101_*` env vars. All of them are opt-in; with none set, LeIsaac's
defaults apply. The generator sets them from `--twin v6flat_v3c`. The eval needs them set explicitly, and
`run_ab_eval.sh` does that:
- `SO101_JOINTS=v3`
- `SO101_ACTUATOR=v3`
- `SO101_MAT=v2`
- `SO101_OBJECTS=v2b`
- `SO101_WRIST_CAMERA=v3c`
- `SO101_APPEARANCE=v2`

## Run the pipeline

```bash
# 1. sample 40 layout groups + 12 held-out eval layouts (numpy, no Isaac)
cd sim/datagen
SO101_JOINTS=v3 SO101_MAT=v4 SO101_OBJECTS=v2b SO101_ACTUATOR=v3 python sample_groups.py --out $CF_ROOT/manifest

# 2. generate in Isaac: one supervisor per worker, each filling its slots
bash run_workers.sh w0 F00 F01 F02 ...   # slots F00-F19 familiar, E00-E19 expanded

# 3. merge into a LeRobot dataset, audit, and plot the heatmap
python merge_cf.py --name so101_cf_v6flat_v3c_40g
python audit_cf.py --expect_groups 40 --out $CF_ROOT/audit/final
python placement_heatmap.py

# 4. build the real x2 + synthetic training mix, then fine-tune (20k micro-steps, batch 16 x accumulation 2)
cd .. && python finetune/build_mix_cf.py && bash finetune/train_cf.sh

# 5. closed-loop A/B: serve each policy, then run the 72 held-out episodes
python finetune/build_heldout_eval_manifest.py
python policy_server.py --port 5555 &
bash finetune/run_ab_eval.sh A localhost:5555 shilpitha-03/smolvla_sharpener_cube
bash finetune/run_ab_eval.sh B localhost:5555 vanil1/smolvla_sharpener_cube_synth
python finetune/ab_analysis.py --runs A=$EVAL_ROOT/A B=$EVAL_ROOT/B --out $EVAL_ROOT/analysis
```

## Licence

The files under `isaac/` build on LeIsaac (Apache-2.0). See [isaac/NOTICE](isaac/NOTICE).
