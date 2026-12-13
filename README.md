# agent_multitask

Control an SO-101 arm from a demo GUI with five policies:
- **Code-as-policy:** Claude writes and runs the robot code, step by step.
- **XVLA** and **SmolVLA:** trained on real demos.
- **XVLA** and **SmolVLA fine-tuned on synthetic demos.**

## Quick start: set up and run the GUI

**1. Get the code and the environment.**
```bash
git clone https://github.com/shilpitha-03/agent_multitask.git && cd agent_multitask
git checkout gui
conda activate lerobot                 # a LeRobot env with the SO-101 (feetech) extras
pip install anthropic PyQt5
```

**2. Point it at your arm and camera.** Edit `config.yaml`:
- `robot.port`, `robot.id` and `robot.calibration_dir`: `robot.id` is the name of your existing LeRobot calibration
  file, without `.json`. No recalibration is needed.
- `camera.device`: the wrist camera. To find it, run `v4l2-ctl --list-devices` and `ls /dev/serial/by-id/`.

**3. Enter your API keys.** Set them in your shell only. The code never writes them to a file or a log.
- **Claude** (needed for the Code-as-policy page): use an API key from https://platform.claude.com/settings/keys.
  Signing in to Claude Code with `/login` does **not** give this code an API key.
  ```bash
  export ANTHROPIC_API_KEY=sk-ant-...      # or sign in once with: ant auth login
  ```
  Only Anthropic's API is supported. The models are set in `config.yaml` (`claude-sonnet-5-5` by default), or with
  `--model`.
- **Hugging Face** (only needed for private checkpoints):
  ```bash
  hf auth login                            # or: export HF_TOKEN=hf_...
  ```
  The XVLA and SmolVLA pages don't need the Claude key.

**4. Connect the policies.** Edit `policies.yaml`. For each card:
- set `checkpoint` to a Hugging Face repo id or a local `pretrained_model/` folder;
- set `rename_map` to map the camera to the image key the policy was trained with.

The two synthetic-demo checkpoints are local folders under `~/Documents/so101/final_demo/checkpoints/`, outside this
repo. On another machine, download them as described in the comments in `policies.yaml`, then change the paths. A
card whose `checkpoint` is `null` shows the camera only. Full guide: [docs/GUI_POLICIES.md](docs/GUI_POLICIES.md).

**5. Run.** Go from safe to live:
```bash
python run_gui.py --check                    # what is set up; opens no hardware
python run_gui.py --dry-run --fake-camera    # click through every page, no hardware
python run_gui.py --dry-run                  # real camera + joints, the policy runs, nothing moves
python run_gui.py                            # live: the arm MOVES
```
STOP (or Esc) holds the arm where it is, with torque on. **Go to rest** moves the arm slowly to the `rest` pose. Keep
a hand on the power switch.

Everything else (the agent from the command line, the skills, the locate tools) is described below.

---

## Step 1: locating a cube with Claude vision

This step checks one thing: can Claude find a cube in the wrist-camera image well enough to get
its position in the robot base frame? The full agent comes later (see PLAN.md).

Pipeline:

1. Capture a raw 640x480 frame and read the joints from the bus. The bus read is read-only and
   torque is left unchanged.
2. Rotate the image for Claude only.
3. Claude returns the pixel of the cube's top-face centre, a bounding box and an angle, as strict JSON.
4. Map the pixel back to the raw frame and undistort it with K and D.
5. Build the ray using FK(q) @ T_gripper_camera.
6. Intersect the ray with the plane z = table_z + 25 mm. This gives xyz in metres, base frame.
7. Check yaw against a colour mask (minAreaRect).

**Accuracy floor without Claude.** The same geometry chain re-locates the fixed hand-eye ChArUco
board from 31 recorded views with 4.4 mm mean and 8.0 mm max error (see
`tests/test_geometry.py::test_full_chain_on_handeye_board`). Any error above that comes from the
pixel Claude picks, or from table_z.

## Install (env `lerobot`)

Two packages are added to the env:

```bash
conda activate lerobot
pip install anthropic          # the Claude SDK (agent + vision)
pip install PyQt5              # only for the operator GUI (run_gui.py); the env's OpenCV is headless, so no Qt clash
```

## Credentials

Preferred: sign in with the Anthropic CLI (`ant auth login`, a Claude Console account; the SDK picks it up).
`ant` is not installed on this machine. To install it on Linux, follow
https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart, then run `ant auth login` in your own terminal.
If Claude Code warns that its own `/login` is expiring, run `/login` there first.

Alternative: use an API key from https://platform.claude.com/settings/keys, set only in your shell:

```bash
export ANTHROPIC_API_KEY=...   # never written to any file or log by this code
```

## Commands

All from `~/Documents/so101/final_demo/agent_multitask` with `conda activate lerobot`.

```bash
# 0. Offline tests (no robot, no camera, no API). The env var stops pytest from loading the
#    ROS Jazzy plugins on PYTHONPATH (they crash: no module 'lark'). Works from any directory.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q ~/Documents/so101/final_demo/agent_multitask/tests

# 1. Find the devices (camera = first /dev/videoN of the wrist camera)
v4l2-ctl --list-devices
ls /dev/ttyACM*

# 2. Put the arm in a look pose and HOLD it (this MOVES the robot)
python tools/pose_arm.py                 # torque off: guide the follower by hand (HOLD IT), Enter = hold
python tools/pose_arm.py --leader        # optional: steer it with the leader arm instead
#    Torque stays ON after exit, so the arm keeps the pose.

# 3. Locate the cube (does NOT move the robot): capture, Claude, locate, then click the true centre
python tools/locate_cube.py --query "red cube" --camera /dev/video4 --port /dev/ttyACM0
python tools/locate_cube.py --query "yellow cube" --camera /dev/video4 --port /dev/ttyACM0 --repeats 3

# 4. Re-run on the saved capture (no robot): other models, repeatability, a different table height
python tools/locate_cube.py --from logs/locate/<run_dir> --model claude-opus-5-5
python tools/locate_cube.py --from logs/locate/<run_dir> --model claude-haiku-5-5 --repeats 5
python tools/locate_cube.py --from logs/locate/<run_dir> --table-z-mm -3.4

# 5. (Optional) metric ground truth: jog the gripper tip onto the cube's top centre with
#    pose_arm.py, type 't' to print the TCP in mm, then:
python tools/locate_cube.py --from logs/locate/<run_dir> --truth X_MM Y_MM

# Live wrist camera: pose_arm.py and pick_cube.py open a window "SO-101 wrist camera" (ffplay fed
#    by the script, which owns the camera; --no-stream to turn off). Don't run ffplay /dev/videoN
#    yourself at the same time: only one program can open the camera.
# 6. PICK the cube (MOVES the robot). From the look pose: fresh capture + Claude, colour-mask
#    cross-check, classical planner (pick_place.Planner), wait for 'go', pick, then
#    p = put it back and return to the look pose / k = keep holding. Enter or Ctrl+C = stop & hold.
python tools/pick_cube.py --query "yellow cube" --dry-run    # no motion: shows the plan
python tools/pick_cube.py --query "yellow cube"
python tools/pick_cube.py --from logs/locate/<run_dir>         # offline plan check (no arm, no API)

# 7. Milestone 0: why do picks miss? (MOVES the robot)
python tools/pose_arm.py --save home_look                       # pose by hand, Enter: holds + saves; then
#    t = TCP, g = jaw reading, o [N] / c [N] = open/close gripper, s NAME = save, Enter = exit (holding)
python tools/pick_cube.py --query "yellow cube" --hover-only --hover-mm 15 --table-z-mm 0 -3.4 -7
python tools/pick_cube.py --query "yellow cube" --pause-before-close

# 8. Milestone 1: the skill library (skills/api.py), one call at a time (MOVES the robot)
#    Record poses and cups first (pose_arm.py, holding phase):
#      s rest | s scene | s search_left | s search_centre | s search_right | s verify_brown_cup | s verify_red_cup
#      (cups need no recording: the skills find them with the camera; `cup brown cup` / `cup red cup` only
#       give a fallback position before the camera has seen them)
python tools/skill.py --dry-run 'look("home_look")' 'pick("yellow cube")' 'place_in("brown cup")'   # no motion
python tools/skill.py 'look("home_look")' 'pick("yellow cube")' 'place_in(destination_for("yellow cube"))' \
                      'verify_in("brown cup", "yellow cube")'
python tools/skill.py 'scene_report(move=True)'
#    y/N before every moving call (--no-confirm to skip). Enter / Ctrl+C = stop & hold, then c / a.
#    Logs: logs/skills/<stamp>_<first call>/ (images + skills.jsonl)

# 9. Milestone 2: the agent (MOVES the robot). Claude writes code -> you confirm y/N -> it runs -> output back
python run_agent.py "put the yellow cube in the brown cup" --dry-run     # real camera + joints, no motion
python run_agent.py "put the yellow cube in the brown cup"               # y/N before every code block
python run_agent.py "clear the table" --trial-id T01                     # --no-confirm to skip the y/N
#    Options: --model claude-opus-5-5, --effort high, --max-turns 12, --max-vision-calls 25, --send-image
#    Enter / Ctrl+C = stop & hold, then c = tell Claude and continue / a = abort. At the end: y/n success.
#    Logs: logs/agent/<stamp>_<instruction>/ (system prompt, code_NN.py, output_NN.txt, turn_NN_*.json,
#    usage.json, result.json, skills/ images) + one row per run in logs/agent/results.csv.

# 9b. The demo GUI (PyQt5; MOVES THE ROBOT unless --dry-run): home page -> one of five policies
#     (Code-as-policy (Claude API), XVLA, SmolVLA, XVLA / SmolVLA fine-tuned on synthetic demos; policies.yaml)
python run_gui.py --check                                                # what is set up; opens no hardware
python run_gui.py --dry-run --fake-camera                                # click through every page, no hardware
python run_gui.py --dry-run                                              # real camera + joints, nothing moves
python run_gui.py                                                        # live
python run_gui.py --policy claude --instruction "clear the table"        # skip the home page
#    Code-as-policy page = the Claude agent window (same options and logs as run_agent.py): camera live + last detection,
#    STOP (Esc; Ctrl+C in the terminal too) = the arm holds where it is, torque on; chat (a message starts a
#    task; during a task it is a note Claude gets with its next turn), the decision buttons (run this block?
#    continue after a stop? did it work?), and the tabs Code, Helpers and Log.
#    XVLA / SmolVLA pages: camera feed, task box, time limit, Start, STOP (Esc). Not linked yet = camera only;
#    with --dry-run a linked policy runs but sends no action, an unlinked one runs a pretend episode.
#    Linking a policy: docs/GUI_POLICIES.md

# 10. Done: support the arm, then turn torque off
python tools/pose_arm.py --release
```

### What each run writes

Each run writes a folder `logs/locate/<stamp>_<object>/` containing:

| File | Contents |
|---|---|
| `raw.png` | the unrotated frame |
| `capture.json` | joints, camera, fourcc |
| `detection_i.json` | Claude's answer, usage and latency |
| `annotated_i.png` | box (green), Claude's point (red), angle (yellow), colour mask (cyan), your click (magenta) |
| `click_<object>.json` | your click, reused on `--from` re-runs; `--reclick` to redo |
| `result.json` | the full result |

Every run also appends one row to `logs/locate/results.csv`.

**How to read the numbers:**
- **Click error** (px and mm) measures Claude against your click.
- **Truth error** measures the whole chain against the TCP.
- **Mask centroid offset** is a second, independent check.

## Notes

- **Calibration was done on the unrotated 640x480 frame.** Claude sees a rotated image
  (`camera.rotation_for_claude`). Every pixel Claude returns is mapped back exactly, so the
  rotation choice (-90 or 90) only changes what Claude sees, not the geometry.
- **The lens distortion is large:** up to 87 px at the image corners. The code undistorts
  every pixel. `so101_skills.py::_pixel_to_plane` does not undistort, and must not be used as is.
- **The plane is the cube's top face** (table_z + 25 mm), not its centre. Claude is asked for
  the top-face centre.
- **`table_z_mm` is 0** (as in the classical runs). The hand-eye board suggests about -3.4 mm.
  An error of a few mm in z gives about 1–2 mm horizontally for a steep view.
- **`vision.refusal_fallback: true`** sends requests through the server-side fallback beta.
  Set it to `false` for plain requests.

## Where the files in `assets/` come from

The files are copied by `tools/make_assets.py`. Their sha256 and mtimes are in `assets/calib_manifest.json`.

| File | Source |
|---|---|
| `camera_matrix.npy`, `dist_coeffs.npy` | `~/Downloads/so101_handeye_additions/camera-calibration/so101_handeye_scripts/` (the intrinsics the hand-eye calibration used; *not* the `_standard_5coef` pair) |
| `T_gripper_camera.npy` | same folder, `outputs/T_gripper_camera.npy` (DANIILIDIS, 31 samples) |
| `so101_new_calib.urdf` | `~/Documents/so101/SO-ARM100/Simulation/SO101/so101_new_calib.urdf` |
| `so101_new_calib_kinematic.urdf` | derived from the above, with visual and collision meshes removed so placo loads it without STL files; FK identical (tested) |

`so101_kinematics.py` (JOINT_OFFSETS_DEG) is imported from `~/Documents/so101/SO-ARM100`, as set by
`calibration.kinematics_dir`. Unmodified copies of it, and of the classical pipeline folder, are in `external/` for
teammates (see `external/README.md`).
The code refuses to run if its offsets differ from the ones recorded in the manifest at calibration time.
