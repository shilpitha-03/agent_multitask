# agent_multitask

This project compares two ways to control an **SO-101 robot arm** on the same table-top task: put objects in the right cups.

- **Code-as-policy (agentic).** Claude reads an instruction in plain English, plans, and writes Python code that
  calls a small library of robot skills (`look`, `locate`, `pick`, `place_in`, `verify_in`, …). You approve each
  code block before it runs. Claude reads the output and writes the next step until the task is done. Nothing is
  trained: the skills use the wrist camera, Claude vision, hand-eye calibration and inverse kinematics.
- **Vision-language-action (VLA) policies.** Neural networks trained by imitation on recorded demonstrations. They
  map the wrist-camera image, the joint angles and a language instruction straight to joint commands. There are four:
  XVLA and SmolVLA trained on real demos, and each fine-tuned again with synthetic demos.

`python run_gui.py` opens one window where you choose any of the five and run it on the real arm.

![Counterfactual synthetic demos in the simulated twin](docs/images/sim_demo.gif)

*The simulated digital twin, wrist camera (sped up 2×): scripted demos, with the red and yellow cube positions
swapped across otherwise identical scenes (top: original, bottom: swapped).
Card 5 was fine-tuned on these demos; the code is in [sim/](sim/README.md).*

**The scene:**
- **Objects:** a red cube and a yellow cube (25 mm) and a black pencil sharpener.
- **Cups:** a brown cup (a cardboard tape-roll holder) and a red paper cup with a white scalloped rim.
- **Rule:** the cubes go into the brown cup, and the sharpener goes into the red cup.
- **Camera:** one wrist camera on the gripper, an Innomaker U20CAM.

---

## What `python run_gui.py` opens

A home page with five cards. Click a card, or press 1–5, to open that policy's page. **← Home** (top left) closes the
page and returns here. On every page, **STOP** (or Esc, or Ctrl+C in the terminal) stops the arm where it is, with
torque on, so it holds its position.

![The GUI home page](docs/images/gui_home.png)

| Card | What drives the arm | Needs |
|---|---|---|
| 1 Code-as-policy | Claude writes code against the skill library; you approve each block | Arm, wrist camera, Claude API key |
| 2 XVLA | X-VLA policy trained on the real demos | Arm, wrist camera, GPU |
| 3 SmolVLA | SmolVLA policy trained on the real demos | Arm, wrist camera, GPU |
| 4 XVLA (synthetic demos) | Card 2, fine-tuned further on real + synthetic demos | Arm, wrist camera, GPU |
| 5 SmolVLA (synthetic demos) | Card 3, fine-tuned further on real + synthetic demos | Arm, wrist camera, GPU |

Each card's last line shows whether it is ready ("Linked: ready to run"), camera-only (no checkpoint set), or in
dry-run mode.

---

## Part 1: the agent (card 1, Code-as-policy)

![The Code-as-policy page: Claude's first code block waits for approval](docs/images/gui_code_as_policy.png)

### How it works

1. **You type an instruction** in the chat, for example "pack the cubes into the brown cup and then the sharpener
   to the red cup", "put the yellow cube in the brown cup", or "clear the table". Typos are fine.
2. **Claude gets a system prompt** (`agent/prompts.py`). It describes the world (the objects, the cups, the routing
   rule, the named arm poses, the frame in mm), the response rules, and the documentation of each skill. It also gets
   the robot's state. It does not get an image unless you pass `--send-image`; it sees the scene through the skills.
3. **Claude replies with one or two sentences and exactly one Python code block**, or with `FINISH: <summary>` when
   it is done.
4. **A safety filter checks the code** (`agent/safety.py`). Only `numpy` and `math` can be imported; there are no
   files, no `os`/`sys`/`subprocess`, and no `exec`/`eval`. The code can call only the skills below.
5. **You decide:**
   - **Run on the robot** runs the block.
   - **Reject** asks you why, and the reason goes back to Claude.
   - **Abort task** ends the task.
6. **The block runs.** What it prints, any error, and any note you typed meanwhile are sent back to Claude, which
   writes the next block. Variables and helper functions persist between blocks.
7. **At the end, the GUI asks "Did the robot do what you asked?"** (Yes / No / Skip). Your answer is logged.

**Limits per instruction:** 12 code blocks and 25 Claude vision calls. Both are set in `config.yaml` and can be
changed with `--max-turns` and `--max-vision-calls`.

### The skills Claude can call (`skills/api.py`)

| Skill | What it does |
|---|---|
| `look(pose)` | Moves to a saved pose (`home_look`, `scene`, `search_left`, `search_right`, `verify_*`, `rest`) along a safe path |
| `locate(query)` | Finds an object or cup in the current view and returns its position (mm) and angle. No motion |
| `search(query)` | `locate`, then tries the `scene`, `search_left` and `search_right` views if needed |
| `pick(query)` | Finds the object, cross-checks it, takes a close-up second look, plans, grasps and lifts. Returns `picked`, `missed`, `slipped`, `not found` or `refused: …` |
| `place_in(cup)` | Finds the cup, carries the object there, takes a close-up, and releases 20 mm above the rim |
| `is_holding()` | Reads the gripper jaws. No motion |
| `verify_in(cup, obj)` | Looks into the cup from above and asks Claude whether the object is inside |
| `scene_report(move=False)` | One Claude vision call that lists every object and cup and where they are |
| `go_rest()` | Moves to the rest pose, with torque on |
| `destination_for(obj)` | The routing rule: cubes → brown cup, sharpener → red cup |

**How an object is located:**
1. Claude vision returns the pixel at the centre of the object's top face.
2. The code undistorts that pixel and casts a ray through it, using forward kinematics × the hand-eye calibration.
3. The ray is intersected with the table plane, raised by the object's height. This gives x, y, z in the robot's
   base frame.
4. The result is cross-checked with a colour mask (for the cubes) or a second Claude call (for the sharpener).

The geometry alone is accurate to 4.4 mm on a calibration board. The cups can stand anywhere: the skills find them
with the camera.

### The page, piece by piece

- **Left side:**
  - *Live (as Claude sees it):* the wrist camera, rotated the same way as the images Claude gets.
  - *Last detection:* the most recent annotated detection.
  - The mode badges (LIVE or DRY RUN; you approve every block, or AUTO-RUN), the robot state (what it holds, vision
    calls used), and the red **STOP** button.
- **Chat:**
  - Your instructions and Claude's explanations.
  - The yellow decision bar: run, reject or abort a block; continue or abort after a STOP; and "did it work?".
  - The input line. A message sent while a task runs becomes a note Claude reads with its next turn.
- **Tabs:**
  - **Code:** every block, with its status (waiting for you / running / ran / error / stopped / rejected / refused)
    and its output.
  - **Helpers:** the functions Claude defined, with diffs when it changes them.
  - **Log:** everything printed.

### How it did

`logs/agent/results.csv` holds 32 runs from Dec 6 to Dec 10. Of the 14 live pick-and-place runs Claude finished,
about 9 did everything that was asked. The rest were partial, or refused correctly.

Some examples:
- **"first put the red cube away, then the sharpener, then the yellow cube":** done in 9 blocks.
- **"pack the cubes into the brown cup and then the sharpener to the red cup":** all three objects were verified in
  their cups, in 10 blocks. This was the best run (Dec 8).
- **Correct refusals:** the agent refused when a cup was out of reach, when the sharpener was too close to a cup, and
  for "close the gripper", which no skill does.

The known failure modes are listed in `docs/FAILURE_AUDIT_AND_PROPOSED_FIXES.md` and in `docs/DEMO_GUIDE.md`
("What can go wrong"). They include:
- cups near the 345 mm reach limit;
- the arm sagging 12–19 mm at full reach;
- the red cube and the red cup being confused;
- an object less than about 7 cm from a cup being refused.

### Logs

Each instruction writes a folder `logs/agent/<stamp>_<instruction>/` with:
- the system prompt;
- every request and response (`turn_NN_*.json`);
- every code block and its output (`code_NN.py`, `output_NN.txt`);
- token usage, the result, and every camera image with its annotation (`skills/`).

Each run also adds one row to `logs/agent/results.csv`.

The same agent runs without the GUI: `python run_agent.py "put the yellow cube in the brown cup"` (see Commands below).

---

## Part 2: the four VLA policies (cards 2–5)

![A VLA policy page (SmolVLA)](docs/images/gui_policy_page.png)

### The task the data was collected for

All four policies learned the same three tasks, with one instruction each, from the wrist camera only, at 30 fps:
- "Pick up the red cube and place it in the brown cup."
- "Pick up the yellow cube and place it in the brown cup."
- "Pick up the pencil sharpener and place it in the red cup."

The task box offers these three as presets (in lowercase). The policies only know these tasks, and the layout of the
demos: the objects on their spots, the cups where they were.

### Data and models

| Card | Model (checkpoint) | Trained on | Notes |
|---|---|---|---|
| 2 XVLA | [asma-4a/xvla_so101_sharpener_cube_v2](https://huggingface.co/asma-4a/xvla_so101_sharpener_cube_v2) | Real demos: [shilpitha-03/so101_sharpener_cube_lang](https://huggingface.co/datasets/shilpitha-03/so101_sharpener_cube_lang) | The camera name mapping (`rename_map`) is assumed from the cotrain XVLA |
| 3 SmolVLA | [shilpitha-03/smolvla_sharpener_cube](https://huggingface.co/shilpitha-03/smolvla_sharpener_cube) | Real demos: [shilpitha-03/so101_sharpener_cube_lang](https://huggingface.co/datasets/shilpitha-03/so101_sharpener_cube_lang) | From `lerobot/smolvla_base`, 15,000 steps |
| 4 XVLA (synthetic demos) | [shilpitha-03/xvla_so101_sharpener_cube_cotrain](https://huggingface.co/shilpitha-03/xvla_so101_sharpener_cube_cotrain), step 15,000 | Real + synthetic: [shilpitha-03/so101_sharpener_cube_cotrain](https://huggingface.co/datasets/shilpitha-03/so101_sharpener_cube_cotrain) (324 episodes) | From card 2's model |
| 5 SmolVLA (synthetic demos) | [vanil1/smolvla_sharpener_cube_synth](https://huggingface.co/vanil1/smolvla_sharpener_cube_synth) | The real demos twice + the synthetic demos [vanil1/so101_sharpener_cube_lang_synth](https://huggingface.co/datasets/vanil1/so101_sharpener_cube_lang_synth) (about 51% of the frames real) | From card 3's model, 20,000 more steps. Not validated on the robot before it was linked |

**Datasets:**
- **Real:** [shilpitha-03/so101_sharpener_cube_lang](https://huggingface.co/datasets/shilpitha-03/so101_sharpener_cube_lang),
  125 episodes and 82,054 frames, recorded on this arm.
- **Synthetic:** [vanil1/so101_sharpener_cube_lang_synth](https://huggingface.co/datasets/vanil1/so101_sharpener_cube_lang_synth),
  240 episodes and 168,472 frames (216 for training, 24 for validation). They were made in a simulated digital twin
  of the scene and are counterfactually balanced: the red and yellow cubes swap places in otherwise identical scenes,
  so the policy can't tell the colours apart by position.

  ![One counterfactual group in the simulated twin: original scene (top) and the same scene with the cubes swapped (bottom), one column per instruction](docs/images/sim_demo.gif)

**Where the files are on this machine:**
- Cards 2 and 3 load straight from Hugging Face, which caches them in `~/.cache/huggingface/hub`.
- Cards 4 and 5 load local copies in `~/Documents/so101/final_demo/checkpoints/`, outside this repo:
  - Card 4: the cotrain repo keeps the model in a subfolder, which the runner can't load from Hugging Face.
  - Card 5: two fields its LeRobot version doesn't know were removed from its `config.json`.
- The comment above card 4 in `policies.yaml` gives the download command. Card 5 is a full download of its repo.

### The page, piece by piece

- **Header:**
  - the policy's name and its checkpoint;
  - a status chip: Connecting / Loading the policy / Ready / RUNNING / GOING TO REST / Camera only / Error;
  - the mode badge: LIVE, DRY RUN or camera only.
- **Camera: wrist:** the live wrist image, rotated as in the training demos (640 high × 480 wide).
- **Task:** the language instruction. Pick a preset or type your own.
- **Time limit:** the episode stops after this many seconds (5–600, 60 by default).
- **Start policy:** runs the policy in a loop at 30 steps per second: camera image + joints + task in, joint targets
  out. It is enabled once the model has loaded.
- **STOP (Esc):** ends the episode. The arm holds where it is.
- **Go to rest:** moves the arm slowly (20°/s) to the `rest` pose. The gripper stays as it is, so a held object stays
  held. The gripper rises at least 60 mm above the table before travelling. If no safe path exists, the arm doesn't
  move.
- **Log:** loading messages, episode progress (time, steps, Hz) and errors.

How to link a policy, change a checkpoint, or write your own runner: [docs/GUI_POLICIES.md](docs/GUI_POLICIES.md).

---

## Part 3: the simulation (synthetic demos for card 5)

[sim/](sim/README.md) holds the code behind card 5's synthetic demos:
- **Twin:** a digital twin of this scene in Isaac Sim 6.2 / Isaac Lab 3, built on LeIsaac.
- **Data:** the counterfactual demo generator and its audit.
- **Training:** the fine-tuning set-up.
- **Evaluation:** a closed-loop A/B evaluation in the twin.

Result in the twin: fine-tuning on the synthetic demos did **not** make the policy pick cubes by colour. Both card 3
and card 5 still choose by position. Nothing in `sim/` has been validated on the physical robot.

---

## Set up and run the GUI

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

The agent also needs the named poses in `poses.yaml`. Record them with `tools/pose_arm.py` (step 8 under Commands).

**3. Enter your API keys.** Set them in your shell only. The code never writes them to a file or a log.
- **Claude** (only needed for card 1): use an API key from https://platform.claude.com/settings/keys. Signing in to
  Claude Code with `/login` does **not** give this code an API key.
  ```bash
  export ANTHROPIC_API_KEY=sk-ant-...      # or sign in once with: ant auth login
  ```
  Only Anthropic's API is supported. The models are set in `config.yaml` (`claude-sonnet-5-5` by default), or with
  `--model`, `--effort` and `--vision-model`.
- **Hugging Face** (only needed for private checkpoints):
  ```bash
  hf auth login                            # or: export HF_TOKEN=hf_...
  ```

**4. Connect the policies.** In `policies.yaml`, each VLA card has:
- a `checkpoint`: a Hugging Face repo id or a local `pretrained_model/` folder;
- a `rename_map`: maps the wrist camera to the image key the policy was trained with.

All four are filled in already. On another machine, download cards 4 and 5 first (see above), then fix their paths.
A card whose `checkpoint` is `null` shows the camera only.

**5. Run.** Go from safe to live:
```bash
python run_gui.py --check                    # what is set up; opens no hardware
python run_gui.py --dry-run --fake-camera    # click through every page: no robot, no camera, no model
python run_gui.py --dry-run                  # real camera + joints; the policy (or Claude) runs; nothing moves
python run_gui.py                            # live: the arm MOVES
python run_gui.py --policy claude --instruction "clear the table"   # skip the home page
```
For the first live run of a policy, set `max_relative_target: 10` in `policies.yaml`: it caps each joint's move per
step. Start with the arm near rest, and keep a hand on the power switch.

**Offline tests** (no robot, no camera, no API):
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

---

# Reference: the command-line tools, calibration and geometry

How this repo was built up, step by step (see `PLAN.md`): locating a cube with Claude vision, then the skill library,
then the agent, then the GUI. The tools from each step still work.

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
