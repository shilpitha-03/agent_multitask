# PROJECT_CONTEXT.md: agent_multitask (SO-101 code-as-policy agent)

This file gives a new teammate, or their Claude Code agent, the context behind this repo. It covers
the task, the hardware setup, how the code is organised, the decisions made and why, the safety
rules, and where the work stands. Read it before changing anything.
`README.md` has the commands. `PLAN.md` has the original milestone plan.
`docs/FAILURE_AUDIT_AND_PROPOSED_FIXES.md` has the failure analysis and the changes proposed next.
`docs/BEHAVIOUR_SWITCHES.md` describes the Dec 9 behaviours (IK starts, pick from sightings, smaller wrist turns, jaw
clearance check, narrower opening). Each one can be switched off in `config.yaml` → `behaviour:`.

---

## 1. What this is

A **code-as-policy agent** for a LeRobot **SO-101** arm (5 joints plus a gripper) with a wrist camera.
It is in the style of CaP-X.

- An operator types an instruction in English. For example: *"first put the red cube away, then the sharpener, then the yellow cube"*, or *"clear the table"*.
- Claude (the agent model, default `claude-sonnet-5-5`) writes a short **Python** block that calls the robot's
  skill functions (`skills/api.py`).
- The block is safety-checked, shown to the operator (y/N), and run on the real arm.
- What it printed, any error, and the robot state go back to Claude. Claude writes the next block or answers
  `FINISH: <summary>`.

**The task.** Small objects lie on a table in front of the robot. Each goes into its destination cup:

| Object | Destination |
|---|---|
| red cube (25 mm) | brown cup |
| yellow cube (25 mm) | brown cup |
| pencil sharpener (black, 35 × 20 × 12 mm) | red cup |

- The **brown cup** is a brown cardboard tape-roll holder. It has no bottom and sits flat on the table.
- The **red cup** is a red paper cup with a white scalloped rim.
- Since Dec 8 the cups can stand anywhere on the table: the skills find them with the camera. Both rims are
  50 mm high; the brown cup is 80 mm across (the red cup's diameter is still to be confirmed).
- A cup the arm cannot reach is skipped and reported (with how far to move it); the object is not picked up.
- Ordered, multi-object instructions are supported, and Claude must do the objects in the order given.

**Status (Dec 2026).**
- Milestones M0 (a reliable pick), M1 (the skill library) and M2 (the orchestrator) are done.
- M3 (tests and docs) is partly done: 113 offline tests pass (`test_kinematic_urdf_matches_original` also needs
  the original URDF, which is not on every machine).
- On Dec 6 the first full real run of the ordered 3-object task succeeded. All three objects were verified in
  their cups and the arm ended at rest.
  - Log: `logs/agent/20261206_011858_first_put_the_red_cube_away__then_the_sh/`.
- The known weak points are reaching far out (the cups are near the edge of reach) and getting into poses with no
  way out. See the audit doc.

---

## 2. Hardware and the folders this repo depends on (not in the repo)

The repo **imports and wraps** existing code; it never modifies it. Unmodified copies of the two code folders are in
`external/` (see `external/README.md`). On a new machine, set `calibration.kinematics_dir: external` and
`calibration.classical_dir: external/so101_handeye_scripts`. Also fix these ids and ports in `config.yaml`:

| What | Where (on the original machine) | config.yaml key |
|---|---|---|
| Classical pipeline: `pick_place.py` (`Arm`, `Planner`, `Stopped`), from an earlier assignment | `~/Downloads/so101_handeye_additions/camera-calibration/so101_handeye_scripts` | `calibration.classical_dir` |
| FK/IK: `so101_kinematics.py` (JOINT_OFFSETS_DEG, placo IK) | `~/Documents/so101/SO-ARM100` | `calibration.kinematics_dir` |
| LeRobot servo calibration json | `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json` | `robot.calibration_dir`, `robot.id` |
| Follower serial port | `/dev/ttyACM0` | `robot.port` |
| Leader arm (only for posing by hand) | `/dev/ttyACM1` | `robot.leader_port` |
| Wrist camera (Innomaker, 640×480 raw) | `/dev/video4` | `camera.device` |

The camera calibration copies in `assets/` are the intrinsics, the hand-eye transform (`T_gripper_camera.npy`) and the URDF.
`README.md` → "Where the files in assets/ come from" records their sources, and `assets/calib_manifest.json` records
their hashes.
- The code **refuses to run** if the joint offsets in `so101_kinematics.py` no longer match the manifest, because
  the hand-eye calibration would then be stale.
- **The hand-eye and intrinsics belong to the original arm and camera.** A different arm or camera mount needs its
  own calibration.

**Software.**
- Conda env `lerobot`. Packages added to it: `anthropic` (SDK 2.17) and `PyQt5` (5.15, only for `run_gui.py`;
  the env's OpenCV is headless, so the two Qt builds don't clash).
- Credentials: `ant auth login` or `ANTHROPIC_API_KEY`. The key is never written to any file or log.

**Running the tests on this machine.** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests`. Without the
env var, the ROS Jazzy plugins on PYTHONPATH crash pytest.

---

## 3. Code map

```
run_agent.py            entry point: the agent loop (MOVES THE ARM unless --dry-run)
run_gui.py              demo GUI (MOVES THE ARM unless --dry-run): home page -> Claude API (the agent loop in a
                        window: camera, chat, code) or an XVLA / SmolVLA page (policies.yaml, docs/GUI_POLICIES.md)
policies.yaml           the home page's five policies: runner, checkpoint, cameras (not linked yet: camera only)
gui/
  app_window.py         home page + one page at a time; home_page.py: the policy cards
  policy_page.py        a learned policy's page: camera feed, task, Start / STOP; PolicyWorker drives the runner
  policy_runner.py      PolicyRunner interface, camera-only / dry-run runners, policies.yaml, --check;
                        lerobot_runner.py: reference LeRobot runner (not yet run on the robot)
  console.py            GuiConsole: same interface as skills/console.py; STOP button / Ctrl+C, prompts as buttons
  worker.py             AgentWorker thread: opens the Session, runs Orchestrator.run() per chat instruction
  main_window.py        camera (stream.snapshot()) | chat + decision bar | Code / Helpers / Log tabs
  code_panel.py         code blocks with status + output, Python highlighting; helpers.py: functions Claude
                        defines in its blocks and diffs between their versions
agent/
  orchestrator.py       turn loop: Claude call (streaming, adaptive thinking, prompt caching) -> parse
                        -> safety check -> operator y/N/a -> exec with a line tracer (Enter/Ctrl+C stops)
                        -> feedback. Logs everything to logs/agent/<stamp>_<instruction>/ + results.csv.
                        Optional GUI hooks: events(kind, data) at each step, add_note() for operator notes
  prompts.py            system prompt: world description, response rules, task rules, skill docs
                        GENERATED from skills/api.py signatures + docstrings (they cannot drift)
  safety.py             AST filter for generated code: only numpy/math imports, no os/sys/subprocess/
                        open/eval/exec/getattr, no names with "__", no global/nonlocal
skills/
  api.py                THE SKILLS Claude calls: look, locate, search, pick, place_in, is_holding,
                        verify_in, scene_report, go_rest, destination_for
  motion.py             planning on top of pick_place.Planner: plan_pick, plan_rise/_rise_to,
                        safe_joint_path (table + cup clearance), plan_place_cup, run_steps, tcp_report
  perception.py         ClaudeDetector: prompts + JSON schemas for detection, verify, scene report
  geometry.py           camera model, pixel -> undistort -> ray -> table-plane intersection, kinematics loader
  session.py            Session (shared state: arm, camera, detector, console, budget, logs), DryArm
  arm.py / hardware.py  attach to the follower (via pick_place.Arm), read-only joint reads, camera
  console.py            one stdin reader thread + SIGINT flag (Enter / Ctrl+C = stop)
  stream.py             live wrist-camera window (ffplay fed raw frames through a pipe; snapshot() for the GUI)
tools/
  pose_arm.py           pose the arm by hand / leader; save named poses and cup positions to poses.yaml
  skill.py              run skills one at a time from the command line (y/N before motion)
  pick_cube.py          M0 standalone pick tool; locate_cube.py: M-1 vision-only check
config.yaml             everything tunable (objects, cups, routing, motion, agent, vision)
poses.yaml              recorded poses + cup positions (written by tools/pose_arm.py)
tests/                  offline tests with fake arm / fake camera / fake Claude (no hardware, no API)
logs/                   real run logs (agent runs, skill runs, locate runs) kept as experiment records
```

### How a pick → place works

1. **`look(pose)`** moves to a saved camera pose.
2. **`pick(name)`**:
   1. Claude vision returns the object's top-face pixel, a box and an angle (strict JSON).
   2. The pixel is mapped back to the raw frame and undistorted, turned into a ray, and intersected with the
      plane z = table + object height. This gives xy in the base frame.
   3. A cross-check runs: a colour mask for the cubes, two Claude calls that must agree for the black sharpener.
   4. The arm moves to a close-up second look above the object and locates it again. This fixed a 2 cm
      miss in M0.
   5. `plan_pick` (pick_place.Planner, IK error ≤ 3 mm, tilt ≤ 35°) plans: rise, approach, descend, close, lift.
   6. The jaw reading is checked after closing: below `miss_below` means "missed".
   - If the object is not seen, `pick` searches the `search.poses` (scene, search_left, search_right).
   - Before anything moves, `pick` refuses an object that is inside or against a cup the camera has seen, and
     (`pick(obj, into=cup)`, default the routing table) checks that the destination cup can be reached from the
     lift pose. If it can't, the object is not picked up: "refused: cannot reach the <cup> at (x, y) mm, R mm from
     the robot's base axis (...). Ask the operator to move it about N mm closer ...".
3. **`place_in(cup)`** finds the cup: its latest sighting (`scene_report`, `locate`, an earlier close-up) if it is
   younger than `cups.max_sighting_age_s`, else a `search()` for it. It plans the whole place with
   `plan_place_cup` (20 mm release clearance over the rim, tilt up to 45°); if that fails it refuses with the same
   "cannot reach" message, still holding, nothing moved.
   - After the transfer it measures the real TCP (the **sag correction**) and takes a **close-up look at the cup**
     from just above it (`cups.closeup`). It re-plans the drop at the close-up position with the sag
     subtracted. A close-up more than `cups.max_correction_mm` (40) from the earlier sighting: refuse and hold;
     calling `place_in` again aims at the close-up sighting.
   - The rim height matters for the camera estimate: a 28 mm rim error moved the estimated cup centre by
     30 mm from the scene pose and over 100 mm from home_look.
4. **`verify_in(cup, obj)`** moves the gripper to just above the cup (where it was last seen) and asks Claude a
   yes/no question with a confidence. The recorded verify pose is only a fallback.
5. **`scene_report(move=True)`** at the start and end of a task gives a whole-table view.

---

## 4. Safety rules (do not relax without the team agreeing)

- **The arm is only moved by a human at the robot.** AI agents (Claude Code) must never run anything that moves
  the arm, opens the camera, or calls the Claude API on their own. The offline tests use mocks and saved captures.
  - Commands that move the arm: `run_agent.py` and `run_gui.py` (except `--dry-run`), `tools/skill.py`,
    `tools/pose_arm.py`, `tools/pick_cube.py`.
- **Never import `so101_pose_provider`**: it disables torque on import and the arm falls.
- **Ctrl+C or Enter during motion**: stop sending commands and **hold position with torque on**. Never disable
  torque on a stop, because the arm would fall. `python tools/pose_arm.py --release` turns torque off, with
  someone supporting the arm.
- **The classical pipeline, the Assignment 1 folders and the LeRobot checkout are read-only.** Import and wrap
  them; never edit them.
  - Only small files (the URDF and calibration results) are copied into `assets/`, and each copy's source is
    recorded.
- **Generated code is filtered** (agent/safety.py) and runs in a restricted namespace: no os, subprocess, files or
  imports beyond numpy and math.
- **The API key comes only from the environment or the `ant` login**, and is never written anywhere.
- **Any install** goes into the `lerobot` env only, and is listed in the README before it is run.

---

## 5. Decisions made and why

**Vision and perception**

| Decision | Why |
|---|---|
| Claude vision for detection, with the geometry done in our code (pixel → ray → plane) | Claude points at the object, and calibrated geometry turns that into millimetres. The geometry chain alone re-locates the hand-eye board to 4.4 mm mean error |
| The image is rotated −90° **only** for Claude; geometry uses the raw frame | The calibration was done on the raw 640×480 frame. Every pixel Claude returns is mapped back exactly |
| A close-up second look before grasping | The first look from home_look had about 2 cm of error at the edges of the view. The close-up corrects 11–13 mm on real runs |
| Cubes cross-checked with a colour mask; the sharpener with two Claude calls (`double_call`, ≤ 8 mm apart) | A black object can't be colour-masked reliably |
| Claude must **never pick a "best match"** | On Dec 6 a white eraser was picked as "the sharpener" at confidence 0.6. Now: the detector returns `reasoning` and `matches_description`, gets a list of the other objects, and a per-object `min_confidence` applies (sharpener 0.7). Below that the object counts as "not found" and `pick` keeps searching |
| `pick` searches the search poses when the object is not in view | home_look does not cover the whole table. On Dec 6 the sharpener was only visible from search_left |

**Motion**

| Decision | Why |
|---|---|
| Always open the gripper fully (100) to pick | Operator rule: fewer jaw-tip collisions with the object |
| Release over a cup with the gripper at 40, with the object bottom 20 mm above the rim | Clears the rim even with some position error |
| Place allows tilt up to 45°, with the jaw-level check off | The cups are about 361 mm out, near the 345 mm planner limit measured from the pan axis. A vertical gripper can't get above them |
| Sag correction in `place_in` | At about 360 mm reach the arm sags 12–16 mm (and 4–7 mm short and sideways). On Dec 6 a cube missed the cup because of this. After the correction, 3/3 drops landed |
| Leaving the current pose is never blocked by clearance rules, and IK is seeded from the verify pose | On Dec 6 the arm got stuck at verify_brown_cup ("no safe path" from every motion), because the sagged pose sat below the clearance the planner demanded |
| The cups are obstacles at their latest sighting (80 mm diameter while a diameter is not measured) | So transfers don't sweep through a cup |
| Cups anywhere: place at the latest sighting, then re-aim from a close-up just above the cup (object bottom 40 mm over the rim) | Dec 8 operator request. Offline, the whole rim is visible from that height everywhere in reach; higher views lose it |
| An unreachable destination cup is checked before picking | So the arm never holds an object it cannot put away. Claude skips that object and reports it |
| `table_z_mm = 0` | All classical runs used 0. The evidence for −3.4 / −5.3 mm is noted in config.yaml |

**Agent loop and operator interface**

| Decision | Why |
|---|---|
| Skills never ask the operator questions; Claude sees the outcomes as return values and printed lines | The agent must reason by itself. The operator only confirms code blocks (or uses `--no-confirm`) and can stop the arm |
| `scene_report(move=True)` at the start and end, then `go_rest()` | So Claude knows the table state and the run ends at a safe pose. Asked for after the arm didn't return home |
| A vision budget per instruction (25 calls), and a 12-turn cap | Cost and runaway limits |
| A live camera **window** (ffplay), not a localhost web stream | Operator preference |

**Poses and grasp settings**

| Decision | Why |
|---|---|
| Poses are recorded by hand (`tools/pose_arm.py`, `s NAME`; `cup NAME` records the cup centre and rim height) | Reliable and quick. The rest pose ≈ home_look |
| Sharpener grasp: across the narrow 20 mm side at half its height (raised to 8.8 mm by the code: the jaw tips are 6.3 mm below the TCP) | Measured dimensions plus the operator's choice |

---

## 6. Measured numbers worth knowing

**Arm**
- TCP = `gripper_frame_link`, on the fixed jaw's inner face. The jaw tips are 6.3 mm below it.
- Pan axis at x ≈ 38.8 mm. The planner limits reach to 60–345 mm from the pan axis.
- A wrist-flex limit of about 96° blocks rising straight up from low poses with a vertical gripper.

**Gripper (0–100 scale)**
- Fully open = 100. Open 40 ≈ 90 mm gap.
- An empty close reads **2.5–2.8**.
- Holding a cube reads **3.1–3.9**. Holding the sharpener read 3.1.
- `miss_below` is 3.0 for the cubes and 2.9 for the sharpener (a guess). **The margins are thin.**

**Accuracy**
- Grasp-pose tracking error: 1–3 mm.
- Sag over the cups: 14–16 mm down, about 5 mm short. At the verify poses: up to 19 mm.

**Cups (config.yaml, Dec 8)**
- Rims 50 mm high (both). Brown cup 80 mm across; red cup diameter to be confirmed (80 mm assumed).
- poses.yaml still has the Dec 5 recordings (brown (361.7, 54.7) rim 77.6, red (361.4, −21.6) rim 79.3). The
  config rim heights override them; the recorded positions are only a fallback before the camera has seen a cup.

**Cost and time of the Dec 6 run:** 9 code blocks, 18 vision calls, 273 s.

---

## 7. Operator preferences to respect

- Explain **why** for every command you ask the operator to run.
- Don't keep asking for calibration or diagnostics runs. Use the logs first.
- Picking must always open the gripper fully.
- Never pick a distractor; it's fine to report "not found".
- Instructions given in order are followed in that order.

---

## 8. Open items

1. **Try cups-anywhere on the robot** (dry run first): cups at different spots, one out of reach (it must be
   skipped and reported, nothing picked). Watch the close-up corrections in the log.
2. **Confirm the red cup's outer diameter** (the Dec 8 answer read "5") and measure the inner diameters
   (`containers.*.inner/outer_diameter_mm`).
3. **Measure the gripper reading while holding the sharpener**, and set its `miss_below`.
4. **Decide on, and implement, the proposed fixes** in `docs/FAILURE_AUDIT_AND_PROPOSED_FIXES.md`.
5. **Finish M3:** replay tests from the real logs, and a README troubleshooting table.
