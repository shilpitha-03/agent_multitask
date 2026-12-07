# PLAN v2: finishing the SO-101 code-as-policy agent

Status: **Approved. Milestone 0 implemented (offline-tested); waiting for your hover / pause-before-close results before M1.** Answers recorded in §6.
Milestone 0 done (Dec 5): pick works with the close-up second look (12 mm correction, jaw 3.6). Milestone 1 implemented (skills/console.py, motion.py, session.py, api.py, tools/skill.py, pose_arm 'cup NAME'); offline tests pass; waiting for the hardware check. Not done yet: tools/propose_look_poses.py (optional).
Milestone 2 implemented (agent/safety.py, prompts.py, orchestrator.py, run_agent.py; 80 offline tests with a scripted fake Claude); waiting for cups to be recorded + the skill.py hardware check, then run_agent.py --dry-run.
The earlier exploration plan (inventory of the classical pipeline, calibration findings, old
questions Q0 to Q14) has moved to [docs/PLAN_v1_exploration.md](docs/PLAN_v1_exploration.md).
Its calibration and geometry findings still apply and are not repeated here.

Abbreviations: `S` = `~/Downloads/so101_handeye_additions/camera-calibration/so101_handeye_scripts`
(read-only). `PP` = `S/pick_place.py`. `PPS` = `S/pick_place_search.py`.

---

## 0. What the logs say (read before approving)

| Log | Result |
|---|---|
| `logs/locate/*` (3 runs: red cube, 2 × yellow cube) | Claude found the cube every time. Yellow cube at (202.6, 29.2) mm; the colour mask agrees to 0.4 mm and gives 25.7 × 25.3 mm. No `results.csv`: no run reached the click or truth step. |
| `logs/pick/20261205_174357_yellow_cube` | **The only executed pick ended `missed`.** Detect (202.9, 29.3) mm; mask diff 0.6 mm; plan OK at tilt 0°. TCP at the grasp was (184.4, 28.2, 12.5) mm, offset 18.5 mm toward the fixed jaw. After closing, the jaw read **3.9**, below the miss threshold of `closed + 3 = 5`. |

The perception is consistent. The grasp is not yet shown to work. Either the jaws missed the
cube, or they held it and 3.9 is simply the reading for a 25 mm cube, which would mean the
threshold is wrong. The Nov 5 classical logs also show repeated `gripper closed fully (2.6): the cube was missed`.
**Q1 in §6** asks what really happened. I propose **Milestone 0** to settle this before any
agent work (§5).

### 0.1 Milestone 0: offline analysis of the shared miss (classical and ours)

| Suspect | Finding | Verdict |
|---|---|---|
| Settings shared with the classical runs | Shell history: `--table-z-mm 0 --cube-size-mm 25` (once 27), gripper/jaw defaults (open 40, closed 2, clearance 6, fixed-jaw offset 0, jaw axis auto). Same as `pick_cube.py`. Classical Oct 27 to Nov 5 logs: ~8 `CUBE PICKED`, ~20 `cube was missed` (empty-close jaw 2.6 to 2.8; ours 3.9). | shared, as you said |
| Jaw-axis sign | URDF meshes: the moving jaw opens toward **−x** of `gripper_frame_link` (= `jaw_axis_from_urdf`). The URDF fixed jaw, **projected into the real wrist image** through FK + hand-eye, lands on the real white fixed jaw; the open moving jaw lands near the second white part. | consistent, **not the cause** |
| TCP definition | `gripper_frame_link` lies on the **fixed jaw's inner face** (mesh: fixed jaw spans x 0 to 12 mm), centred across the 14 mm jaw width; the tips reach **6.3 mm beyond** it along its z. Hand-eye, locate and grasp all use this frame with `tip_offset 0` (same in classical `run()`). So `fixed_jaw_offset_mm = 0` is right. | consistent |
| 18.5 mm offset | = 12.5 (half cube) + 6 (clearance). The fixed jaw comes down 6 mm outside the near face; the far face is 31 mm from the TCP. Gripper 40 ≈ +40° on the URDF joint if 0..100 maps linearly onto the 128.5° calibrated range → **jaw gap ≈ 65 mm** (mesh), so the open moving jaw clears the far face by ~34 mm. Only a **> 6 mm error toward the fixed jaw** puts the fixed jaw on top of the cube (pushes or tips it); ~20 mm lateral or ~34 mm the other way is needed to miss outright. | 6 mm margin is thin vs a 4 to 8 mm geometry floor |
| table_z | Pencil-tip FK check (`fk_board_20261022_164450.json`, 3 cm tip, re-evaluated): board surface at **z = −5.3 mm** (sd 0.5, xy rms 1.9 mm) in the grasp FK frame. The camera chain says −3.4. The colour-mask size of the cube fits **0** best (25.7 mm at 0, 26.8 at −3.4, 27.4 at −5.3, 27.9 at −7, if the cube is 25.0 mm). On the missed capture the located cube moves 6.4 mm (away from the camera) between 0 and −7. | open: **the hover test decides** |
| Servo tracking | LeRobot runs the follower at a low position gain (P = 16 by default), so under gravity the joints stop short of the goal. Never measured at the grasp pose. | **new suspect**; M0 prints commanded vs measured TCP |
| Claude vs mask | Agree to < 1 mm, but both use the same ray, plane and FK, so they share any geometry error (your point). | doesn't rule out geometry |

M0 code: `pick_cube.py --hover-only [--hover-mm] [--table-z-mm 0 -3.4 -7]` (one capture, one Claude call,
one hover per table_z, closed jaws, prints the target and commanded vs measured TCP);
`--pause-before-close` (Enter = close, u = back up, q = exit holding); jaw readings after close and lift;
`pose_arm.py` `g` / `o [N]` / `c [N]` / `--save NAME` / `s NAME` → `poses.yaml`.
Tests: `tests/test_pick_cube.py` (hover IK within 1 mm, return to the look pose, no joint jumps, pause →
close / back up, missed vs held jaw logic) on the saved capture with a fake arm.

---

## 1. Inventory and what each milestone reuses

### 1.1 Project (`agent_multitask/`)

| File | Contents (verified) | Reused by |
|---|---|---|
| `config.yaml` | robot, camera, calibration paths, `workspace.table_z_mm`, `objects` (red cube, yellow cube, sharpener TODO), `vision` | all; extended in M1 |
| `skills/settings.py` | `load_config()`, `find_object()` | all |
| `skills/geometry.py` | `rotate_image`, `raw_to_rot`/`rot_to_raw`, `CameraModel` (undistort, ray to plane, `T_base_cam`), `load_kinematics()` (offset check vs manifest) | M1 perception/motion |
| `skills/perception.py` | `Detection`, `ClaudeDetector` (strict JSON, retry, refusal fallback, rescale), `parse_detection`, `locate()` (plane at top face, Claude yaw + mask yaw), `refine_with_mask()`, `pixel_to_base()`, `draw_detection()` | M1 `locate/search/pick/scene_report/verify_in`; prompts generalised |
| `skills/hardware.py` | `read_joints()` (read-only bus, torque untouched), `Camera` (V4L2 640x480, flush, context manager) | M1 session, dry-run joints |
| `skills/arm.py` | `attach_follower()` (no torque drop on connect, returns `PP.Arm`) | M1 session |
| `tools/pick_cube.py` | `Stop` (stdin + SIGINT), `planner_args()` (PP defaults + overrides), `plan_pick()` (rise, approach, descend, close, lift: mirrors `PP.Planner.plan` pick half), `put_back_steps()`, `run_steps()` (gripper miss/slip checks), CSV log | logic moves into `skills/motion.py` + `skills/api.py`; tool becomes a thin wrapper |
| `tools/locate_cube.py` | perception accuracy CLI (click label, `--truth`, repeats, model compare) | kept unchanged |
| `tools/pose_arm.py` | by-hand posing (default), `--leader`, `--release`, `t` (TCP), `s NAME` (saves to `logs/poses.yaml`) | gets `--save NAME` writing `poses.yaml` |
| `tests/` | 28 offline tests: geometry, hand-eye chain (4.4 mm mean), perception parse/mocks/synthetic locate | extended in M3 |
| `so101_skills.py` | your skeleton (GroundingDINO, no undistortion, placeholder constants) | names and docstring style only; not imported |

### 1.2 Classical pipeline (read-only, imported)

| Symbol | Use |
|---|---|
| `PP.Arm` (`q6`, `send`, `hold`, `move(path, speed, stop, until=…)` with collision/lag stop, `wait_still`, `release`, `disconnect`) | every motion (via `attach_follower`) |
| `PP.Planner` (`segment`, `line`, `jaw_h`, `jaw_level_mm`, `tilt_azimuth`, `check`), `R_grasp`, `MIN_TABLE_CLEAR_MM`, `REACH_MM` | `pick` (as now) and `place_in` (cup variant, §3) |
| `PP.Planner.plan` place half | template for `place_in`: `place_points` with cube centre = TCP + jaw_h·(half − d_fixed), lower, open, back-off, retreat |
| `PP.verify_on_tray` | idea for `verify_in`: wait still, flush frames, look from the retreat pose, vote, return PASS/FAIL/UNSEEN, save annotated image |
| `PP.lock_targets` | idea: several detections, median, jitter limit. With Claude that is 2 calls, not 12 frames (the "double-call" cross-check) |
| `PP.StopControl` | pattern for the single stdin reader. It can't be used directly: it calls `cv.waitKey`, which raises in the headless `lerobot` cv2 (checked) |
| `PPS.ViewLibrary` (`load_or_build`, `scan_plan`, `best_view_for`), `PPS.safe_path`, `PPS.joint_limits_lerobot`, `PPS.in_workspace` | `search`: **the fast sweep (`SweepWatcher` + `move(until=…)`) relies on 30 Hz colour detection and is unusable with a 3.5 s Claude call**. Reused: the view library / cover set to *propose* look poses, `safe_path`'s "raise a via-pose if the joint path dips" rule, joint limits. `ViewLibrary` caches into `./view_cache/` relative to the cwd, so it writes into our project, never into `S` |

---

## 2. Final skill API (`skills/api.py`)

Conventions (repeated in every docstring, because the docstrings are the model's documentation):
- **Frame:** robot base frame. x forward, y left, z up. **Units:** millimetres and degrees in everything the model sees.
- **Output:** every skill prints exactly one line `[skill] result …` (plus `[DRY-RUN]` when applicable) and returns plain data (str/bool/dict).
- **No prompts inside skills.** Stop (Enter or Ctrl+C) makes the arm hold where it is and raises `SkillStopped`. Hardware or planning faults raise `SkillError`; the arm keeps holding. The orchestrator catches both.
- Object and container names are matched with `find_object()` (aliases: "sharpener", "brown cup", "cardboard holder", …).

| Function | Returns | Notes |
|---|---|---|
| `look(pose_name="home_look") -> dict` | `{"pose", "joints_deg", "tcp_mm"}` | Moves along a safe joint path (TCP ≥ table + 60 mm, raised via-pose if needed, cups as obstacles, a held object counted below the TCP). Poses come from `poses.yaml`. |
| `locate(query) -> dict` | `{"found", "name", "xyz_mm", "yaw_deg", "confidence", "check": {"method", "ok", "diff_mm"}, "image", "reason"}` | Fresh frame from the current pose, current Claude perception. `xyz_mm` is the top-face centre. `check.method` per object: `mask` (cubes), `double_call` (sharpener, cups), `none`. Result cached with the joints, so a `pick` right after reuses it instead of calling Claude again (valid only if the joints moved < 0.5° and it is < 60 s old). |
| `search(query, poses=None) -> dict` | `locate()` dict + `"pose"`, `"poses_tried"` | Current view first, then `poses` (default `config.search.poses`, in pan order). Stops at the first `found` with `check.ok`. Stop-and-look; no sweep. |
| `pick(query) -> str` | `"picked"`, `"missed"`, `"slipped"`, `"refused: <why>"`, `"plan failed: <why>"`, `"not found"`, `"already holding <obj>"` | Fresh locate (or the cache) → cross-check → `plan_pick` (from pick_cube) → execute → gripper checks. Leaves the object lifted at the lift pose. Same refusal rules as pick_cube (`max_disagree_mm`, per object). |
| `place_in(container) -> str` | `"placed"`, `"not holding"`, `"container not found"`, `"plan failed: <why>"`, `"dropped"` (jaw closed during transit) | Cup-aware place (§3). Ends above the cup at retreat height, gripper open. |
| `is_holding() -> bool` | `True` if the last gripper command was "close" and the measured jaw > `closed + holding_margin` (per object, Q6) | No motion, no API call. |
| `verify_in(container, obj) -> dict` | `{"inside": True/False/None, "confidence", "notes", "image"}` (`None` = can't see) | Moves to the container's `verify_pose` (or stays if already there), waits still, flushes frames, one Claude call with a yes/no JSON schema. |
| `scene_report() -> dict` | `{"objects": {name: {"visible", "where": "table"/"<container>"/"gripper"/"unknown", "xyz_mm"}}, "holding": bool, "holding_jaw": float, "image"}` | Moves to `scene_pose` (wide view) unless `move=False`, **one** Claude call listing every config object and container. Table positions come from the plane intersection. `holding` combines Claude's view and `is_holding()`; both are printed. |
| `go_rest() -> dict` | `{"pose": "rest", …}` | Safe path to `rest`. Torque stays on (release only via `pose_arm.py --release`). |
| `destination_for(obj) -> str` | `"brown cup"` / `"red cup"` | Routing rule from config (cubes → brown cup, sharpener → red cup). Gives the model one source of truth instead of prose. |

Internals (not shown to the model):
- `skills/session.py`: `Session`, created once by `run_agent.py` / the tools. Holds the cfg, attached `PP.Arm` (or `DryArm`), `Camera`, kinematics, `CameraModel`, `PP.Planner`, detector, the `Console`, the run's log dir, the held object and the locate cache. `api.bind(session)`.
- `skills/motion.py`: `plan_pick` / `put_back_steps` / `run_steps` moved from pick_cube; `plan_place_cup` (§3); `safe_joint_path(q_from, q_to, obstacles, holding)`; `execute(steps)` (honours dry-run).
- `skills/console.py`: **the one stdin reader for the process** (thread + queue + SIGINT flag). `console.prompt(msg, valid)` for the orchestrator and tools; `console.stop_requested()` for `PP.Arm.move(stop=…)`. Same pattern as `PP.StopControl`, without OpenCV. pick_cube's `Stop` is replaced by it.

**Dry-run (`Session(dry_run=True)`).** Joints come from a read-only bus read (`read_joints`, torque untouched), and the camera is real. `DryArm` keeps a *virtual* joint state. `send()`/`move()` are recorded and printed, never sent. Motion skills print the planned motion and return what success would return, tagged `[DRY-RUN]`. Caveat: the arm doesn't really move, so perception after a virtual `look()` still sees the real pose. Skills print that warning, and the system prompt tells the model it is a dry run.

---

## 3. `place_in` for cups (adapting the `PP.Planner.plan` place half)

Container config (per cup): `xy_mm` (fixed), `rim_height_mm`, `inner_diameter_mm`, `outer_diameter_mm`,
`release_clear_mm` (default 15), `verify_pose`, `locate: fixed | vision | vision_checked` (Q2).

1. **Target.** Cup centre `c` (fixed or located, §6 Q2). Release point for the *object centre*:
   `t = (c.x, c.y, table_z + rim_height + release_clear + object_half_height)`, so the object's
   bottom is `release_clear` above the rim.
2. **Grip offset (same as classical).** After the grasp the object sits against the fixed jaw, so
   object centre = TCP + jaw_h(R)·(half − d_fixed). TCP target = `t − jaw_h(R)·(half − d_fixed)`.
   `half` is half the object's width along the jaw axis (cube 12.5 mm; sharpener: its width, Q4).
3. **Fit check.** The object footprint must lie inside the opening with a margin:
   `|xy offset| + object_radius ≤ inner_radius − 5 mm`. The open moving jaw swings away from the
   fixed jaw by ≈ the open gap. Because release happens *above* the rim, the jaw only needs to
   clear the rim height, not fit inside. Checked with FK on the open-jaw pose.
4. **Orientation.** `Planner.segment(q_now, c.xy, place_points, yaws)` with
   `yaws = held_yaw + k·90°` (cube) or `held_yaw + k·180°` (sharpener): least tilt, least motion,
   jaw tips level. Same IK, reach, tilt and clearance checks as the classical planner.
5. **Waypoints.**
   - Transit from the lift pose to `above = t + (0, 0, approach)`, with
     `approach ≥ 60 mm` *above the rim*. This is a joint move through `safe_joint_path`, which
     rejects or raises any path whose TCP, or the held object's bottom (TCP − half − 5 mm), comes
     within `rim + 20 mm` over *any* cup's footprint, or below table + 60 mm elsewhere.
   - Straight line (`Planner.line`) down to `t`.
   - Open to `gripper_open`, then a 0.4 s settle.
   - **No sideways back-off.** The classical tray back-off would drag the jaw across the rim; the
     object is already free above the opening.
   - Straight line up by `approach` (retreat).
   - Gripper checks: the jaw must still read "holding" at `above` (else `"dropped"`); after
     opening, `is_holding()` becomes `False`.
6. **Cardboard holder (brown cup).** If it is a box rather than a round cup, the same logic uses a
   rectangle (`inner_size_mm: [w, d]`, `yaw_deg`) instead of a diameter (Q3).

---

## 4. Pencil sharpener

- **Config entry** (values in Q4):
  ```yaml
  pencil sharpener:
    aliases: [sharpener]
    description: <colour/shape for Claude>
    size_mm: [L, W, H]
    top_height_mm: H
    symmetry_deg: 180
    grasp: {across: width, z_from_top_mm: …}
    check: {method: double_call, max_diff_mm: 8, max_yaw_diff_deg: 20}
    holding_margin: …
  ```
- **Yaw semantics.** For the sharpener the prompt asks for the angle of the **long axis** (for
  cubes it stays "an edge of the top face"). Grasp yaw rule: the jaws close across the width,
  so the planner gets `yaws = long_axis + 90° + k·180°`. `half = W/2` for the fixed-jaw offset;
  the open-gap check uses W.
- **Cross-check without colour (`double_call`).** Two independent Claude calls on the same frame,
  the second with the image re-encoded (jpg vs png) and a short "re-examine" prefix, so the two
  answers aren't simply cached copies. Positions must agree within `max_diff_mm` and long-axis
  yaw within `max_yaw_diff_deg` (mod 180). The mean is used. Cost is one extra call per pick.
  Configurable per object (`mask` | `double_call` | `none`); cups use `double_call` when located
  by vision.
- **Planner `cube_size_mm` / `cube_top_mm`** are set per object (W and grasp height) when building
  the planner args, so `PP.Planner` itself is unchanged.

---

## 5. Milestones (each ends with exact hardware commands for you; I run only offline tests)

**M0: settle the grasp (small, before M1).** Two additions to `pick_cube.py`:
- `--pause-before-close`: the arm holds at the grasp pose (jaws open beside the cube) and prints
  the TCP and the jaw position. You look, then press Enter to close or `q` to abort and hold.
- `--grip-report`: prints the measured jaw value after closing and after lifting.

Plus a `pose_arm.py` `g` command that prints the jaw value, so you can measure "jaw reading when
holding a 25 mm cube / the sharpener" by hand. Result: the right holding threshold, and whether
the TCP offset or the yaw is the cause of the miss (Q1).

**M1: skill library.** `skills/console.py`, `session.py`, `motion.py`, `api.py`; perception
prompts for containers, sharpener (long axis), verify (yes/no) and scene (multi-object), plus
the `double_call` check; config additions (`poses_file`, `containers`, `routing`, `search`,
`agent`); `poses.yaml` + `pose_arm.py --save NAME`; `pick_cube.py` as a thin wrapper;
`tools/propose_look_poses.py` (offline: ViewLibrary cover set → candidate look/scene poses
with their camera height and footprint, for you to try with `look()`); `tools/skill.py`, a CLI
that calls one skill (`python tools/skill.py pick "yellow cube" --dry-run`), used for the
hardware tests.

**M2: orchestrator.** `agent/prompts.py` (system prompt = rules + routing table + API docs
generated with `inspect.signature` + docstrings of `api.FUNCTIONS`; cached with
`cache_control` on the static block), `agent/safety.py` (AST filter), `agent/orchestrator.py`,
`run_agent.py`.
- Model: `client.messages.create` with `thinking={"type": "adaptive"}`, `effort` from config, and
  system prompt caching.
- Turn feedback: stdout/stderr (head + tail, 4 kB), skill exceptions, `scene_report()` JSON, and
  optionally the scene image (`--send-image`).
- The model must answer `FINISH` or `REGENERATE` + one python block. Anything else gets one
  "reformat" retry.
- Exec namespace: the API functions, `np`, `math`, `print` and a small builtins whitelist
  (`range, len, min, max, abs, round, enumerate, zip, list, dict, tuple, set, sorted, sum, any,
  all, float, int, str, bool, isinstance`), and nothing else.
- Safety filter (AST): rejects `import` except `numpy`/`math`, the names `open, exec, eval,
  compile, __import__, globals, locals, vars, getattr, setattr, delattr, input, breakpoint, os,
  sys, subprocess`, and any identifier or attribute containing `__`. A rejection is fed back to
  the model as the turn result (no exec).
- `SkillStopped` / exception: the arm holds; the orchestrator asks you
  `c = report to the model and continue, a = abort run` through the shared console.
- `--dry-run`, `--no-confirm`, `--max-turns`, `--model`, `--vision-model`, `--trial-id`,
  `--send-image`, `--max-vision-calls` (cost cap).
- Logs: `logs/agent/<stamp>_<slug>/` holds `turn_NN_{prompt,response}.json`, `code_NN.py`,
  `output_NN.txt`, the annotated images (skills write into the run dir), `usage.json`
  (tokens and latency per call, cache read/write), and `result.json`. One row per run goes to
  `logs/agent/results.csv`: `trial_id, instruction, agent_model, vision_model, turns, vision_calls,
  outcome (FINISH / max_turns / aborted / error), operator_success (y/n asked at the end, like
  SmolVLA's trials.csv), wall_s, input/output tokens, log`.

**M3: tests and docs.**
- `FakeArm` (records `send`, simulates `move`, a scripted jaw reading), `FakeCamera` (saved
  frames), fake vision and agent clients.
- Tests: multi-step success ("put the yellow cube in the brown cup"); missed pick → model
  regenerates → success; refused cross-check; safety-filter rejection; dry-run makes 0 `send()`
  calls; stop → `SkillStopped` → arm `hold()` called, no further sends.
- Replay tests on `logs/locate/*` and `logs/pick/*` (saved detections, no API): same xyz and yaw
  as logged; `plan_pick` reproduces the logged plan.
- README: the demo procedure (record rest/look/scene/verify poses → `skill.py` checks →
  `run_agent.py --dry-run` → confirmed run → `--no-confirm`), every command, and the
  troubleshooting table (ports swap, wrong /dev/video, API key, pytest plugins, camera busy,
  `cv2` headless).

---

## 6. Questions

**Answers so far (Dec 5):** Q1 pending (hover + pause test). Q2 fixed cup positions in config, taped, + Claude
check refusing > 30 mm. Q3, Q4 dimensions still blank. Q5 poses: rest, home_look, search_left/centre/right,
scene, verify_brown_cup, verify_red_cup (via `pose_arm.py --save NAME`). Q6 jaw values from M0's `g`; open
wider over a cup. Q7 `claude-sonnet-5-5` medium, cap **25 vision calls**/run. Q8 scene_report from the current
pose; move to `scene` only at the start and for the final check before FINISH. Q9 every visible object, verify
after each, max 2 retries, skip + report + continue. Q10 yes. Q11 instruction list / trial count still blank;
ask y/n at the end, log verify_in separately.

**Q1. The missed pick (blocking).** In `logs/pick/20261205_174357_yellow_cube` the jaw read 3.9
after closing and the run says `missed`. Did the jaws actually close *on* the cube (then 3.9 is
just the reading for 25 mm and the threshold is wrong), or did they miss it (which side: the
fixed jaw landed on top of the cube, or both jaws beside it)? Has a pick worked since, unlogged
or with other settings? I'd like to do M0 first either way.

**Q2. Cup positions: fixed or located?** My recommendation: **fixed `xy_mm` in config, recorded
once** by touching the cup centre with the closed gripper (`pose_arm.py`, `t`). Optionally
`vision_checked`: Claude locates the cup during `scene_report`, and if it is > 30 mm from the
config position the place is refused with a message. Fixed is deterministic and needs no extra
calls; pure vision (two calls per place, rim plane height has to be right) is more fragile. Do
the cups move between trials?

**Q3. Cup geometry.** For the brown cup (cardboard holder) and the red cup: rim height above the
table, inner diameter (or inner w × d for a box), outer diameter, and colour/shape description
for Claude. Is the holder a round cup or a rectangular box/tray?

**Q4. Sharpener.** L × W × H (mm), colour/material, top-face height, and how to grasp it: across
the narrow side from straight above? Any side not to grip (blade, a loose lid)? How far below its
top should the jaws close?

**Q5. Poses to record.** I propose:
- `rest`: arm folded, safe to release torque.
- `home_look`: camera ~25 cm above the table centre, looking down.
- 2 to 3 `search` poses (left / centre / right; `propose_look_poses.py` suggests them).
- `scene`: widest view covering both cups and the table.
- `verify_<cup>` per cup: camera above that cup looking into it.

OK, or do you already have poses you use (e.g. from the SmolVLA runs)?

**Q6. Gripper.** Open value (40 now) and whether the cup release should open wider. Jaw reading
when holding the cube and when holding the sharpener (sets `holding_margin`; currently
`> closed + 3` for everything).

**Q7. Default agent model.** `claude-sonnet-5-5` at effort `medium` (my recommendation: good code,
~2 to 5 s per turn), switchable to `claude-opus-5-5` / `claude-haiku-5-5` with `--model`. Vision
stays `claude-sonnet-5-5` unless you want otherwise. Any per-run cost cap (`--max-vision-calls`,
default 30)?

**Q8. scene_report after every turn** moves the arm to `scene` (one vision call, ~4 s). OK? The
alternative is to report from the current pose without moving (cheaper, but it may not see the cups).

**Q9. "Clear the table"** = every known object on the table into its routed cup, verified with
`verify_in`, retrying failures up to N times. OK? What should happen to an object that can't be
reached?

**Q10. Dry-run** opens the serial port read-only (joint read, no torque change) and the camera,
but never sends a command. OK? (pick_cube's `--dry-run` today *attaches* to the arm. That also
never moves it, but it does enable torque if torque was off.)

**Q11. Evaluation.** Same instruction list and trial count as the SmolVLA `trials.csv`? Should I
ask you y/n success at the end of each run (logged next to the automatic outcome)?
