# PLAN: code-as-policy agent for SO-101 multitask pick-and-place

Status: **Phase 1 (exploration + plan). Nothing implemented. No robot command was run.**
Everything below was found by reading the code, plus offline checks: numpy/OpenCV on saved
files, and FK in the `lerobot` / `so101-handeye` envs. No serial port or camera was opened.

---

## 0. Inventory

Roots: `H = ~/Downloads/so101_handeye_additions`, `C = H/camera-calibration`,
`S = C/so101_handeye_scripts`, `A = ~/Documents/so101/SO-ARM100`.
Skipped: `.git`, `__pycache__`, meshes/STL/STEP, screenshots, 120 run logs (sampled), `uv.lock`.

### 0.1 `S` (hand-eye scripts: the folder that is actually used)

| File | What it does | Needed by agent? |
|---|---|---|
| `so101_kinematics.py` → **symlink** to `~/Documents/so101/lerobot/so101_kinematics.py` | `SO101Kinematics`: FK/IK via LeRobot `RobotKinematics` (placo), `JOINT_OFFSETS_DEG`, `TCP_FRAME="gripper_frame_link"`, URDF path. Byte-identical to `A/so101_kinematics.py` | **yes**: the FK/IK used everywhere, including hand-eye |
| `pick_place.py` (Nov 5, newest; lines 1246-3396 are commented-out old versions) | Classical pipeline: `Perception` (ray to plane), `Arm` (LeRobot follower I/O, hold, collision check), `Planner` (asymmetric-jaw grasp, least tilt, straight lines), `R_grasp`, `run()` | **yes**: imported and wrapped (`Arm`, `Planner`, `R_grasp`, ray-plane math) |
| `pick_place_search.py` (Oct 30) | Autonomous search: `ViewLibrary` (40k sampled look poses, cached in `view_cache/`), fast sweep, `joint_limits_lerobot()`. Imports `pick_place as PP` | **partly**: `joint_limits_lerobot()`, optionally `ViewLibrary.scan_plan` to propose look poses |
| `pick_place_automatic.py` (Oct 27) | Older version of `pick_place.py` (smaller reach `REACH_MM=(90,380)`, no progress UI) | no, superseded by `pick_place.py` |
| `v2_object_detector.py` | LAB colour detector for "cube"/"plate"; teach colours | no (Claude replaces it). Its colour mask idea is reused for the minAreaRect yaw refinement |
| `config.py` | Board + paths: `CAMERA_MATRIX_PATH="camera_matrix.npy"`, `HAND_EYE_NPY_PATH="outputs/T_gripper_camera.npy"`, 640x480 | yes: source of the file names |
| `common.py` | ChArUco detection, `open_camera()` = `cv.VideoCapture(path, CAP_V4L2)` with **no** size/format set | yes: tells how the calibration camera was opened |
| `camera_matrix.npy`, `dist_coeffs.npy` (Oct 9) | Wrist intrinsics, 640x480 **unrotated**, 5-coef plumb-bob | **yes: copy to assets** (verified to be the ones the hand-eye used, §1.3) |
| `camera_matrix_standard_5coef.npy`, `dist_coeffs_standard_5coef.npy` (Oct 22) | A second intrinsics solve (fx 553 vs 571) | **no**: not what the hand-eye used. `v2_intr/*_standard_5coef.npy` are symlinks to the Oct 9 files, despite the name |
| `outputs/T_gripper_camera.npy` (+ `_PARK/_TSAI/_HORAUD/_ANDREFF/_DANIILIDIS`) | Hand-eye result: camera pose in `gripper_frame_link`, metres. Selected = DANIILIDIS | **yes: copy to assets** |
| `data/handeye_samples.npz` (+ identical backup), `data/images/` (31 × 640x480) | Hand-eye samples (T_base_gripper, T_camera_charuco, joints) | for tests only (offline consistency check), not copied |
| `01_capture_teleop.py`, `01_capture_handeye_samples.py`, `handeye_quality.py`, `02_run_handeye_calibration.py`, `03_validate_handeye.py`, `04_use_calibration_example.py`, `00_test_charuco_pose.py`, `detect_board.py`, `make_board.py`, `calib_intrinsics.py`, `check_undistort.py` | Hand-eye/intrinsics procedure | no (produced the results above) |
| `so101_pose_provider.py` | Follower connect + `get_T_base_gripper()`. **Connects and disables torque on import** unless `SO101_NO_AUTOCONNECT=1` | **no, and must never be imported** by the agent |
| `read_joints.py` | Read-only joint reader via `FeetechMotorsBus` | useful to you for recording poses; not imported |
| `fk_check_board.py`, `fk_board_20261022_164450.json` | FK accuracy check on the board (tip offset 3 cm) | no |
| `view_cache/lib_*.npz` | Cached view library (q, cam pose, joint lo/hi) | optional (look-pose proposals) |
| `v2_detection/colors.json`, `captures/` | LAB colour profiles for cube/plate | no |
| `logs/run_*.log`, `logs/verify_*.png` | Run timelines Oct 27 to Nov 5 | no (but see §4: grasp misses) |
| `get_robot_pose.py` (empty), `test_pose.py`, `requirements.txt` | trivial | no |

### 0.2 `C` (upstream fireloop real-to-sim pipeline) and `H` top level

| File | What it does | Needed? |
|---|---|---|
| `C/main.py`, `phases/*`, `extraction/*`, `rack_localization.py`, `logging_utils.py`, `C/config.py`, `pyproject.toml` | Side-view camera → Isaac Sim pipeline | no |
| `C/calibration/calib1/2/3*.py`, `so101_fk.py` | Upstream intrinsics/hand-eye with its own pure-numpy FK to `gripper_link` | no (different frame from the one used) |
| `C/calibration/so101_updated.urdf` | = `so101_new_calib.urdf` + camera-mount visual links; mesh paths differ | no (only the old top-level pose provider loaded it) |
| `C/calibration_files/wrist/*` (K fx 719, `T_cam2gripper`), `wrist_cam_calibration/*` (fx 1079, 1280x720), `side_view/*`, `C/camera_params.json`, `my_follower.json` | **Upstream example outputs from another hardware setup** (README says "replace with your own") | **no. Don't confuse these with yours** |
| `H/so101_pose_provider.py`, `H/config.py`, `H/common.py`, ... | Older copy of the scripts: pinocchio FK to `gripper_link` on `so101_updated.urdf`, `ROBOT_ID="my_awesome_follower_arm"`, different board layout | no, superseded by `S` |

### 0.3 `A` (SO-ARM100 checkout + your scripts)

| File | What it does | Needed? |
|---|---|---|
| `Simulation/SO101/so101_new_calib.urdf` | **The URDF used by FK/IK and by the hand-eye** (`DEFAULT_URDF` in `so101_kinematics.py`) | **yes: copy to assets** (meshes not needed for kinematics; placo loads without them, verified) |
| `Simulation/SO101/so101_new_calib_camera.urdf`, `so101_old_calib.urdf`, `so101_rviz.urdf`, `*.xml`, `so101_leader_new_calib.urdf`, `SO100/*` | Other variants | no |
| `so101_kinematics.py` | Same as the symlinked one (`diff` = identical) | yes (same module) |
| `fk_ik_test.py`, `ik_test.py`, `fk_check_distances.py`, `fk_distance_test.py`, `commands.md` | FK/IK accuracy tests (pencil tip, ruler), singularity checks | no (`fk_ik_test.position_jacobian` idea may be reused for a singularity guard) |

Identical copies of these four test scripts also sit untracked in `~/Documents/so101/lerobot/`.

---

## 1. Key findings

### 1.1 URDF and end-effector frame
- URDF: `~/Documents/so101/SO-ARM100/Simulation/SO101/so101_new_calib.urdf` (SO-101, `new_calib` convention).
- EE frame for FK/IK **and** hand-eye: **`gripper_frame_link`** (fixed child of `gripper_link`, between the fingertips, z out of the jaws). `tip_offset_m=0` for the hand-eye.
- `T_gripper_camera.npy` is therefore **T_gripper_frame_link←camera** (comment in `S/so101_pose_provider.py`, confirmed below).
- Verified offline: FK from `SO101Kinematics(tip_offset_m=0)` reproduces every stored `T_base_gripper` in `handeye_samples.npz` to **0.0 mm**.

### 1.2 FK / IK
- Library: LeRobot `lerobot.model.kinematics.RobotKinematics` → **placo** (placo 0.6.2 in env `lerobot`).
- `SO101Kinematics.fk(q_lerobot_deg) -> 4x4` and `.ik(q_seed_deg, T_goal, position_weight=1, orientation_weight=0.01, tol_m=1e-3, max_iters=200) -> (q_lerobot_deg, pos_err_m)`. LeRobot IK does one step per call, so the wrapper iterates.
- Offsets: `q_urdf = q_lerobot - JOINT_OFFSETS_DEG`, `JOINT_OFFSETS_DEG = [0.48, 106.07, -89.05, 1.36, -0.13]` (measured 2026-10-22).

### 1.3 Hand-eye + intrinsics: which files, which image
- Intrinsics used by the hand-eye: **`S/camera_matrix.npy` + `S/dist_coeffs.npy`**, verified by re-running the ChArUco pose on the saved sample images: identical `T_camera_charuco` (0.00 mm) with these files, 23 to 28 mm off with the `_standard_5coef` pair.
  - K = [[571.52, 0, 295.05], [0, 570.07, 288.17], [0,0,1]], D = [-0.502, 0.370, -0.0079, -0.0037, -0.223].
- Produced by `S/calib_intrinsics.py` (then hand-eye by `01_capture_teleop.py` + `02_run_handeye_calibration.py`, 31 samples, best = DANIILIDIS).
- **Image used: 640x480, UNROTATED** (all 31 sample images are 480x640 HxW landscape; `pick_place.read_frame` rejects anything but 640x480). Camera opened with plain `cv.VideoCapture('/dev/video4', CAP_V4L2)`, **no FOURCC set** (so the V4L2 default pixel format, probably YUYV, not MJPG).
- **This contradicts the task statement** that the calibration uses the rotated 480x640 image. LeRobot's `rotation: -90` = `cv2.ROTATE_90_COUNTERCLOCKWISE` applied after capture. See Q1. My plan keeps the geometry in the calibrated unrotated frame and maps pixels exactly:
  `u_raw = (W-1) - v_rot`, `v_raw = u_rot` for -90 (W=640), and the inverse for +90. Claude sees the rotated image. Every pixel it returns is mapped to raw before `undistortPoints` with the original K, D. No re-derived intrinsics, no approximation. A unit test checks this against `cv2.rotate` on a synthetic image.
- `T_gripper_camera` = [[-0.999,-0.027,-0.037,-0.003],[0.040,-0.895,-0.445,0.069],[-0.021,-0.446,0.895,-0.095]]: camera 11.8 cm from the TCP, optical axis mostly along the TCP z. Plausible.
- Frames: `base_link` → `gripper_frame_link` → camera (OpenCV: x right, y down, z forward). Metres.

### 1.4 Search / look poses
- `pick_place_search.ViewLibrary`: samples 40k joint configs within `joint_limits_lerobot()` (URDF limits + offsets ± 6°), keeps views with camera 15 to 40 cm above the table, looking ≥30° down, TCP ≥ 8 cm up. Greedy set cover of the table annulus r ∈ [0.13, 0.33] m, |az| ≤ 70° → ≤ 10 scan views. Cached in `view_cache/lib_0a5c5a71794d9a88_10.npz` (key hashes X, K, D, table_z, offsets, URDF).
- The fast sweep relies on 30 Hz colour detection. That is **not viable with a 2 to 6 s Claude call**, so the agent uses stop-and-look at a few fixed look poses.
- **No stored named look poses exist anywhere.** Rest pose = "wherever the arm was at start" (`q_rest = arm.q6()`). See Q4.

### 1.5 Pick-and-place and robot I/O
- Robot: `SO101Follower(SO101FollowerConfig(port, id, use_degrees=True, disable_torque_on_disconnect=False))`, `connect(calibrate=False)` (never recalibrates). Calibration file `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower_vasco.json` exists.
- Read: `robot.get_observation()["<joint>.pos"]`. Write: `robot.send_action({"<joint>.pos": deg, ..., "gripper.pos": 0..100})`.
- Joint order: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll` (+ `gripper`). Arm in **LeRobot degrees** (offsets applied only inside FK/IK). Gripper in **0 to 100** (`RANGE_0_100`), default open 40, closed 2.
- `pick_place.Arm.move(q6_path, speed_deg_s)`: linear joint interpolation at 30 Hz, stop check every tick, **collision check** (measured vs commanded lag > 12° for 5 ticks → `hold()` + `Stopped`). `hold()` commands the current measured pose and keeps the gripper command, with torque on. That is exactly the Ctrl-C behaviour you want.
- Grasp (`Planner.plan`): only one jaw moves, so the TCP is offset by `half + jaw_clearance - fixed_jaw_offset` toward the fixed-jaw side; try tilt 0 to 35° in 5° steps × yaw options (cube yaw + k·90°); reject on IK error > 3 mm, table clearance < 5 mm, reach outside 60 to 345 mm from the pan axis, or jaw tips > 6 mm out of level. Straight Cartesian descent/lift (6 IK steps). Grasp check: `gripper.pos < closed + 3` → "missed".
- Calibrated camera opened separately with `common.open_camera`. 6 frames flushed after each move.

### 1.6 Constants found
| Constant | Value | Source |
|---|---|---|
| table z (base frame) | **0 mm** | every command in shell history (`--table-z-mm 0`); docstring example says -7 |
| cube size | 25 mm (one series used 27) | history |
| tray top | 16 mm (also 3 and 13 used) | history |
| gripper open / closed | 40 / 2 (defaults, never overridden) | `pick_place.build_parser` |
| holding threshold | `gripper.pos >= closed + 3` (= 5) | `pick_place.run` |
| reach | 60 to 345 mm from pan axis; search annulus 130 to 330 mm, ±70° | `pick_place`, `pick_place_search` |
| min TCP clearance | 5 mm (moves), 80 mm (search views), 60 mm (paths between views) | same |
| max tilt from vertical | 35° | same |
| speed | 25 °/s (task), 60 °/s (search) | same |
| approach / lift | 40 / 50 mm | same |
| joint limits | URDF ± 6° margin, in LeRobot deg via `joint_limits_lerobot()` | `pick_place_search` |

Other things on the machine:
- The SmolVLA runner (`final_demo/so101_demo_run`) writes `logs/trials.csv` with `trial_id,task,model,success,operator,attempts,reason,wall_s,log`. The agent CSV will use the same columns plus agent-specific ones.
- That runner defaults the wrist camera to `rotation=90`, not -90 (Q1).
- `anthropic` is **not** installed in env `lerobot`.
- `opencv` in `lerobot` has no contrib (`cv2.aruco` missing). That's fine, the agent needs none.
- The **skeleton path was left as a placeholder** (`<FILL IN PATH...>`). `so101_skills.py` is nowhere on disk (Q0).

---

## 2. Classical pipeline summary (exact signatures the agent wraps)

```python
# so101_kinematics.py  (degrees in/out, metres, offsets handled inside)
ARM_JOINTS = ["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll"]
JOINT_OFFSETS_DEG = np.array([0.48, 106.07, -89.05, 1.36, -0.13])
class SO101Kinematics(urdf_path=DEFAULT_URDF, tcp_frame="gripper_frame_link", tip_offset_m=0.0):
    fk(q_lerobot_deg) -> T_base_tip (4x4, m)
    ik(q_seed_lerobot_deg, T_goal_tip, position_weight=1.0, orientation_weight=0.01,
       tol_m=0.001, max_iters=200) -> (q_lerobot_deg, pos_err_m)
tilt_from_vertical_deg(T) -> float

# pick_place.py
R_grasp(yaw, tilt_rad, azimuth) -> 3x3     # TCP z down, tilted in the arm plane; x = jaw axis at yaw
pose(R, p) -> 4x4
Perception.ray_to_plane(uv, T_base_cam, height)   # undistortPoints(K,D) -> ray -> z = table_z + height
Perception.cube_yaw(contour, T_base_cam)          # project contour to plane, minAreaRect in mm, mod 90°
class Arm(args: .port .id .leader_port):          # SO101Follower, torque never auto-off
    q6() -> [5 arm deg, gripper 0..100];  send(q6);  hold();
    move(q6_path, speed_deg_s, stop=None, on_progress=None, until=None, settle_s=0.4)  # raises Stopped
    wait_still(stop=None, tol_deg=0.3, ...);  release();  disconnect()
class Planner(kin0, args):                        # args: table_z_mm, cube_size_mm, cube_top_mm,
    segment(q_seed, center_xy, points_fn, yaws) -> (qs, R, pts, tilt, problems)
    line(q_start, p0, p1, R, max_tilt, steps, q_end=None) -> (qs, problems)
    plan(q_obs, cube{"base","yaw"}, tray{"base"}) -> (steps[(desc, [q6...], stage)], problems)
    jaw_h(R), tilt_azimuth(q_seed, p), check(q, T_goal, max_tilt), jaw_level_mm(R)
class Stopped(Exception)(reason, waypoint_idx)

# pick_place_search.py
joint_limits_lerobot() -> (lo[5], hi[5])          # LeRobot deg, ±6° margin
ViewLibrary.load_or_build(kin0, X, K, D, table_z, max_views) / .scan_plan(max_views, q_start)
```

Calibration file formats: `.npy` float64. K 3x3, D 1x5 (k1,k2,p1,p2,k3), T 4x4 homogeneous (m).

---

## 3. Design

### 3.1 How the agent reaches the robot (reuse, don't rewrite)
- Add `S` to `sys.path` (path from config) and `import pick_place as PP`. Importing it is side-effect free: it pulls `config`, `common`, `so101_kinematics`, and **not** `so101_pose_provider` or the detector. To avoid name clashes with their top-level `config`/`common`, all of our code lives in packages (`skills.*`, `agent.*`) and our settings are `config.yaml`, never a `config.py`.
- `skills/robot.py`: wraps `PP.Arm` (built from a `SimpleNamespace(port, id, leader_port=None)`), `SO101Kinematics(urdf=assets copy, tip_offset_m=0)`, `PP.Planner`, `joint_limits_lerobot()`. Exposes `q()`, `fk()`, `move_joints()`, `move_pose()`, `gripper()`, `hold()`, `home()`. In `--dry-run` a `DryArm` stands in: it holds a simulated `q`, logs every target, sends nothing, and needs no serial port (except an optional read-only joint read; see Q11).
- Camera: LeRobot `OpenCVCamera` (`index_or_path` from config, **640x480, MJPG, no rotation**) giving the raw calibrated geometry. Our code applies the configured rotation (-90) only to the image sent to Claude and saved in logs. After each move: `wait_still`, then flush N frames (as `pick_place` does), then read a fresh frame together with `q`.

### 3.2 Skills (`skills/api.py`, `SO101Skills.functions()`)

| Skill | Wraps | New |
|---|---|---|
| `detect(query)` | n/a | Claude vision call (§3.3), backend interface `Detector.detect(img_rot, query) -> Detection` |
| `locate(query)` | `Perception.ray_to_plane` math (re-implemented in ~10 lines, test cross-checks against `PP.Perception.ray_to_plane`), `cube_yaw` method | rotated→raw pixel map; plane z = `table_z + top_height(obj)` (see note); yaw from `angle_deg` mapped to base; minAreaRect refinement inside the bbox (colour/Otsu mask → contour → projected to the plane → minAreaRect), used if it agrees within 15° (mod 90° for cubes, mod 180° for the sharpener). Returns `{"xyz","yaw","score"}` |
| `search(query)` | look poses from config (initially proposed from `ViewLibrary.scan_plan`) | stop-and-look loop: move, settle, `detect`; returns at the first confident hit with `locate()` result |
| `pick(query, target=None)` | `Planner.segment` + `line` + pick half of `Planner.plan` (offset grasp, tilt search, straight descent), `Arm.move`, grasp check | split into pick-only; per-object params (size, grasp height, yaw rule); coarse approach to ~12 cm above → re-`locate` → descend → close → lift → `is_holding()` |
| `place_in(container)` | place half of `Planner.plan` (cube-centre offset after closing, back-off, retreat) | container pose/height from config instead of a detected tray |
| `is_holding()` | `gripper.pos >= closed + 3` rule | threshold per object in config; also returns jaw position |
| `scene_report()` | n/a | one Claude call → JSON for all objects + "gripper holding?" |
| `go_home()` | `Arm.move` | home joint pose from config |
| `move_to(xyz, yaw)` | `R_grasp`, `Planner.segment` (least tilt), `Planner.check` | workspace clamp with warning, joint-limit check, speed limit |
| `go_look_pose(name)` | `Arm.move` | named joint poses from config |
| `open_gripper()` / `close_gripper()` | `Arm.send` | per-object close value |

Plane height: `locate` asks Claude for the **top-face centre**, so the correct plane is `table_z + object_top_height` (= the full height). Your formula said `object_height/2`. That is right only for the centroid of the side silhouette, which is not what we ask for. `pick_place` uses the top too. Config stores `top_height_mm` and the grasp height separately (Q2).

Every skill prints one line of results (targets in mm, IK error, tilt, score, gripper value, pass/fail) to stdout. That is the agent's feedback.

### 3.3 Perception with Claude (`skills/perception.py`)
- Image: raw 640x480 frame → rotated to 480x640 (the orientation in your datasets) → JPEG → base64. 480x640 = 414 visual tokens, below every model's resize limit, so coordinates come back 1:1. I still compute `resized_size()` and rescale if a config change ever sends a larger image, and set `transformations.oversized_image="error"` to turn a silent resize into an error.
- Prompt: image size stated, absolute pixels requested, JSON only: `{found, center_px[u,v] (top-face centre), bbox_px[x0,y0,x1,y1], angle_deg (long edge, image x-axis, ccw, -90..90), confidence}`. Structured outputs (`output_config.format` JSON schema) where the model supports it, plus my own validation: in-bounds, center inside bbox, retry once on parse/validation failure.
- Object vocabulary + descriptions in config (e.g. brown cup = "cardboard holder").
- Every call saves the image with Claude's point, box and angle drawn, plus the raw JSON, into the run folder.
- `scene_report()`: one call, schema `{objects:[{name, found, center_px, bbox_px, in_container}], gripper_holding}`.
- Vision model configurable (default `claude-sonnet-5-5`), separate from the agent model.

### 3.4 Orchestrator (`agent/orchestrator.py`, `agent/prompts.py`)
- `anthropic` SDK, key from `ANTHROPIC_API_KEY` (or a sign-in profile; never written anywhere; logs store model ids and usage only).
- System prompt = rules (objects, destinations, inference rules, safety) + auto-generated API docs (`inspect.signature` + docstring of each `functions()` entry), with `cache_control` on the last system block. It is a few thousand tokens, above the cache minimum.
- Models: default `claude-sonnet-5-5`; `--model claude-haiku-5-5 | claude-opus-5-5`. Effort configurable (thinking can't be disabled on Sonnet 5.5 / Opus 5.5; effort is the lever). Check `stop_reason` (incl. `refusal`). I plan to enable the server-side refusal fallback (`fallbacks: "default"` + beta header) on Sonnet/Opus. Say no if you don't want that (Q12).
- Loop: model returns one ```python block → print → `run on robot? [y/N]` unless `--no-confirm` → static check (AST: reject `import`, `open`, `exec`, `eval`, `__import__`, `compile`, `globals`, dunder attribute access, `os`/`subprocess`/`sys`) → `exec` in a persistent namespace of `{skills..., "np": numpy, "print"}` with stdout/stderr captured (truncated) → feedback = stdout + stderr + `scene_report()` text (+ wrist image with `--send-image`) → model answers `FINISH` or `REGENERATE` + code. Max turns from config.
- Ctrl-C during exec: SIGINT sets a stop flag. `Arm.move` sees it every tick → `hold()` (current pose, gripper kept, torque on) → `Stopped` is raised into the generated code. The orchestrator then asks: continue (feed "aborted by operator" to the model), go home, or quit (keep holding). Torque is never disabled automatically; at exit at the home pose you're asked, as in `pick_place`.

### 3.5 Safety
- `move_to`/`pick`/`place_in` targets clamped to config workspace (x, y, z boxes + radius/azimuth annulus), with a printed warning.
- Every commanded q: within `joint_limits_lerobot()` (±6° margin), and IK error < 3 mm. Planner checks also apply: table clearance, reach, tilt.
- Speed limit (deg/s, default 25) and max joint step per tick. Optional LeRobot `max_relative_target`.
- `--dry-run`: no motion commands; perception still runs (camera, plus FK from a config "assumed pose", or a read-only joint read, see Q11); all planned targets and joint paths logged.
- AST scan before exec (above). Namespace has no builtins beyond a safe whitelist.

### 3.6 Logging and evaluation
`logs/<YYYYmmdd_HHMMSS>_<slug>/`: `meta.json` (instruction, trial id, models, config hash, wall time, tokens incl. cache read/write, outcome `FINISH|OUT_OF_TURNS|ABORTED|ERROR`), `transcript.jsonl` (every request/response), `turn_XX_code.py`, `turn_XX_stdout.txt`, `turn_XX_scene.json`, `turn_XX_wrist.jpg` (annotated), `detect_*.jpg/json`, `motion.jsonl` (every commanded target and path). CSV `logs/trials.csv`: SmolVLA columns `trial_id,task,model,success,operator,attempts,reason,wall_s,log` + `instruction,outcome,turns,input_tokens,output_tokens,cache_read_tokens,vision_calls`. `success` = the operator's y/n answer at the end (as in the SmolVLA runner), with the model's FINISH stored separately.

### 3.7 Tests (no robot)
- `test_geometry.py`: synthetic K/pose → known table point. Rotation pixel mapping vs `cv2.rotate`. Our ray-plane matches `PP.Perception.ray_to_plane`. FK reproduces `handeye_samples.npz` poses.
- `test_api_docs.py`: every `functions()` entry and docstring appears in the system prompt.
- `test_orchestrator.py`: mocked Claude client + `FakeRobot`/`FakeDetector`: (a) success path → FINISH; (b) `pick` fails (gripper closes empty) → model regenerates → success. Plus: forbidden-code refusal, Ctrl-C/Stopped handling.
- `tools/perception_accuracy.py`: load images (yours or from LeRobot datasets, e.g. `shilpitha-03/so101_sharpener_cube_lang`, rotated frames) plus a label CSV `image,object,u,v[,q0..q4]`; `tools/label_points.py` gives a click-to-label UI. Reports pixel error per object. Where joints exist (`observation.state` in datasets, or captured with `tools/capture_view.py`), it also reports the table-plane error in mm. Runs offline except for the Claude calls (cost shown first).

### 3.8 Files copied to `assets/` (provenance recorded in README)
`so101_new_calib.urdf` (from `A/Simulation/SO101/`), `camera_matrix.npy`, `dist_coeffs.npy`, `T_gripper_camera.npy` (from `S/` and `S/outputs/`), and a `calib_manifest.json` with source path, sha256, resolution 640x480, rotation 0, EE frame `gripper_frame_link`, joint offsets at calibration time. On start the agent checks that `JOINT_OFFSETS_DEG` in the imported `so101_kinematics` still matches the manifest and refuses to run if it changed.

### 3.9 Install
Only `pip install anthropic` into env `lerobot` (listed in README before it is run; I'll run it only after you approve). `pyyaml`, `pytest`, `opencv`, `placo` are already there.

---

## 4. Risks spotted in the existing pipeline
- **Grasp misses**: the Nov 5 logs show repeated `gripper closed fully (2.6): the cube was missed` and lock failures. The close-range re-detect in `pick` addresses this. The perception accuracy script will tell whether Claude's pixel is good enough.
- **Camera mode**: calibration used the V4L2 default format at 640x480; LeRobot datasets use MJPG. If the camera's MJPG and YUYV 640x480 modes crop the sensor differently, K is wrong for MJPG. I'll add `tools/check_camera_mode.py` (no motion): it captures both modes of a ChArUco/any static scene and compares feature positions. It runs in env `so101-handeye`, which has contrib OpenCV. You run it once (Q1).
- The intrinsics are from Oct 9 and the joint offsets from Oct 22. If either changed since (re-mounted camera, LeRobot recalibration), the hand-eye is stale (README "when to recalibrate").

---

## 5. Open questions (please answer before Phase 2)

**Q0. Skeleton.** The path to `so101_skills.py` / `agent.py` was left as `<FILL IN PATH TO DOWNLOADED SKELETON>` and the files aren't on disk. Where are they? Without them I'll follow the layout in your task description.

**Q1. Camera rotation and format.** Calibration (intrinsics + hand-eye) used the **unrotated 640x480** image with the V4L2 default format, not the rotated 480x640 one. Your spec says `rotation: -90`; the SmolVLA runner defaults to `rotation: 90`.
  (a) Which rotation makes the image upright in your datasets: -90 or +90?
  (b) OK to capture raw 640x480 and rotate only for Claude/logs, with exact pixel mapping (my recommendation)?
  (c) MJPG (like LeRobot) or the default format (like the calibration)? I suggest MJPG after you run `check_camera_mode.py` once.

**Q2. Object geometry** (mm): red cube, yellow cube (both 25?), pencil sharpener (L × W × H; which faces to grip; top-face height). Are the cubes the same 25 mm cubes as Assignment 1?

**Q3. Containers.** Brown cup (cardboard holder) and red cup: fixed x, y in the base frame (or "I'll record them by teleop + FK, give me a tool"), rim height, inner opening diameter, and safe release height above the rim. Do they move between trials?

**Q4. Look poses and home.** No named look poses or home pose are stored anywhere. Options: (a) I write `tools/record_pose.py` (read-only bus read, like `read_joints.py`; you hand-position or teleop, it saves the joints into config); (b) I propose 3 to 5 from the cached `ViewLibrary` and you dry-run them. Which do you prefer, and what is the home/rest pose?

**Q5. Gripper.** Values for open (40?) and closed (2?); jaw gap in mm at "open"; the jaw value when holding a 25 mm cube and when holding the sharpener (sets `is_holding()` thresholds; current rule is `> closed + 3`).

**Q6. Sharpener grasp.** Grip across the narrow side (jaw axis ⟂ long edge)? Any orientation it must not be grasped in (blade side)? Is it graspable from straight above?

**Q7. Table height.** `table_z = 0 mm` in all recorded runs (docstring example -7). Still valid for this setup (same table, robot not moved)?

**Q8. Workspace bounds.** OK to start with the classical values: radius 130 to 330 mm from the pan axis, |azimuth| ≤ 70°, TCP z ≥ table + 5 mm during grasps and ≥ 60 mm while travelling, tilt ≤ 35°? Any obstacles (camera stand, cups) to keep out of?

**Q9. Ports and devices.** Follower id `so101_follower_vasco`; calibration dir `.../robots/so_follower`. History shows the follower on both `/dev/ttyACM0` and `ACM1`, camera on `/dev/video4`. I'll put them in config, prefer `/dev/v4l/by-id/...` / `/dev/serial/by-id/...` symlinks if present, and validate on start. OK?

**Q10. "Clear the table".** Does it mean all three objects into their cups, in any order? Should the agent re-check with `scene_report()` and retry items that failed?

**Q11. Dry run.** In `--dry-run`, may the agent open the serial port **read-only** (bus read, no torque change, like `read_joints.py`) to get real joint angles for FK? Otherwise dry-run assumes the arm is at a config pose and perception geometry is only approximate.

**Q12. API settings.** Defaults I'd use: agent `claude-sonnet-5-5` at effort `medium`, vision `claude-sonnet-5-5`, server-side refusal fallback on. OK? Any per-run cost cap (e.g. stop after N vision calls)?

**Q13. Evaluation protocol.** Which instruction list and how many trials per instruction for the SmolVLA comparison? Is success judged by you (y/n at the end, like `trials.csv`) or automatically from the final `scene_report()`? I'd log both.

**Q14. Perception-accuracy images.** Which datasets/episodes should the accuracy script use (`so101_sharpener_cube_lang` looks relevant)? Are their wrist frames rotated, and is `observation.state` in LeRobot degrees with the same calibration (needed for the mm error)?

---

## 6. Phase 2 order (after approval)
1. `config.yaml`, `assets/` + manifest, `skills/robot.py` (+ `DryArm`), geometry + its tests.
2. `skills/perception.py` (detector backend, Claude detector, locate, drawing) + accuracy/label/capture tools.
3. `skills/api.py` + docs test.
4. `agent/prompts.py`, `agent/orchestrator.py`, `run_agent.py`, logging/CSV + mocked orchestrator tests.
5. README (setup, provenance, recording poses, dry-run → confirm → no-confirm, examples).
All tests run with `pytest` in env `lerobot`, no robot. I won't run anything that opens the serial port or moves the arm.
