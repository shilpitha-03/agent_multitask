# SO101 sharpener/cube digital twin (`LeIsaac-SO101-SharpenerCube-v0`)

Isaac Lab 3 twin of the real setup behind `shilpitha-03/so101_sharpener_cube_lang`. It is meant for testing policies
and recording more randomised demonstrations in the same format as the real dataset.

## Scene (`assets/scenes/so101_sharpener_cube/`)
- `scene.usd` is built by `scripts/build_so101_sharpener_cube_scene.py`. Run it with `isaaclab -p`; it needs only pxr.
- Textures are cut from the user's photos by `scripts/so101_sharpener_cube_textures.py`:
  - navy woven mat, about 13 cm repeat;
  - white canvas walls, about 5 cm repeat.
- The canvas box is the measured real workspace: 57 cm wide × 59 cm deep, with front, left and right walls plus a
  ceiling. It is open on the 57 cm edge where the robot is clamped. The pan axis is 30 cm from the left wall.
- Objects (sizes from the real objects; cup positions fitted from real demos):
  - red plastic cup with a pink 16-lobe scalloped liner at (0.342, -0.041);
  - beige tape roll with a blue core ("brown cup") at (0.352, 0.035);
  - 2.5 cm red and yellow foam cubes;
  - black pencil sharpener: the SolidWorks CAD mesh, with a steel blade and screw.
- Colours are sampled from the photos after white-balancing each photo to the canvas wall.
- Two linear texture scales (mat, wall) match the wrist camera's response. Light intensities were set the same way.
  See `checks/tune_lights.py`.
- `real_robot.json` holds the real↔sim joint map constants.

## Robot and camera
- Frame: robot base at the env origin, facing +x, matching the MuJoCo twin (so101-sim, not published).
- The stock LeIsaac USD (`so101_new_calib`) is placed at (0.015, -0.020, -0.034) with yaw +90°. These come from
  fitting forward kinematics against the menagerie MJCF.
- Joint zeros agree to within 1°, except wrist_roll at 2.8°.
- The printed parts are recoloured to off-white PLA.
- Servo model: STS3215, kp 998, kv 2.73, 2.94 N·m limit.
- Control rate: 30 Hz, one env step per dataset frame. Physics runs at 120 Hz.
- Joint limits are widened to what the real arm reaches. The real rest pose is the initial state.
- Wrist camera: portrait 480×640, 66° across the short side. The mount and field of view come from the MuJoCo camera fit
  against 160 real frames (`refine_camera.py`).
- The real USB camera's colour cast (gain 0.86 / 1.151 / 1.022) is applied in the observation term.

## Units
Teleop and recorded data use the real `so_follower` degree units, not LeIsaac's normalised range:
- The leader arm is read with the user's leader calibration (`devices/lerobot/.cache/so101_leader.json`).
- Values are mapped to sim joints with the fitted follower map (`joint_map.py`).
- The LeRobot frames are written back in real degrees, so recorded episodes have the same features as the real dataset.

## Use
```powershell
. C:\leisaac\env.ps1
cd C:\leisaac\repo
isaaclab -p scripts\environments\teleoperation\teleop_se3_agent.py --task LeIsaac-SO101-SharpenerCube-v0 `
  --teleop_device so101leader --port COM5 --step_hz 30 --num_envs 1 --device cuda --enable_cameras --viz kit `
  --record --use_lerobot_recorder --lerobot_dataset_repo_id <user>/so101_sharpener_cube_sim --lerobot_dataset_fps 30
```
- `--step_hz 30` is required: one env step is 1/30 s, like the real dataset (the script defaults to 60).
- One task id per real instruction: `LeIsaac-SO101-SharpenerCube-v0` (red cube → brown cup), `-Yellow-v0` (yellow cube → brown cup) and `-Sharpener-v0` (sharpener → red cup).
- Reset places the three objects at random, at least 5 cm apart, in x 0.16–0.24 m and y ±0.12 m.
- The sharpener lies across the arm, as in the real demos.

## Validation
`checks/replay_record.py` replays real episodes open-loop through the twin and records them with LeRobot 0.7:
- joint tracking error is about 0.1°;
- the cube episodes end with the cube inside the tape roll.
