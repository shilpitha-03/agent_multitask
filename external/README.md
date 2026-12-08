# external/: copies of the two code folders agent_multitask imports

These are unmodified copies, made on Dec 8, 2026, so the repo is self-contained for teammates. The originals stay where they
were on the original machine, and `config.yaml` there still points at the originals.

| Copy | Original location (original machine) | Used for |
|---|---|---|
| `so101_kinematics.py` | `~/Documents/so101/SO-ARM100/so101_kinematics.py` | FK / IK and `JOINT_OFFSETS_DEG` (lerobot RobotKinematics + offsets) |
| `so101_handeye_scripts/` | `~/Downloads/so101_handeye_additions/camera-calibration/so101_handeye_scripts/` | the classical pipeline (`pick_place.py`: `Arm`, `Planner`, `Stopped`), the hand-eye calibration scripts, `outputs/` (hand-eye results) and `data/` (calibration samples and images) |

The `__pycache__` folders were left out. Everything else is byte-identical to the originals.

## Using them on a new machine

Point `config.yaml` at these copies. Paths are relative to config.yaml:

```yaml
calibration:
  kinematics_dir: external
  classical_dir: external/so101_handeye_scripts
```

- **Install `lerobot`.** `so101_kinematics.py` imports `lerobot.model.kinematics`.
- **The URDF doesn't need the original folder.** `so101_kinematics.py`'s default URDF path points at
  `~/Documents/so101/SO-ARM100/Simulation/...`, but agent_multitask always passes `assets/so101_new_calib_kinematic.urdf`.

## Calibration belongs to one arm and camera

`JOINT_OFFSETS_DEG`, `outputs/T_gripper_camera*.npy` and the camera intrinsics belong to the original arm and wrist
camera mount.
- **On a different arm**, redo the joint offsets and the hand-eye calibration (the scripts are here), then regenerate
  `assets/` with `tools/make_assets.py`.
- **agent_multitask checks the offsets** against `assets/calib_manifest.json` and refuses to run if they differ.

Treat these copies as read-only, like the originals. Change behaviour in agent_multitask, not here.
