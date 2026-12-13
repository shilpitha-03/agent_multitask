# Demo GUI: linking the XVLA and SmolVLA policies

`python run_gui.py` opens a home page with five policies:
- Code-as-policy (Claude API)
- XVLA
- SmolVLA
- XVLA fine-tuned on synthetic demos
- SmolVLA fine-tuned on synthetic demos

**Code-as-policy** opens the Claude agent window, unchanged from before. Each of the other four opens a **policy page**:
- the live camera feed;
- a task box (the language instruction, with presets);
- a time limit;
- **Start**;
- **STOP** (or Esc). STOP leaves the arm holding where it is, with torque on.

- **Go to rest**: moves the arm slowly (20°/s) to the `rest` pose in `poses.yaml`, the pose the agent's `go_rest()`
  uses. The gripper stays as it is, so a held object stays held. The path follows the agent's rule: the gripper point
  rises to 60 mm before travelling, and comes down only near the rest point. If no joint order (all together, shoulder
  lift first, lift + elbow first, or through the `scene` pose) keeps to that rule, it refuses and nothing moves.
  STOP (Esc) holds the arm wherever it is. In `--dry-run` it only logs the plan. The button shows only for a runner
  that can move the arm (`gui/lerobot_runner.py`).

All four are linked in `policies.yaml` (Dec 10). A card whose `checkpoint` is `null` shows the camera only, and its Start is disabled.

## Linking a policy

### 1. Set its checkpoint in `policies.yaml`

```yaml
  - key: smolvla
    ...
    runner: gui.lerobot_runner:LeRobotRunner
    checkpoint: <hf-user>/smolvla_so101         # a Hugging Face repo id, or a local .../pretrained_model folder
    device: cuda                                # optional, overrides defaults.device
    rename_map: {}                              # optional, see step 3
```

### 2. Check the shared settings at the top of `policies.yaml`

- **`robot`:** `null` takes the value from `config.yaml` (port, id, calibration dir). Set
  `max_relative_target: 10` for the first run of a new policy: it caps how far each joint can move in one step.
- **`cameras`:** one entry per camera the policy was trained with. The entry's name is the camera key,
  `observation.images.<name>`. `wrist` already points at `config.yaml`'s camera. Add `front: {device: ...}` if
  your policies use a second camera.
- **`defaults`:** `fps` (control rate), `episode_s`, `device`, and the preset `tasks`.

### 3. Run `python run_gui.py --check`

It opens no hardware. It reports, for each policy, whether it is linked, whether its runner imports, whether a local
checkpoint folder exists, and whether the robot port and the cameras are present.

### 4. Run `python run_gui.py --dry-run` and open the policy

This loads the model, reads the real joints and cameras, and runs the policy, but **sends no action**. Nothing is
written to the servos.
- The log shows the policy's image inputs after loading. If they don't match your camera names, set `rename_map`,
  e.g. `{"observation.images.wrist": "observation.images.camera1"}`.
- About once a second, the log prints the action it would have sent. The numbers are joint targets in degrees.
  Check that they are close to where the arm actually is.

### 5. Run live: `python run_gui.py`

Start with the arm near rest, a hand ready on STOP, and `max_relative_target` set.

## What `gui/lerobot_runner.py` does (the reference runner)

It follows `lerobot-rollout`'s sync inference from this repo's LeRobot checkout. I could not run it on the robot,
so treat it as a starting point.
- **`connect`:** attaches to the follower like `skills/arm.py`. If torque is already on, it does not reconfigure the
  servos, so the arm doesn't sag. If torque is off, LeRobot's `configure()` runs: **torque is briefly off, so support
  the arm**. Then it opens the cameras.
- **`load`:** `PreTrainedConfig.from_pretrained(checkpoint)`, then the policy class's `from_pretrained`, then the
  checkpoint's pre/post processors (with the device and `rename_map` overrides). It runs while the camera keeps
  showing, and never touches the robot.
- **`step`:** `get_observation`, then `build_dataset_frame`, then `prepare_observation_for_inference(task)`, then
  the preprocessor, `select_action` and the postprocessor. Then `send_action` with one value per joint, in the order
  of the robot's action features.
- **`hold`** (after every episode, on STOP, and after an error): writes the present position as the goal. The arm
  stops where it is, with torque on. **`disconnect`** keeps torque on.

**If your version of LeRobot differs,** or your policies need something else (RTC, a different robot, another
camera layout), write your own class instead. Subclass `gui.policy_runner.PolicyRunner` and implement `connect`,
`load`, `observe`, `reset`, `step`, `hold` and `disconnect`. The docstrings say which thread calls each method, and
what each one must and must not do. Then point `runner:` at your class. The page itself needs no changes.

## Files

| File | What it is |
|---|---|
| `policies.yaml` | the five cards: titles, groups, runner, checkpoint, cameras, defaults |
| `gui/app_window.py` | the window: the home page, then one page at a time (closed before the next one opens) |
| `gui/home_page.py` | the policy cards (number keys 1–5 also open them) |
| `gui/policy_page.py` | the policy page, and the thread that drives the runner |
| `gui/policy_runner.py` | `PolicyRunner` (the interface), the camera-only and dry-run runners, `policies.yaml` loading, `--check` |
| `gui/lerobot_runner.py` | the reference LeRobot runner |
| `tests/test_gui_app.py` | offscreen tests with fake runners (no hardware) |
