# Failure audit and proposed fixes (Dec 7, 2026)

**Status: none of the fixes below has been applied.** This document records an audit that was
requested and run. The fixes it proposes were prototyped offline, but **no project code was changed**.
The repo code is the version that ran the successful Dec 6 task.

Read `PROJECT_CONTEXT.md` first for the setup, the code map and the safety rules.

---

## 1. What was asked

After the first fully successful real run (Dec 6), the operator observed the following. Recognition
and search work well, and Claude handles tricky grasp positions. Runs fail when the arm goes somewhere
it can't reach well, or reaches a pose **from which it cannot get anywhere else**. The operator asked for:

1. **An agent to go through the whole project** and find the scenarios where the agent can fail.
2. **A rule never to move into a bad pose.** If IK fails for a step, or the arm couldn't get anywhere from a pose,
   the arm should not go there.
3. **Knowing which stage of the task failed**, and **explaining** it clearly to Claude and the operator,
   so the agent can reason and recover by itself. In other words, a genuinely autonomous agent.
4. **Advice on preparing the demo**: object and cup placement, poses, thresholds.

The rules for the audit: offline only. Nothing moved the arm, opened the camera or called the Claude API, and no
project file was edited.

## 2. What was done

A Claude Code subagent read the code end to end, reproduced failures offline, and ran
sweeps with the **real** kinematics (`so101_kinematics`), the **real** `pick_place.Planner` and the real
`skills/motion.py`. It also used the fake arm, camera and Claude from `tests/test_api.py`.

**Steps:**
1. **Code and log review:**
   - the code: `skills/api.py`, `skills/motion.py`, `skills/session.py`, `agent/*`, `config.yaml`, `poses.yaml`;
   - two real runs:
     - `logs/agent/20261206_005525_*`: the arm got stuck at verify_brown_cup, with "no safe path" from every motion;
     - `logs/agent/20261206_011858_*`: the success, with sag corrections and one false "not in the cup".
2. **Object-position sweep:**
   - Grid: x 100–380 mm, y −180…180 mm, in 20 mm steps (285 cells). Run for a 25 mm cube and for the 35×20×12 sharpener.
   - For each cell: pick from each look pose → lift → `plan_place_cup` into the routed cup → exits from
     the retreat pose to the verify pose, home_look, rest and scene.
   - Exits were tested with no sag and with a **sag model**: elbow +2.8°, shoulder lift +0.5° beyond x = 300 mm.
     The model gives a TCP of 84.2 mm at the brown verify pose, against 84.8–85.9 mm measured on the real arm.
3. **Cup-position sweep:** how much margin (IK error, tilt needed) a cup has at each position.
4. **A pose-to-pose matrix** for all 7 saved poses, with and without sag, plus a sag sweep at the verify poses.
5. **Failure scenarios** run through the test fakes, quoting the exact message Claude would receive.
6. **Prototypes** of fixes 1 and 2 (below), checked against the same sweeps.
7. The existing **86 tests were re-run and still pass**.

Labels used below:
- **[R]**: reproduced by running code.
- **[L]**: from the real logs.
- **[I]**: inferred from reading the code.

> **Note: the audit scripts were not kept.** They were written in a temporary scratch folder that has since been
> cleared, so the reachability map PNG and the sweep scripts are gone. The method above is enough to rebuild them.
> If you do, put them in `tools/audit/` so they stay. Each one just loads the config, the kinematics and
> `Session.planner()` like `tests/test_api.py` does, and calls the motion functions on a grid. That would make a
> good first task.

---

## 3. Findings

### 3.1 Where on the table it works [R]

Results of the 285-cell sweep:

| | works end to end | pick plan fails | pick works, but the place fails (**holding, stuck**) | stuck after the place |
|---|---|---|---|---|
| cube | 187 | 34 | 64 | 0 |
| sharpener | 201 | 34 | 50 | 0 |

**Safe zone: reach 120–280 mm from the pan axis (x ≈ 160–310 mm, |y| ≤ 150 mm).** Every cube pick there works
straight from home_look.

Picks from home_look, by reach from the pan axis:

| Reach | Cube | Sharpener |
|---|---|---|
| 280–320 mm | 33/42 | 24/42 |
| 320–360 mm | 15/40 | 4/40 |
| ≥ 360 mm | 0/10 | 0/10 |

**The trap: the band around the cups (x ≈ 320–380, |y| ≤ 120) and a patch close to the base (x ≈ 100–180, centre).**
In these cells:
- the pick plans and runs, so the arm lifts the object;
- the transfer to the cup then fails with "no safe path: passes 55 mm above the table (< 60)";
- `look("home_look")` from there fails too (33 cube cells, 21 sharpener cells).

The arm then holds the object with no way out. The near-base cells fail the rise from the folded lift pose
(IK error 8–13 mm).

### 3.2 Cause 1: the rise rule near a cup in `safe_joint_path` [R]

`skills/motion.py`, `safe_joint_path`, line ~258:

```python
up_a, pa_ = _rise_to(planner, kin, q_from5, z if za is None else za)
```

**What goes wrong:**
1. When the start pose is within about 2 cm of a cup footprint, the rise target becomes the relaxed cup height `za`
   **instead of** the 60 mm table clearance `z`.
2. `za` doesn't depend on the loop's escalating heights (60, 100, 150, 200 mm), so all four tries rise to the same
   too-low height.
3. The next segment then fails the 60 mm table check.

**Why the lift is too low:** after a pick the lift ends with the TCP at 72.5 mm, so the held object's lowest point is
only 55 mm above the table. That is below the 60 mm `travel_clear_mm`.

The same rule makes leaving a verify pose fail once the arm has sagged to a TCP z ≈ 65 mm, which is about 24 mm of
sag at verify_red_cup. The worst sag measured there on the real arm is **19 mm**, a margin of only about 5 mm.
- `tests/test_api.py::test_sagged_arm_is_not_stuck_at_the_cup` covers the Dec 6 case, but only up to roughly that sag.

### 3.3 Cause 2: the pick's IK depends on its seed, and the error message is misleading [R][L]

**The symptom:** in the central safe zone, 129 of 168 sharpener cells have at least one yaw whose pick fails from
home_look. The planner reports *"jaw tips 14 mm out of level at tilt 35 deg"*.
- That is only the **last** tilt it tried.
- The real failure, at tilt 0, is the IK diverging: *"IK error 135.9 mm"*.

**Seen on the real arm:** run 011858, block 03 (the sharpener) fails from home_look and scene, and works from
search_left.

**The prototype fix:** start the IK from extra seeds (the rise-tops of search_left, search_right and scene). This
fixed **75 of 75** failing (cell, yaw) combinations.

### 3.4 Other findings

**The pick never checks for the cups [R]**
- 18 cube positions inside a cup footprint plan "successfully". One is 2 mm from the red cup's centre, with the
  grasp TCP at z = 12 mm.
- `plan_pick` has no obstacle check. An object in a cup, or against its wall, would send the gripper down into the cup.

**The current cups are at the edge of reach [R][L]**

| | Cups now (x ≈ 361 mm, 323–327 mm from the pan axis) | Cups at x = 300–320 mm |
|---|---|---|
| Tilt the place needs (limit 45°) | 35° | 20–25° |
| Margin before the place stops planning | 10–20 mm further out | ≥ 30 mm |
| Sag over the cup | 10.4–13.7 mm modelled; 13.8–15.8 mm measured | less (closer in) |
| Where the place plans | | everywhere for \|y\| ≤ 120 |

Also, the cup centres are 76 mm apart and their diameters are not configured (80 mm is assumed), so the two keep-out
zones overlap.

**Saved poses [R][L]**
- All 49 pose-to-pose moves plan, with and without sag.
- The weak point is leaving a verify pose under heavy sag (see 3.2).
- The worst real sag at verify_red_cup put the TCP at 70.6 mm, which is 9 mm *below the red cup's rim*: the gripper
  was inside the cup.
- That also explains the false "not in the cup" on Dec 6: the camera was too low to see the cup's bottom.

**Gripper thresholds [R]**
- Empty: 2.5–2.8. Holding: 3.1–3.9. The thresholds (3.0 / 2.9) leave 0.1–0.2 either side.
- **A false "missed" while holding** is dangerous: the next `pick()` opens the gripper and drops the object from 72 mm.
- **A false "picked" with an empty sharpener grip** wastes two turns before verify catches it.

**Claude can't act on many failure messages [R]**
- An object out of reach gives:
  *"plan failed: pick: IK error 320.9 mm; only -21 mm above table; reach 6 mm from the pan axis"*.
  This comes from a diverged IK. Nothing says "out of reach", which step failed, or what to do next.

### 3.5 Failure scenarios

| Scenario | How it shows | Caught? | Message Claude gets | Can Claude recover? | Risk of getting stuck |
|---|---|---|---|---|---|
| Object at x ≥ 320 near the cups | pick works, place fails | only **after** the pick | "plan failed: transfer: no safe path: passes 55 mm above the table (< 60)", then look() raises "no safe path to the home_look pose" [R] | no | **high: holding, no exit** |
| Object inside or touching a cup | gripper goes down into the cup | **no** | "picked" / "missed" [R] | — | high (collision) |
| Sharpener IK seed / yaw | pick plan fails mid-table | yes | "jaw tips 14.3 mm out of level at tilt 35 deg" (misleading) [R][L] | only by luck (another look pose) | low |
| `pick()` right after a locate from a verify pose | rise fails | yes | "rise from the look pose: IK error 6.7 mm; tilting rise: IK error 6.7 mm" [R][L] | unclear (it should move away first) | medium |
| Sag ≥ 24 mm at a verify pose | every look() fails | yes | "no safe path: passes 55 mm above the table (< 60); direct move passes -24 mm over the red cup rim" [R] | no (no recovery skill) | **high** |
| Verify pose sags below the rim | false "not inside" | no | inside False 0.8, later True [L] | only if it checks again | gripper inside the cup |
| Release lands beside the cup (before the sag correction) | verify says False | yes | "inside: False" [L] | partly | leads to the rows above |
| Holding, but the jaw reads just below the threshold | "missed" while holding | **wrong** | "jaw after closing: 3.0 (missed if < 3.0)", "missed" [R] | no: the next pick drops the object | low |
| Sharpener empty close reads 3.1 ≥ 2.9 | false "picked" and "placed" | **wrong** | "picked", "placed", then verify False [R] | wastes 2 turns | low |
| Scene estimate of the cup more than 30 mm off | place refused while holding | yes; the estimates were 21–27 mm off on real runs [L] | "refused: the brown cup was seen 35 mm from its recorded place (> 30)" [R] | no override | holding forever |
| Operator stop during the transfer | SkillStopped | yes | "stopped (Enter pressed); the arm is holding where it is" [R] | re-plans from where it is; exits unknown | medium |
| Vision budget used up | SkillError raised **after** the motion | yes | "vision budget used up (3/3 …)" [R] | place still works; verify doesn't | low |
| Turn cap reached, or operator abort, while holding | run ends | only recorded (`holding_at_end`) | — | no automatic put-away or rest [I] | medium |
| Cubes touching or partly hidden | the cross-check disagrees | yes | "refused: Claude and the colour mask disagree by N mm" [I] | search() | low |
| Object out of reach (x ≥ 360) | pick plan fails | yes | "IK error 320.9 mm; … reach 6 mm from the pan axis" (gibberish) [R] | can't tell it's out of reach | low |
| Object dropped during the transfer | arm stays above the cup, held = None | yes | "dropped" [I] | must search | low |

---

## 4. Proposed fixes, most important first

Each fix lists what it is, why it's needed, where it goes, how far it was tested, and how to test it once implemented.
**None is implemented.** The code sketches show intent; they are not drop-in patches.

### Fix 1: rise high enough before leaving a pose near a cup (`skills/motion.py: safe_joint_path`)

**What.**
- Rise to `max(z, za)`, so a start next to a cup still reaches the table-clearance height.
- Fall back to `za` alone only if that fails.
- For the first segment out of the start, use a table clearance no higher than where the arm already is:
  its lowest point now − 3 mm, never below 10 mm.

```python
za = over_cup_z(q_from5)
targets = [max(z, za)] if za is not None else [z]
if za is not None and za < z:
    targets.append(za)                                   # fallback at the edge of reach
...
low0 = kin.fk(q_from5)[2, 3] - drop - tz                 # lowest point now, above the table
clear_first = min(clear, max(0.010, low0 - 0.003))       # where the arm IS never blocks leaving
why = segment_clear(kin, a_end, b_top, tz, clear_first if not up_a else clear, obstacles, drop)
```

Also raise `motion.lift_mm` from 60 to 70 in config.yaml, so a held object's lowest point is 65 mm above the table,
above `travel_clear_mm` = 60.

**Why.** Cause 1 (3.2). This is behind most of the "picked it up, then stuck holding it" cases, and behind the
verify-pose stuck case under heavy sag.

**Tested (prototype, offline) [R]:**

| Failing cases in the sample | Fixed |
|---|---|
| near the base | 17 of 17 |
| near the cups | 19 of 32 |
| others | 4 of 8 |

It also clears verify-pose sag up to elbow 8° / shoulder 1.5° (TCP down to z = 50 mm).
**Not tested:** the full test suite with the change applied, and the real arm.

**How to test once applied.**
- Run the existing 86 tests.
- Add one test per stuck case: start held at a near-cup lift pose; start at a verify pose with a 24 mm and a 30 mm
  sag (FakeArm in `tests/test_api.py` already models sag).
- Run the object sweep again; the orange band should shrink.

**Risk.** Relaxing the first-segment clearance can let a low start pose sweep closer to the table. That is limited
to the arm's current height minus 3 mm, and the segment is still checked against the cups.

### Fix 2: try several IK seeds and report the real failure reason (`skills/motion.py: plan_pick`)

**What.**
- If `planner.segment` fails from the current look pose, retry from the rise-tops of home_look, scene, search_left
  and search_right.
- Keep the failure reason from the **lowest tilt** tried, not the last one.
- Convert a diverged IK (error > 50 mm) into a plain reason: *"out of reach: 3xx mm from the pan axis (place
  works up to about 320, pick up to about 345)"*.
- Add a cup check: refuse if `hypot(grasp_xy − cup_xy) < r_outer + half_width + 15 mm`, and run `segment_clear`
  with the obstacles on the rise→approach and lift segments.

**Why.** Cause 2 (3.3), and the pick-into-a-cup finding. Today the sharpener only works from some poses, and a
far-away object produces messages Claude can't act on.

**Tested (prototype, offline) [R].**
- The extra seeds fixed 75 of 75 failing sharpener (cell, yaw) combinations.
- The reason rewrite and the cup check were not prototyped.

**How to test once applied.**
- Unit-test `plan_pick` for the sharpener at a failing cell and yaw, from home_look: it should now plan.
- Test an object at x = 380: it should report "out of reach".
- Test an object 10 mm from a cup centre: it should be refused, with no motion.

### Fix 3: check the whole task before moving (new: `api.plan_task(obj_xy, obj, cup)`, called by `pick()`)

**What.** Before the arm moves at all, plan every leg in simulation, each from the joints the previous leg ends at:
1. pick, lift;
2. transfer to the cup, release, retreat;
3. exits from the retreat pose to the verify pose, home_look and rest, checked **at sagged joints**
   (sag model elbow +3°, shoulder +1.5°, a bit worse than measured);
4. the exit from the verify pose back to home_look.

If any leg fails, `pick()` refuses **without moving** and says which leg failed:

```python
return Result("refused", stage="place.transfer",
              reason="no path from the lift pose to the brown cup",
              numbers={"reach_mm": 312, "tilt_deg": 35},
              next="the object is within 60 mm of a cup: ask the operator to move it to x < 300")
```

**Why.** This is the operator's main request: never commit to a motion that leads somewhere the arm can't get out of.
Today the place is planned only after the pick has happened, so the arm can be holding an object when the plan
turns out to be impossible.

**Tested.** Not implemented. The sweep in section 3.1 is effectively this check run offline over a grid. That is how
the 64 / 50 "stuck holding" cells were found, which shows the check catches them.

**How to test once applied.**
- For each orange-band position, `pick()` must return "refused" with `stage` set and with no moves on the FakeArm.
- For a green position, the results must be the same as today.
- Time it: each check is several IK solves. Keep it under about 1 s, or cache it per object position.

### Fix 4: never move into a pose without a planned way out (`skills/api.py: _move_joints`, `look`)

**What.** Before going to any target, also plan target (with sag) → home_look. If that fails, refuse with
`stage="exit-check"`.

**Why.** The same principle as fix 3, for plain moves: `look()` to a verify pose, `go_rest`, search poses.

**Tested.** Not implemented.

**How to test once applied.** Make a pose whose exit is blocked, for example a FakeArm with heavy sag at the verify
pose: `look()` must refuse before moving.

### Fix 5: structured results, so Claude knows the failed step (`skills/api.py`, `agent/orchestrator.py`)

**What.**
- `class Result(str)` still compares equal to `"picked"`, `"placed"` and so on, so existing generated code keeps
  working.
- It also carries `.stage` (pick / lift / transfer / place / exit / verify), `.reason`, `.numbers` and `.next`
  (a suggested next action).
- `_say` prints `stage=… reason=… next=…`.
- `Orchestrator`'s robot-state line adds: the current pose name, the TCP position, and "exits OK" or "exits blocked".

**Why.** The operator wants Claude to know and explain *where* a task failed. Today Claude gets free-text planner
messages, many of them misleading (3.4).

**Tested.** Not implemented.

**How to test once applied.** Check that each failure case in table 3.5 yields the correct `stage`, and that the
Claude feedback message in `tests/test_agent.py` contains it.

### Fix 6: two new skills, `can_reach()` and `recover()` (`skills/api.py`)

**What.**
- `can_reach(target, cup=None)`: no motion and no vision; returns the `plan_task` result. Claude can ask "can I do
  this?" before committing.
- `recover()`: for when no safe path exists. Replay the executed waypoints in reverse at half speed until reaching a
  pose with a way out, or rise using fix 1's relaxed rule.
  - `_execute` would need to record the executed waypoints into a session trail (`s.trail`).
  - Both functions are added to `api.FUNCTIONS`, so the prompt docs update automatically.

**Why.** Today there is no way out of a stuck state except the operator posing the arm by hand. With `recover()`,
Claude can get unstuck by itself.

**Tested.** Not implemented.

**How to test once applied.** Use a FakeArm stuck at a verify pose: `recover()` must reach home_look by moves that
retrace the logged path.

### Fix 7: more reliable "is it holding?" (`skills/api.py: pick`, `is_holding`; config)

**What.**
- At session start, close the gripper empty, read the jaw, and set `miss_below = empty_reading + 0.2` for each object.
- Optionally add a second signal: the gripper servo's Present_Current or Load.
- After a "missed", **don't reopen above the table**. Set `held = "unknown"` and do a close-up check first.

**Why.** The margins are 0.1–0.2 (3.4). A false "missed" drops a held object on the next pick.

**Tested.** Not implemented. The thresholds were checked against the jaw readings in the logs.

**How to test once applied.** A FakeArm with jaw readings of 2.9, 3.0 and 3.1 against an empty calibration of 2.7.

### Fix 8: verify from high enough (`skills/api.py: verify_in`, plus re-recording poses)

**What.**
- After `look(verify pose)`, measure the TCP. If it is below rim + 10 mm, step back up and out.
- Re-record the verify poses at least 30 mm above the rim, looking from x ≈ 300.
- Prompt rule: after "placed" followed by verify False, check once more before retrying.

**Why.** The sagged verify pose sat inside the red cup and gave a false "not inside" (3.4).

**Tested.** Not implemented.

### Fix 9: a looser cup-position check (`config.yaml`, `skills/api.py: place_in`)

**What.**
- Raise `cup_check_max_offset_mm` from 30 to 45, or apply it only to close-up `locate()` estimates, not to the far
  scene view.
- While holding, report "proceeding (estimate N mm off)" instead of refusing.

**Why.** On real runs the scene estimates of the cups were 21–27 mm off, so a 30 mm limit will soon refuse a place
while the arm holds an object, with no override.

**Tested.** Not implemented. It is config plus a few lines.

### Fix 10: prompt and orchestrator rules (`agent/prompts.py: TASK_RULES`, `agent/orchestrator.py`)

**What. Rules to add:**
- Call `can_reach` before picking anything with x > 290 mm or within 60 mm of a cup.
- Never pick an object reported to be in a cup.
- After any "no safe path", call `recover()` before anything else.
- Never call `pick()` from a verify pose; `look("home_look")` first.
- In FINISH, name the step that failed (pick / lift / transfer / place / exit / verify) and the reason.

**Orchestrator change:** if the turn cap is reached, or the operator aborts, while holding something, put it in its
cup or go to rest.

**Why.** It turns fixes 3–6 into behaviour, and gives the operator the failure explanation they asked for.

**Tested.** Not implemented. Add scripted-client tests in `tests/test_agent.py` (the FakeClient pattern already
exists).

### Suggested order

1. Fixes 1 and 2: both prototyped, smallest change, biggest effect.
2. Then 5, then 3 and 4.
3. Then 6 and 10.
4. Then 7, 8 and 9.

After each step, run the full test suite, then a `--dry-run`, then one real run with confirmations on.

---

## 5. Demo preparation checklist

- [ ] **Objects:** x 170–290 mm, |y| ≤ 140 mm, at least 60 mm from any cup edge, at least 40 mm apart (not touching).
- [ ] **Cups:** move them in to x ≈ 310–320 mm, e.g. brown (315, 60) and red (315, −50), at least 100 mm apart.
  Measure their outer and inner diameters and fill in config.yaml.
- [ ] **Re-record after moving the cups:**
  - `cup brown cup` and `cup red cup` (gripper straight down at the cup centre, jaw tips at rim height);
  - verify_brown_cup and verify_red_cup, at least 30 mm above the rim;
  - home_look, so it still covers the object area.
- [ ] **Before fix 2 is in:** the sharpener picks more reliably from search_left / search_right. Placing it with its
  long axis pointing roughly toward the robot helps.
- [ ] **Gripper:** measure the empty close and the holding readings for each object again today. Before fix 7 is in,
  set `miss_below` to about 2.95 for both.
- [ ] **config.yaml:** `motion.lift_mm: 70`, `cup_check_max_offset_mm: 45`.
- [ ] **Test sequence:**
  1. The offline tests.
  2. `python run_agent.py "<task>" --dry-run`.
  3. A real run with confirmations on.
  4. Then `--no-confirm` repeats with `--trial-id`, to measure the success rate (`logs/agent/results.csv`).
- [ ] **During the demo:** Enter or Ctrl+C holds the arm (torque stays on); answer `c` to let Claude continue.

---

## 6. Continuing this work on another setup

**Paths and ids.** Change the machine-specific paths and ids in `config.yaml`: classical_dir, kinematics_dir,
calibration ids, ports, camera device. See `PROJECT_CONTEXT.md` §2.

**Redo everything measured on the original arm** with `tools/pose_arm.py`, which moves the arm, so a person runs it:
- the poses and cups;
- the gripper readings;
- the sag numbers (`t` prints the commanded vs measured TCP).

The numbers in this document are from the original arm and table layout.

**Rebuild the sweep as a kept tool** (e.g. `tools/audit/sweep.py`). Use it before and after each fix, and on every new
cup layout, as a regression check.

**Work offline first.** Every finding above was established without moving the arm, and the fixes should be tested
the same way before any real run.
