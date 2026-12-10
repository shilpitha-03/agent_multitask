# SO-101 agent: how it works and how to demo it

Written Dec 10, 2026, from the code on branch `gui` (commit 3d0ca60) and the Dec 8 robot runs in `logs/agent/`.

## The agent in one minute

The agent turns a plain-English instruction into Python code that drives the SO-101. Claude writes the code; a classical planner and a calibrated wrist camera make each motion safe and accurate. Claude never commands a joint angle: it calls ten skills (`pick`, `place_in`, `verify_in`, ...), reads what they printed, and writes the next block. This is the *code-as-policy* idea from CaP-X: the policy is a program the language model writes, step by step, while it watches the results.

Three claims are worth proving in the demo:

1. **It understands open instructions.** "Pack the cubes into the brown cup, then the sharpener into the red cup" becomes an ordered plan, with no task-specific code.
2. **It closes the loop with the camera.** Every place is checked with `verify_in`, and every pick re-looks from close up before the jaws close. Failures are detected, not assumed away.
3. **It explains itself and stays safe.** Each block comes with a sentence saying what it will do and why, the operator approves it, and a refusal names the stage that failed and what to change.

The best run so far (Dec 8, 21:04) packed both cubes into the brown cup and the sharpener into the red cup in 10 code blocks, 19 camera calls and about 4.5 minutes, all verified.

## The pieces

```
Claude decides; skills, camera and planner do the precise work

+------------------------------------+      +----------------------------------------+
| Operator window (run_gui.py)       |      | Agent model (Claude Sonnet 5.5)        |
| Chat: start a task, notes mid-task |      | Reads the system prompt and results    |
| Run / Reject / Abort, STOP (Esc)   |      | Replies: a reason + one Python block   |
| Camera pane; Code, Helpers, Log    |      | or FINISH: a one-sentence summary      |
+------------------------------------+      +----------------------------------------+
        | instruction, approvals, notes          ^ prompt, results      | code
        v                                        |                      v
+--------------------------------------------------------------------------------------+
| Orchestrator (agent/orchestrator.py)                                                 |
| Builds the prompt from config.yaml, poses.yaml and the skill docs; parses each reply |
| Safety filter, then runs the block with only the skills, numpy and math              |
+--------------------------------------------------------------------------------------+
        | runs the block
        v
+--------------------------------------------------------------------------------------+
| Skill API (skills/api.py): 10 skills                                                 |
| Each prints one line the agent reads; refusals name the stage and what to change     |
+--------------------------------------------------------------------------------------+
        |                              |                               |
        v                              v                               v
+---------------------------+  +---------------------------+  +---------------------------+
| Perception                |  | Planning (motion.py)      |  | Session memory            |
| Vision model: pixel+angle |  | IK planner, least tilt    |  | Object sightings (5 min)  |
| Camera ray to table plane |  | Safe paths: 60 mm up      |  | Cup sightings (10 min)    |
| Colour mask (cubes) or    |  | Jaw clearance, narrowing  |  | What the gripper holds    |
| two looks (sharpener)     |  | Sag correction over cup   |  | Used by pick / place_in   |
+---------------------------+  +---------------------------+  +---------------------------+
        ^ camera images                | joint commands
        |                              v
+--------------------------------------------------------------------------------------+
| SO-101 arm + wrist camera: torque always on (STOP holds in place); 640x480 camera    |
+--------------------------------------------------------------------------------------+
```

Only the agent model makes decisions. Everything under the skill API is fixed code from the calibration and the Assignment 1 planner. The vision model inside Perception answers only narrow questions about one image. Claude only points at a pixel; the calibrated camera turns it into millimetres, and the close-up look corrects the rest.

## The loop for one task

```
Operator types an instruction
        |
        v
  Claude writes  <---------------------------------------------+---------+---------+
  a reason + one code block                                    |         |         |
        |                                                      |         |         |
        v                                                      |         |         |
  Code or FINISH? --FINISH--> summary, arm to rest,            |         |         |
        | code                you answer "did it work?"        |         |         |
        v                                                      |         |         |
  Safety filter ---- refused, with the reason -----------------+         |         |
        | passes                                                         |         |
        v                                                                |         |
  You press Run? --- Reject, with your reason ---------------------------+         |
        | Run                                                                      |
        v                                                                          |
  Skills run on the arm --- output, robot state, your notes -----------------------+
        :
        :.. STOP (Esc): arm holds, torque on; Continue tells Claude and it re-plans
```

Every way back into Claude carries text: the filter's reason, the operator's reason for rejecting, or the block's printed output with the robot state ("holding the red cube; vision calls used 7/25") and any chat notes. Claude sees the whole conversation each turn, so it remembers what already happened. Variables also persist between blocks. A typical single-object task takes 4–7 blocks; the full packing task took 8–10. A run stops at FINISH, at the block limit, or on abort.

## How it thinks

Everything Claude knows comes from one system prompt, built fresh for each run by `agent/prompts.py` and saved as `system_prompt.txt` in the run's log folder. Open that file during the demo if someone asks "how does it know what to do?" It has five parts:

| Part | What it tells Claude | Where it comes from |
| --- | --- | --- |
| The world | The 3 objects (red cube, yellow cube, pencil sharpener), the 2 cups, their aliases and descriptions; routing (cubes → brown cup, sharpener → red cup); the pose names; the coordinate frame | `config.yaml` objects, containers, routing; `poses.yaml` |
| How to answer | Each reply is either 1–2 sentences of intent + reason and ONE code block, or `FINISH: <summary>` | `RESPONSE_RULES` |
| Code rules | Only skills, `np`, `math` and plain Python; check every return value; image calls cost budget | `RESPONSE_RULES` |
| How to do tasks | The task strategy (below) | `_TASK_RULES` |
| Skill functions | Signature and docstring of all 10 skills, generated from the code so it never drifts | `api_docs()` |

### The strategy Claude follows

- **Start and end with a look at the whole table.** `scene_report(move=True)` at the start records where every object and cup is. Before FINISH it does a final `scene_report`, then `go_rest()`.
- **Keep the order given.** "First the red cube, then the sharpener" is done in exactly that order. Several tasks run one after another.
- **Pick straight from the last sighting.** No trip to `home_look` before each pick: `pick()` goes straight to a close-up above where the object was last seen.
- **Pick → place → verify for every object.** `pick(name)`, `place_in(destination_for(name))`, `verify_in(cup, name)`, often in one block.
- **Retry with a limit.** After "missed" it picks again (the close-up re-looks); after two misses it searches first. "Clear the table" allows 2 retries per object, then skips it and says so.
- **Never force.** It never picks a cup or something already in a cup. On "blocked by an object" it does the blocking object first; on "blocked by a cup" or "cannot reach" it skips the object and passes the advice on.
- **Never end holding something by accident.** If something fails while it holds an object, it puts it into its destination cup first.

### What it explains

Before each block: one or two sentences saying what the block will do, why this pose or skill, and what it will do if it fails. The operator reads this in the GUI before pressing Run.

After a failure: it names the stage that failed, using a fixed vocabulary, and the reason from the skill's message.

| Stage | Means |
| --- | --- |
| look | moving to a saved pose failed |
| locate / search | the object was not found, or the two checks disagreed |
| pick plan | no reachable grasp, or no safe path to it |
| close-up | the second look from above did not confirm the object |
| grasp | missed (closed on nothing) or slipped during the lift |
| carry | moving to the cup failed |
| place | the release over the cup failed or the object dropped |
| verify | the camera check says not inside, or cannot see |
| cup reach | the cup is outside the arm's reach |

In FINISH: for each object not done, the stage, the reason, and what the operator can change ("move the sharpener 3 cm away from the brown cup").

### Two models, two jobs

The **agent model** (`agent.model`, Claude Sonnet 5.5, medium effort, adaptive thinking) writes the code and decides. The **vision model** (`vision.model`, also Sonnet 5.5) answers narrow camera questions inside the skills: "where is the red cube in this image, as a pixel and an edge angle?", "is the sharpener inside the red cup: yes, no or cannot see?". The agent model never sees an image unless the run starts with `--send-image`. It reasons from the skills' printed text, the same text the operator sees.

## The ten skills

The skills are the agent's whole vocabulary (`skills/api.py`, list `FUNCTIONS`). Each prints one line about what it did, and the agent reads that line.

| Skill | Moves the arm? | Camera calls | What it does | Returns |
| --- | --- | --- | --- | --- |
| `scene_report(move=True)` | to `scene` | 1 | One image of the whole table. Claude lists every object and cup: on the table, in which cup, in the gripper, or not visible. Records positions as sightings. | objects, cups, holding |
| `pick(name, into=None)` | yes | 1–4 | Finds the object (recent sighting, else search), checks it is not in a cup, checks the open jaws clear everything, checks the destination cup is reachable, flies above it, re-looks from close up, re-plans, descends, grips, lifts 60 mm. | `picked`, `missed`, `slipped`, `not found`, `refused: ...`, `plan failed: ...` |
| `place_in(cup)` | yes | 0–2 | Finds the cup (recent sighting, else search), plans the whole place first, carries above the cup, measures the arm's sag, re-looks at the cup from just above it, re-aims, lowers to 20 mm above the rim, opens to 40, rises. | `placed`, `dropped`, `refused: ...` |
| `verify_in(cup, obj)` | yes | 1 | Moves just above the cup (40, then 70, then 100 mm over the rim), asks Claude one yes / no / cannot-see question. | `inside` True / False / None |
| `locate(name)` | no | 1–2 | Finds one object or cup in the current view, as a 3D point. | position, yaw, check ok |
| `search(name)` | yes | 1–4 | `locate` from the current view, then `scene`, `search_left`, `search_right` until found. | as `locate` + pose |
| `look(pose)` | yes | 0 | Moves to a saved pose by a safe path (60 mm over the table, 20 mm over cups). | pose, gripper point |
| `is_holding()` | no | 0 | Reads the jaw position: closed on something, or empty. | True / False |
| `go_rest()` | yes | 0 | Folds the arm to `rest`. Torque stays on. | pose |
| `destination_for(obj)` | no | 0 | The routing table: cubes → brown cup, sharpener → red cup. | cup name |

### How a pixel becomes a grasp

1. Claude (vision) returns the object's centre pixel and an edge angle in a rotated camera image.
2. The pixel becomes a ray from the calibrated camera (intrinsics + hand-eye). The ray is intersected with the plane of the object's top face (25 mm for cubes, 12 mm for the sharpener) to give an x, y in mm.
3. A second opinion checks it. For cubes, a colour mask must agree within 10 mm. For the black sharpener there is no colour mask, so two Claude calls (PNG and JPG) must agree within 8 mm and 20°, with confidence at least 0.7.
4. The classical planner (`pick_place.Planner`, from Assignment 1) finds the grasp with the least tilt, a straight vertical descent, and IK that lands within 3 mm.
5. The close-up: the arm stops above the object, looks again from close range, and re-plans. A correction above 40 mm is refused as suspicious. This fixed the 2 cm misses seen early on.

### What the agent cannot do

The skills have no "open gripper" or "move to x, y, z" command. Asked to "close the gripper" (Dec 8, 20:45), the agent answered that none of its skills commands the gripper directly, and moved nothing. That is a good honesty example for the demo.

## The saved poses

Poses are joint angles recorded by hand with `tools/pose_arm.py` and stored in `poses.yaml`. The agent can only `look()` at these; it never invents a viewpoint. All the high poses share the same lift, elbow and wrist angles and differ only in pan, so they see the table the same way from three directions.

| Pose | Gripper point (x, y, z mm) | Pan | Used for |
| --- | --- | --- | --- |
| `scene` | 196, 23, 182 | −8° (centre) | The wide view: `scene_report`, and the first place `search` tries |
| `search_left` | 166, 94, 182 | −36° (robot's left) | `search` when the object is not in the centre view |
| `search_right` | 173, −85, 182 | +33° (robot's right) | `search`, last |
| `home_look` | 186, 27, 39 | −10° | Low, close view of the near table. No longer needed before a pick |
| `rest` | 186, 0, 37 | 0° | Folded, end of every task (`go_rest`) |
| `verify_brown_cup`, `verify_red_cup` | 363, 41, 97 and 361, −23, 89 | | Fallback only: `verify_in` uses them when no view from above the cup can be planned. They were recorded for cups at x ≈ 361 mm; if the cups are elsewhere they look at the wrong spot |

x is forward from the robot base, y is to the robot's left, z is up from the table.

### "Home" is ambiguous: say which one

On Dec 8, "go home" was read once as `home_look` and twice as `rest`. In the demo, say **"go to rest"** (folded) or **"look from home_look"**.

### Why it no longer goes home between cubes

Before Dec 9, the prompt said "look from home_look, then pick". The arm dropped to the low pose before every object. Now `scene_report` records where each object is, and `pick()` flies straight to a close-up above it. That close-up look replaces the home look and is closer, so it is also more accurate. Switch: `behaviour.pick_from_sighting`.

## Safety layers

Safety comes in layers, from the code Claude writes down to the motors. Each one is worth one sentence in the demo.

| Layer | What it does | Where |
| --- | --- | --- |
| Code filter | Before running, parses the code and refuses any import except `numpy` / `math`, file or process access (`open`, `os`, `subprocess`, `eval`, ...) and any `__` name. The refusal goes back to Claude, which rewrites the block. | `agent/safety.py` |
| Restricted namespace | The code runs with only the 10 skills, `np`, `math` and ~40 safe builtins. An endless loop is cut after 2 million steps. | `agent/orchestrator.py` |
| Human approval | Every block waits for **Run on the robot**, **Reject** (with a reason Claude reads) or **Abort task**. | GUI decision bar |
| STOP | The STOP button, Esc, or Ctrl+C stops motion commands; the arm **holds where it is, torque on**. Torque is never released, because the arm would fall. Then Continue (Claude is told the operator stopped it) or Abort. | GUI, `skills/console.py` |
| Plan before moving | Every pick and place is planned in full before the first motor command. If any step fails to plan, nothing moves. | `skills/motion.py` |
| Safe paths | Between poses, the gripper (and anything held) stays 60 mm above the table and 20 mm above the cups. | `motion.safe_joint_path` |
| Refusals | Object inside a cup; open jaws would hit a cup or object; destination cup out of reach (checked *before* picking, so the arm never holds something it cannot put away); close-up moved the target more than 40 mm. | `pick`, `place_in` |
| Budgets | At most 12 code blocks and 25 camera calls per task (config `agent`). | `config.yaml` |

### How failures are reported

A refusal is a sentence with a reason and an action, written by the skill, not by Claude. For example:

- `refused: cannot reach the red cup at (380, 20) mm, 341 mm from the robot's base axis (...). Ask the operator to move it about 71 mm closer to the robot.`
- `refused: blocked: ... the open jaws would hit the brown cup ...` with how far to move the object.
- `plan failed: ... (stage: pick plan. The sharpener WAS seen; the arm found no reachable grasp ...)`

Claude repeats these in plain words, with the stage name, and carries on with the other objects. Every run leaves a full record in `logs/agent/<time>_<instruction>/`: the system prompt, each request and response, each code block, its output, every camera image (raw and annotated), and `result.json`. One row per run is added to `logs/agent/results.csv`.

## The behaviour switches (added Dec 9)

The `behaviour:` section of `config.yaml` holds 7 settings: 5 on/off switches and 2 numbers that tune them. All switches are on. Setting one to `false` gives exactly the behaviour from before Dec 9, so one can be turned off if it misbehaves on the day; relaunch after editing. Full notes are in `docs/BEHAVIOUR_SWITCHES.md`.

| Setting | Now | What it means (what you will see) | Set to `false` | Why it exists |
| --- | --- | --- | --- | --- |
| `pick_from_sighting` | `true` | `pick()` reuses where `scene_report` or `locate` last saw the object and flies straight to a close-up above it. It prints "target: the red cube as seen by scene_report 40 s ago ... going straight to a close-up". If the close-up does not find it there, it searches instead. | Claude is told to `look("home_look")` or `search()` before every pick, as before | Wasted trips down to `home_look` before every pick |
| `sighting_max_age_s` | `300` | How old (seconds) a sighting may be and still be used for that. Older than 5 minutes, `pick()` searches as before. | Only applies while `pick_from_sighting` is on | Stale positions after the operator moves things |
| `pick_ik_seeds` | `true` | If no grasp plans from the current arm pose, the planner retries starting from each saved pose. It prints "the grasp only plans with the IK started from a saved pose (#2)". | Plans only from the current pose | Sharpener failures on Dec 8: "jaw tips 17 mm out of level" from `scene` and `search_left` |
| `prefer_small_wrist_turn` | `true` | Among valid IK solutions it takes the least wrist roll. `verify_in` tries views from 70 and 100 mm above the cup before the fixed verify pose, and prints it if the wrist must turn more than 45°. | First valid solution; straight to the fixed verify pose | The wrist spinning almost 180° during verify |
| `jaw_clearance_check` | `true` | Before a pick, the footprint of the open jaws at each gripper angle is checked against the cups and the other objects; only an angle that clears is used. If none clears: "refused: blocked: ... would hit the brown cup ...". | The old rule: refuse anything within ~70 mm of a cup, whatever the angle | The old rule refused grasps that another angle would have cleared |
| `narrow_open_when_tight` | `true` | If no angle clears fully open, it opens only as wide as the object needs: "opening only to 25 (56 mm jaw gap) instead of fully: fully open, the jaws would hit the brown cup at every gripper angle". | Always fully open; a tight spot is refused | Lets it pick next to a cup instead of refusing |
| `narrow_extra_mm` | `20` | Spare room in the narrow opening: object width + 6 mm + 5 mm + this. Smaller = narrower, fits tighter spots, less room for aim error. | Only applies while `narrow_open_when_tight` is on | Tuning for the narrow opening |

The jaw check also reads numbers under `gripper:` that are cautious guesses, not measurements: `gap_mm` at open 100 (140 mm) and `jaw:` (10 mm thick, 22 mm wide, 5 mm margin). Bigger guesses mean more narrow openings and refusals, never a missed collision.

Together, these give a **collision ladder** for a crowded grasp, tried in order:

1. Rotate the gripper to an angle whose open jaws clear everything.
2. Open the jaws only as wide as the object needs.
3. If an *object* is in the way, Claude picks that object first, then comes back.
4. If a *cup* is in the way, it refuses, skips the object, and says how far to move it.

### Other settings worth knowing

These are not behaviour switches, but they change what happens in a run.

| Setting | Now | What it does |
| --- | --- | --- |
| `agent.max_turns` | 12 | Code blocks per task before the run stops (`--max-turns` overrides it) |
| `agent.max_vision_calls` | 25 | Camera calls per task (`--max-vision-calls` overrides it) |
| `cups.max_correction_mm` | 40 | If the close-up sees the cup this far from where it expected, `place_in` refuses and holds above it |
| `cups.max_sighting_age_s` | 600 | A cup not seen for 10 minutes is searched for again before placing |
| `routing` | cubes → brown cup, sharpener → red cup | Which cup each object goes into unless the instruction names one |

## Where to put the objects and cups

Put the three objects in the open, on the robot's left and centre, 18–26 cm in front of the base. Put the cups on the right and further out, 20–28 cm from the base. That is the layout of the best run (Dec 8, 21:04), and of the Dec 6 runs that went well.

```
Seen from above, robot at the bottom facing up the page (x forward, y to the robot's left)

            red cup (310, 0)
     sharpener (250, 95)
                          yellow cube (220, 20)
 red cube (185, 130)
                                         brown cup (200, -110)

                     [ robot base ]
  robot's left  <---------------------------->  robot's right

Comfortable reach: 12–28 cm from the pan axis (39 mm in front of the base origin).
Hard limits: under 12 cm too close; over 34.5 cm refused.
```

This layout keeps every gap rule below and stays inside comfortable reach. It is close to the Dec 8, 21:04 run, with the red cup pulled 3 cm nearer (that run had it at 343, −7, at the edge of comfortable reach) and the brown cup moved so the cups are 15 cm apart. It has not been run on the robot yet: try it once in rehearsal and adjust. Mark the spots with tape for a fast reset.

### The rules behind it

The reach rule matters most. Distances are measured from the shoulder pan axis, which is 39 mm in front of the base origin.

| Rule | Number | What happens if broken | Seen on |
| --- | --- | --- | --- |
| Cups within comfortable reach | ≤ 280 mm from the pan axis | Up to 345 mm still plans, with more tilt and wrist roll; beyond that, "refused: cannot reach the cup ... move it about N mm closer" | Dec 7 audit |
| Nothing too close to the base | ≥ 120 mm from the pan axis | "too close to the robot's base: move it further out" | |
| Objects clear of cups | Object centre ≥ 9–10 cm from a cup centre (about 3 cm gap to the cup wall) | Narrow opening first, then "refused: blocked ... cup" | Sharpener 59–68 mm from the brown cup was refused 4 times (Dec 8, 21:13, 21:16) |
| Objects clear of each other | ≥ 6 cm between objects | The jaws may hit the neighbour. Claude then picks the neighbour first, which still works but reorders the task | |
| Red cube away from the red cup | ≥ 10 cm apart | Both are red. The cube's colour mask and Claude can confuse the two | Dec 8, 22:39: the close-up did not recognise the red cup; the sharpener's cup was uncertain |
| Cups not in front of objects | Cups further from the robot than the objects | The `scene` camera looks forward and down; a cup in front hides what is behind it | Final scene reports lost a cube behind the yellow cube or the rim (Dec 8, 21:08) |
| No look-alikes | No white erasers, black pens or other cups on the table | A white eraser was taken for the sharpener at 0.6 confidence | Dec 6 |
| Sharpener flat, hole visible | Lying on its base, long side any direction | The yaw comes from the long axis; the jaws close across the 20 mm width | |

### Before every attempt

Leave the cups where they are once `scene_report` has seen them. If a cup moves during a task, tell Claude in the chat ("I moved the red cup"). It will run `scene_report` again; otherwise `place_in` sees the cup 40+ mm from where it expected, refuses, and holds above it (Dec 8, 18:32).

## Demo script

Run four acts, simplest first, so that a failure in a later act never leaves nothing shown. Times come from the Dec 8 runs.

### Launch

```bash
cd ~/Documents/so101/final_demo/agent_multitask
conda activate lerobot
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY   # paste the key; nothing is echoed or saved
python run_gui.py --max-turns 16 --max-vision-calls 35
```

The full packing task used 8–10 of the default 12 code blocks and 14–19 of the 25 camera calls. The higher limits leave room for a retry. Rehearse first with `python run_gui.py --dry-run`: real camera and joints, no motion.

### Act 1: one object, the whole loop (about 2.5 min)

Type: **put the yellow cube in the brown cup**

| Step | What you see | What to say |
| --- | --- | --- |
| Claude's first block | A sentence ("Starting with a scene report to see where everything is ...") and `scene_report(move=True)` in the Code tab | "It writes code, and tells me why before I approve it." Press **Run on the robot**. |
| Scene report | The arm rises to `scene`; the annotated image with crosses on each object and cup | "One camera call; Claude lists every object and where it is. Positions come from the calibrated camera, not from Claude guessing millimetres." |
| Pick + place + verify block | The arm flies straight above the cube, pauses, looks again, descends, grips | "That pause is the close-up: it re-measures before grasping. It has no fixed coordinates; it found the cube with the camera." |
| Place | It carries over the cup, pauses, re-aims, releases | "It measures its own sag above the cup and looks at the cup again before letting go." |
| Verify | It moves above the cup and asks yes / no | "It checks its own work rather than assuming success." |
| FINISH | A one-sentence summary; the arm folds to rest | Answer **Yes, it worked**: this is logged to `results.csv`. |

### Act 2: ordered multi-object task (about 5 min)

Reset the cube. Type: **pack the cubes into the brown cup and then the sharpener into the red cup**

Point at: the order kept (cubes first, sharpener last); no trip home between objects ("target: the red cube as seen by scene_report ... going straight to a close-up"); a different cup per object from the routing; a different check for the black sharpener (two looks must agree, no colour mask). If time is short, relaunch with `--no-confirm` for this act, so blocks run without the Run button. Only do this after Act 1 went well; STOP still works.

### Act 3: reasoning under constraints (about 2 min each, pick one or two)

| Set-up | Instruction | What it shows |
| --- | --- | --- |
| Sharpener 5–6 cm from the brown cup wall | pack the sharpener into the red cup | The collision ladder: it tries every gripper angle, narrows the opening, or refuses with "blocked ... move it N mm". It never forces. |
| Red cup pushed to about 40 cm in front of the base (past the 34.5 cm limit; nearer than that it may still plan) | put the red cube in the red cup | It refuses *before* picking ("cannot reach the red cup ... move it about N mm closer"), so it never ends up holding something it cannot put away. |
| Any | press **Reject** on a block and type "don't use the red cup, use the brown one" | Claude reads the reason and rewrites the plan. |
| During a motion | press **STOP** (Esc) | The arm freezes in place, torque on. **Continue** tells Claude it was stopped; it re-plans. |
| Any | close the gripper | It says no skill does that and moves nothing: it knows its limits. |

The operator can also talk to it mid-task: a chat message during a run is delivered with Claude's next turn ("I moved the brown cup to the left").

### Act 4: under the hood (about 2 min)

Open the latest folder in `logs/agent/`: `system_prompt.txt` (the whole "brain": world, rules, skill docs), `code_01.py` ... (what it wrote), the `skills/` images (what the camera and Claude saw), `result.json` (turns, camera calls, tokens, time). Then `results.csv` for the history of trials.

## What can go wrong live, and what to do

Rows with a date happened in a real run. Most failures end with the arm holding still and a sentence that says why, which is itself worth showing.

| Symptom | Cause | What to do |
| --- | --- | --- |
| "Could not resolve authentication method" right away | The API key is not set in this terminal (Dec 8, 22:27) | Close the GUI, run the `read -s ANTHROPIC_API_KEY && export ...` line, relaunch |
| "camera read failed" | The camera was grabbed by another program, or the USB dropped (Dec 8, 18:08) | Close other camera apps; replug; relaunch |
| Arm stops answering, "no status packet" | Servo power or cable | **Support the arm first**, then check power and the cable to the first servo |
| `place_in` refuses: cup "N mm from the earlier sighting" | A cup was moved after `scene_report` (Dec 8, 18:32) | Tell Claude "I moved the cup" in the chat; it re-scans |
| Pick refused: blocked or too close to a cup | Object within ~7 cm of a cup centre (Dec 8, 21:13, 21:16) | Move it 3–4 cm away from the cup and say so; or present it as a safety feature |
| "plan failed ... jaw tips out of level" on the sharpener | No IK from that arm pose | Now retried from the saved poses (`pick_ik_seeds`). If it still fails, move the sharpener toward the centre-left, 20–25 cm out |
| `verify_in` says False or cannot see, but it is in | The object is hidden by the rim, or the view is from the side | Say so in the chat; the camera is on the wrist and the cup is 5 cm deep |
| Final scene report misses a cube in a cup | A cube behind another cube or the rim (Dec 8, 21:08) | Expected; `verify_in` right after placing is the reliable check |
| Wrong cup or uncertain cup | Red cube and red cup confused, cups close together (Dec 8, 22:39) | Keep the red cube 10+ cm from the red cup, and the cups 15+ cm apart |
| "stopped after N code blocks" | Turn limit (default 12) | Launch with `--max-turns 16`; ask for one cup at a time |
| Camera budget used up | 25 calls per task by default | `--max-vision-calls 35` |
| Claude reads "go home" as `rest` or as `home_look` | Ambiguous word | Say "go to rest" |
| A behaviour acts oddly | One of the Dec 9 switches | Set it to `false` in `config.yaml` and relaunch; that restores the old behaviour exactly |

If anything looks wrong during a motion, press **STOP**, not the power switch. STOP holds the arm; cutting power drops it.

## Checklist before the demo

**At least an hour before**

- [ ] Arm powered, both USB cables in, camera lens clean
- [ ] `python run_gui.py --dry-run` connects, the camera pane shows the table, joint readings look right
- [ ] One real Act 1 run end to end with the final layout and lighting
- [ ] Note the cup and object positions that worked (tape marks on the table help reset fast)

**Just before**

- [ ] Same lighting as the rehearsal; no strong shadow across the table from people standing near it
- [ ] Only the 3 objects and 2 cups on the table; no erasers, pens or other cups
- [ ] Objects left and centre, 18–26 cm out, 6+ cm apart; cups right and further out, ≤ 28 cm from the base, 15+ cm apart
- [ ] Red cube 10+ cm from the red cup; every object 9–10 cm or more from a cup centre
- [ ] API key exported in this terminal; `python run_gui.py --max-turns 16 --max-vision-calls 35`
- [ ] Arm at rest, nothing in the gripper

**During**

- [ ] Read Claude's sentence aloud before pressing Run: it is the reasoning being demonstrated
- [ ] Don't touch the objects or cups during a task; if needed, say so in the chat
- [ ] Hand near STOP (Esc) during every motion
- [ ] Answer the "Did it work?" question so the run is recorded
