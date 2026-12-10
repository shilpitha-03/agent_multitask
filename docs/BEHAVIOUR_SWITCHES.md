# Behaviour switches (Dec 9, 2026)

Five behaviours were added after the Dec 8 runs on the `gui` branch. Each one is a switch in `config.yaml` under
`behaviour:`. **Set a switch to `false` and the robot behaves exactly as before that change.** If the whole
`behaviour:` section is missing, every switch is off (`tests/test_behaviour.py` checks this).

```yaml
behaviour:
  pick_ik_seeds: true
  pick_from_sighting: true
  sighting_max_age_s: 300
  prefer_small_wrist_turn: true
  jaw_clearance_check: true
  narrow_open_when_tight: true
  narrow_extra_mm: 20
```

There are no code changes to undo. Edit the line and restart `run_agent.py` / `run_gui.py`. The agent's prompt follows
the switches too: with `pick_from_sighting: false`, Claude gets the old rule back ("`look("home_look")` before a pick").

Problems these address, all seen in Dec 8 logs:

| What you saw | Cause | Switch |
|---|---|---|
| Sharpener "plan failed: jaw tips 17 mm out of level", then trips to the search poses | the angle solver (IK) started from `home_look` and got stuck; the view was fine | `pick_ik_seeds` |
| "Packs one cube, then goes back home" | the prompt told Claude to `look("home_look")` before every pick, and `pick()` would not use a known position | `pick_from_sighting` |
| The wrist turning a lot when checking the cup | the fixed verify poses need 94–156° of wrist turn from where the arm is after a place | `prefer_small_wrist_turn` |
| Sharpener refused at 59–68 mm from a cup, but no check at all for other objects | a fixed distance rule for cups only, blind to which way the jaws open | `jaw_clearance_check` |
| No way to grasp in a tight spot | the gripper always opens fully | `narrow_open_when_tight` |

---

## 1. `pick_ik_seeds`: grasps that used to fail for no visible reason now plan

**What it does.** If no grasp plans from the arm's current pose, the pick retries the angle solver (IK) starting
from each saved pose's joints, in this order: search_left, search_right, scene, home_look, then the verify poses.
- The extra tries only happen when the first one fails, so normal picks are no slower.
- If a different start works, the move to above the object goes through the safe-path planner (table and cup
  clearance), because the arm may arrive in a different configuration.
- The output says so: "the grasp only plans with the IK started from a saved pose (#N)".

**What it gives you.** The arm stops failing to plan grasps it can actually reach. That removes wasted searches and
vision calls, and stops Claude blaming the camera view.
- **Checked offline on the exact Dec 8 case:** the sharpener at (250, 52) from home_look. Starting from
  home_look or scene it fails with "jaw tips 17.2 mm out of level". Starting from search_left, search_right or
  verify_red_cup it plans with no tilt.
- **On Dec 8 this cost** 2 extra code blocks, about 6 vision calls and two trips to the search poses in one run, and
  the sharpener in another.

**Off:** one try, from the current pose, as before. The failure message still says plainly that it is a planning
failure, not a vision failure.

## 2. `pick_from_sighting`: no more trips home between objects

**What it does.** When `scene_report()`, `locate()` or a close-up has seen an object on the table within
`sighting_max_age_s` (300 s), `pick()` flies straight from wherever the arm is (for example, above a cup after a place)
to the close-up pose above the object. It looks once from close up, then grasps.
- **Without a recent sighting**, it searches as before.
- **If the close-up doesn't confirm the sighting** (object not there, or more than 40 mm away), it forgets the
  sighting and searches by itself.
- **Sightings are forgotten** when the object is picked, or when a scene report sees it in a cup or not at all.
- **Claude's rule changes** from "look("home_look") before every pick" to "pick() directly; don't look home first".
  Pick, place and verify can now go in one code block.

**Why this is safe.** On Dec 8 the scene report placed every object within 4–10 mm of where the close-up later found it
(red cube 8, yellow cube 10, sharpener 4). The close-up accepts up to 40 mm.

**What it gives you.**
- **Per object:** no trip down to the low home_look pose and back up, and one fewer vision call (two fewer for the
  sharpener, which uses two calls per look).
- **Per task:** shorter runs, a lower vision budget, and fewer turns for Claude.

**Off:** `pick()` looks from the current view, then the search poses, as before. Claude is told to look home first.

## 3. `prefer_small_wrist_turn`: less wrist spinning

**What it does.**
- **When planning a place**, if the current pose fails as an IK start, it tries every extra start and keeps the
  solution with the least tilt, then the **smallest wrist turn from where the wrist is now**. Before, it took the
  first one that worked, which can match a hand-recorded pose's wrist angle, about 150° away.
- **Pick plans that need the extra starts** (switch 1) choose the same way.
- **`verify_in`** tries viewing from above the cup at 40, then 70, then 100 mm over the rim, before falling back
  to the fixed verify pose. If it does use the fixed pose, it prints how far the wrist turns.

**What it gives you.**
- Fewer big wrist turns when carrying to a cup and when checking it.
- The fixed verify poses, which need 156° of turn at the brown cup and 94° at the red cup from where the arm is
  after a place, are used only as a last resort.
- A simulation of the three Dec 8 places: the view from above moves the wrist 0–26°.

**Not explained yet: a 177° wrist turn at the red-cube grasp on Dec 8.** The wrist was at −20° at the close-up and
158° at the grasp. An offline replay picks −37° instead. Every step's planned joints are now logged to
`skills.jsonl` (`"skill": "plan"`), so the next time this happens it can be replayed exactly.

**Also note:** at the red cup's current distance (about 340 mm) the gripper must tilt 15–20°, and that tilt forces
the wrist to about 90°. **Moving the cups to about 300–315 mm reach** removes this.

**Off:** first working IK start; the fixed verify pose straight after the 40 mm view fails. As before.

## 4. `jaw_clearance_check`: grasps that would hit a neighbour are caught before moving

**What it does.** Before anything moves (and again after the close-up), it checks, for each gripper angle, the
footprint of the open jaws seen from above.
- **The footprint** runs from the back of the fixed jaw to the back of the moving jaw at the planned opening, one
  finger wide, plus a margin.
- **It is checked against** the cups (their outer diameter, at their best-known position) and the other objects
  seen on the table.
- **Blocked angles are dropped**, and the planner picks among the clear ones. Usually that just means the moving jaw
  opens away from the obstacle.
- **The fixed ~70 mm cup rule goes away.** It now only refuses an object that is actually inside a cup.
- **Objects between the jaws count too.** Two touching cubes are caught, because the second cube would end up
  between the jaws.

**What it gives you.**
- Collisions with neighbouring objects are prevented. Before, there was no check for them at all.
- Objects close to a cup can be picked when there is an angle that clears it. The Dec 8 sharpener at 59–68 mm
  from the brown cup was refused outright.
- When nothing works, the refusal explains itself:
  > "refused: blocked: at every gripper angle the open jaws would hit the red cube (object), the brown cup
  > (cup) (also with a narrower opening). Nothing moved. If the red cube also has to go, pick it first, then try the
  > yellow cube again. Otherwise ask the operator to move the yellow cube about N mm away from the brown cup."
- **Claude's rule:** if the blocker is an object that also has to go, do that object first. If it is a cup, skip
  this object and pass on the advice. Never force a blocked grasp.

**Not measured yet: the jaw dimensions** in `config.yaml` → `gripper.jaw`. The current values are cautious guesses:
10 mm per jaw thickness, 22 mm finger width, 5 mm margin. Measure them.

**Off:** the old fixed cup rule, and no check for other objects.

## 5. `narrow_open_when_tight`: grasp in tight spots (reverses "always open fully" only when needed)

**What it does.** Only when **no** gripper angle is clear with the gripper fully open, it plans again with the gripper
opened just enough. The gap is object width + 6 mm clearance + 5 mm + `narrow_extra_mm` (20), which is about 56 mm
for a cube (open ≈ 25) and about 51 mm for the sharpener.
- The open value comes from `gripper.gap_mm`.
- It prints "opening only to 25 (56 mm jaw gap) instead of fully: fully open, the jaws would hit the …".
- In every other case it opens fully, as you asked.

**What it gives you.** Objects in tight spots can be picked instead of refused. The narrow opening still leaves about
15 mm of free gap on the far side of a cube.

**Not measured yet: the jaw gap at open 100.** `gripper.gap_mm` has 25 → 55 mm and 40 → 90 mm, both measured Dec 5.
The value for 100 (140 mm) is a cautious guess. A too-large guess only means more narrow openings or refusals, never a
missed collision. To measure it, run `tools/pose_arm.py`, type `o 100`, and measure between the jaw tips.

**Off:** always fully open. A blocked grasp is refused.

---

## Changed files

| File | Change |
|---|---|
| `config.yaml` | `behaviour:` switches; `gripper.gap_mm`, `gripper.jaw` |
| `skills/session.py` | reads the switches (`s.beh`); keeps the object sightings (`s.objects_seen`, `object_sighting()`) |
| `skills/motion.py` | `plan_pick(seeds, jaw_check, prefer_small_turn)`; `plan_place_cup(prefer_small_turn)`; `jaw_blockers`, `gap_for_open`, `open_for_gap` |
| `skills/api.py` | `pick()` (sighting, IK starts, jaw check, narrow opening, safe approach, fallback to search, reasoning lines); `locate()` / `scene_report()` record sightings; `verify_in()` higher views first; `_near_cup` inside-only; every step's planned joints logged |
| `agent/prompts.py` | rules follow `pick_from_sighting`; the "refused: blocked" rule; Claude must say *why* each block and name the failed *stage* |
| `tests/test_behaviour.py` | 14 tests: each behaviour on, and each switched off |
| `tests/test_api.py`, `tests/test_agent.py` | updated for the new wording; legacy cup rule tested with the switch off |

**Tests:** 118 pass, offline (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests`). The GUI tests are skipped
without PyQt5.

**Not tested on the real arm yet.** Suggested first run: `--dry-run`, then a real run with confirmations on and the
cups at about 300–315 mm reach.
