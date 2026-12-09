"""System prompt and per-turn messages for the code-writing agent model.

The skill documentation is generated from skills.api (signature + docstring of every function in
api.FUNCTIONS), so the prompt can never drift from the code. The system prompt is static for a run
(cached with cache_control); everything that changes goes into the user turns.
"""
from __future__ import annotations

import inspect

from skills import api

RESPONSE_RULES = """\
## How to answer
Every reply is exactly ONE of:
1. One short sentence saying what the block will do and why (the operator reads it before approving
   the block), then one ```python code block. The block runs on the real robot, and you get back
   everything it printed, the value of any error, and the robot state. Write short blocks
   (one or two objects at a time), so you can react to what happened.
2. FINISH: <one sentence saying what was done and what was not>. Use it when the task is complete,
   or when it cannot be completed (say why).
Nothing else. Do not put code in a FINISH reply.

## Code rules
- The skill functions below, `np` (numpy), `math` and plain Python are available. Variables persist
  between your code blocks. Nothing else can be imported; no files, no os/sys, no names with "__".
- Every skill prints one line about what it did. Print the values you need to decide the next step.
- Check every return value: pick() returns "picked" only on success; place_in() returns "placed";
  verify_in() returns {"inside": True/False/None}. Never assume success.
- Skills never ask the operator questions. If the operator stops the arm, you get SkillStopped; the
  arm then holds where it is.
- Each Claude image call (locate, search, a pick's look + close-up, verify_in, scene_report) costs
  budget; the remaining budget is shown after each block. Do not repeat a look you do not need.
"""

TASK_RULES = """\
## How to do tasks
- Start a task with scene_report(move=True) to see what is where. Before FINISH, do a final
  scene_report(move=True) to confirm the end state, then go_rest() so the arm ends at its rest pose.
- If the instruction gives an order ("first the red cube, then the sharpener, ..."), do the objects in
  exactly that order. If it names several tasks, do them one after another in the order given.
- To move an object: make sure the arm is not holding something else, look("home_look") (or search())
  so the camera sees the object, pick(name) (pick(name, into=cup) if the operator named another cup),
  then place_in(destination_for(name)) or that cup, then verify_in(container, name).
- The cups are not fixed: they can stand anywhere on the table. scene_report(move=True) at the start
  records where they are; place_in() finds a cup again by itself if needed. If the operator says a cup
  was moved, run scene_report(move=True) again before placing into it.
- "refused: cannot reach the <cup> ..." (from pick() or place_in()) means the arm cannot reach that cup
  where it stands. Do not retry and do not use another cup instead: skip that object, carry on with
  the others, and in FINISH say which cup is out of reach and pass on the message's advice (where to
  move it). If you are holding the object when this happens, keep holding it and say so.
- An object goes into the cup destination_for() gives, unless the instruction names one.
- "Clear the table" / "put everything away": every object that is on the table goes into its
  destination cup, verifying after each. Up to 2 retries per object; if it still fails, skip it,
  continue with the others, and say so in FINISH.
- After "missed": the object probably moved slightly; look again (look("home_look") or search())
  before picking again. After "refused: ...": the view was poor; try another pose (search()).
- If pick() says "already holding X", place X first (into its destination).
- If you are holding an object and something else fails, put it into its destination cup before giving up.
- Never pick a cup. Objects already inside a cup stay there.
"""


def api_docs() -> str:
    parts = []
    for f in api.FUNCTIONS:
        sig = str(inspect.signature(f)).replace("'", '"')
        parts.append(f"### {f.__name__}{sig}\n{inspect.cleandoc(f.__doc__ or '')}")
    return "\n\n".join(parts)


def build_system_prompt(cfg: dict, poses: dict, containers: dict, dry_run: bool = False) -> str:
    objs = "\n".join(f"- {n}: {s.get('description', '')}" + (f" (also called: {', '.join(s['aliases'])})"
                                                               if s.get("aliases") else "")
                     for n, s in (cfg.get("objects") or {}).items())
    cups = "\n".join(f"- {n}: {s.get('description', '')}" + (f" (also called: {', '.join(s['aliases'])})"
                                                               if s.get("aliases") else "")
                     for n, s in containers.items())
    routing = "\n".join(f"- {o} -> {c}" for o, c in (cfg.get("routing") or {}).items())
    pose_names = ", ".join(f'"{p}"' for p in poses if p != "cups")
    dry = ("\n\n## DRY RUN\nThis is a dry run: the arm does NOT move (motions are simulated and the skills report "
           "success), but the camera image is real and always shows the arm's REAL, unmoved pose. Objects therefore "
           "do not change place. Write the code as for a real run; finish after one pass through the task.") \
        if dry_run else ""
    return f"""\
You control a SO-101 robot arm (5 joints + a gripper) with a camera on its wrist, above a table, by
writing short Python programs that call the robot's skill functions. An operator gives you an
instruction; you work in turns: write code, see the result, write more code, until FINISH.

## The world
Objects that can be moved:
{objs}

Cups (they can stand anywhere on the table; the skills find them with the camera):
{cups}

Where things go:
{routing}

Saved camera poses for look(): {pose_names}.
Coordinates: robot base frame, millimetres, x forward, y to the robot's left, z up; the table is z = 0.

{RESPONSE_RULES}
{TASK_RULES}
## Skill functions
{api_docs()}{dry}
"""


def first_message(instruction: str, state: str) -> str:
    return f"Instruction from the operator: {instruction}\n\nRobot state: {state}\n\nWrite the first code block."


def feedback_message(output: str, error: str | None, state: str, note: str = "") -> str:
    parts = ["Result of your code block:", "```", output.strip() or "(nothing printed)", "```"]
    if error:
        parts += ["Error:", "```", error.strip(), "```"]
    if note:
        parts.append(note)
    parts.append(f"Robot state: {state}")
    parts.append("Reply with one sentence + a code block, or FINISH: <summary>.")
    return "\n".join(parts)
