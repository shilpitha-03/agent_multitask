#!/usr/bin/env python
"""Run skills by hand, one call or a short sequence: the hardware test for Milestone 1.
THIS SCRIPT MOVES THE ARM (except with --dry-run): you run it, at the robot.

  python tools/skill.py 'look("home_look")'
  python tools/skill.py 'locate("yellow cube")'
  python tools/skill.py 'pick("yellow cube")' 'place_in(destination_for("yellow cube"))' \
                        'verify_in("brown cup", "yellow cube")'
  python tools/skill.py 'scene_report(move=True)'
  python tools/skill.py --dry-run 'pick("yellow cube")'     # reads the joints + camera, sends nothing

Each argument is one skill call with literal arguments (a nested destination_for(...) is allowed).
Before every call that moves the arm you are asked y/N (--no-confirm to skip).
STOP: Enter or Ctrl+C during a motion; the arm holds (torque on), then c = continue with the next
call, a = abort. The arm keeps holding when the script ends.
The live wrist-camera window opens unless --no-stream.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skills import api  # noqa: E402
from skills.session import Session, SkillError, SkillStopped  # noqa: E402
from skills.settings import load_config  # noqa: E402

FN = {f.__name__: f for f in api.FUNCTIONS}


def parse_call(text):
    """'pick("yellow cube")' -> (name, args, kwargs); only skill names and literals are accepted."""
    node = ast.parse(text.strip(), mode="eval").body
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FN):
        raise ValueError(f"{text!r}: expected one of {', '.join(FN)}(...) with literal arguments")

    def val(n):
        if isinstance(n, ast.Call):
            name, a, k = parse_call(ast.unparse(n))
            return lambda: FN[name](*[x() if callable(x) else x for x in a], **k)
        return ast.literal_eval(n)
    return node.func.id, [val(a) for a in node.args], {k.arg: val(k.value) for k in node.keywords}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("calls", nargs="+")
    p.add_argument("--config", default=None)
    p.add_argument("--dry-run", action="store_true", help="read joints + camera only; never sends a command")
    p.add_argument("--no-confirm", action="store_true")
    p.add_argument("--no-stream", action="store_true", help="no live wrist-camera window")
    p.add_argument("--model", default=None, help="vision model (default config vision.model)")
    a = p.parse_args()
    try:
        calls = [parse_call(c) for c in a.calls]
    except (ValueError, SyntaxError) as e:
        sys.exit(str(e))
    cfg = load_config(a.config)
    if a.model:
        cfg["vision"]["model"] = a.model
    s = api.bind(Session.open(cfg, dry_run=a.dry_run, window=not a.no_stream, label=calls[0][0]))
    print(f"Log: {s.run_dir}")
    try:
        for text, (name, args, kwargs) in zip(a.calls, calls):
            if name in api.MOTION_SKILLS and not a.no_confirm and not a.dry_run:
                if s.console.prompt(f"\nRun {text}? (moves the arm) y/N: ") != "y":
                    print("skipped; stopping here (arm holding)")
                    break
            args = [x() if callable(x) else x for x in args]
            kwargs = {k: (v() if callable(v) else v) for k, v in kwargs.items()}
            try:
                r = FN[name](*args, **kwargs)
                print(f"=> {json.dumps(r, default=str)}")
            except (SkillStopped, SkillError) as e:
                print(f"=> {type(e).__name__}: {e}")
                if s.console.prompt("c = continue with the next call, a = abort (arm holding): ", ["c", "a", "x"]) != "c":
                    break
        print(f"vision calls used: {s.vision_calls}/{s.max_vision_calls}")
    finally:
        s.close()
        print("Done; the arm is holding (torque on). Release later: python tools/pose_arm.py --release")
        print(f"Log: {s.run_dir}")


if __name__ == "__main__":
    main()
