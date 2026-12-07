#!/usr/bin/env python
"""Run the SO-101 code-as-policy agent on one instruction.
THIS MOVES THE ARM (except with --dry-run): you run it, at the robot.

  python run_agent.py "put the yellow cube in the brown cup" --dry-run   # real camera + joints, no motion
  python run_agent.py "put the yellow cube in the brown cup"             # y/N before every code block
  python run_agent.py "clear the table" --no-confirm --trial-id T03

Claude (the agent model, default config agent.model) writes Python that calls the skills in
skills/api.py; each block is checked (agent/safety.py), shown to you, run on the arm, and its output
goes back to Claude until it answers FINISH. Enter / Ctrl+C = stop: the arm holds (torque on), then
c = tell Claude and continue, a = abort. At the end you are asked whether it worked (y/n), then for
the next instruction (Enter = quit; --once to exit after one). The vision budget is per instruction.
Logs: logs/agent/<stamp>_<instruction>/ and one row per run in logs/agent/results.csv.
Credentials: `ant auth login` or ANTHROPIC_API_KEY (never written anywhere by this code).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from agent.orchestrator import Orchestrator  # noqa: E402
from skills import api  # noqa: E402
from skills.session import Session  # noqa: E402
from skills.settings import load_config  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instruction")
    p.add_argument("--config", default=None)
    p.add_argument("--dry-run", action="store_true", help="read joints + camera only; no command is ever sent")
    p.add_argument("--no-confirm", action="store_true", help="run code blocks without asking y/N")
    p.add_argument("--max-turns", type=int, default=None, help="max code blocks (default config agent.max_turns)")
    p.add_argument("--model", default=None, help="agent model (default config agent.model)")
    p.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--vision-model", default=None, help="model for the camera skills (default config vision.model)")
    p.add_argument("--max-vision-calls", type=int, default=None, help="cost cap per run (default config agent)")
    p.add_argument("--send-image", action="store_true", help="also send the scene_report image to the agent model")
    p.add_argument("--trial-id", default="")
    p.add_argument("--no-stream", action="store_true", help="no live wrist-camera window")
    p.add_argument("--once", action="store_true", help="exit after this instruction (default: ask for the next one)")
    a = p.parse_args()

    cfg = load_config(a.config)
    ag = cfg.setdefault("agent", {})
    if a.vision_model:
        cfg["vision"]["model"] = a.vision_model
    if a.max_vision_calls is not None:
        ag["max_vision_calls"] = a.max_vision_calls
    model = a.model or ag.get("model", "claude-sonnet-5-5")
    import anthropic
    client = anthropic.Anthropic()                 # `ant auth login` profile or ANTHROPIC_API_KEY
    s = api.bind(Session.open(cfg, dry_run=a.dry_run, window=not a.no_stream, label="agent"))
    try:
        orch = Orchestrator(s, client, model=model, effort=a.effort or ag.get("effort", "medium"),
                            max_turns=a.max_turns or int(ag.get("max_turns", 12)), confirm=not a.no_confirm,
                            send_image=a.send_image, log_root=Path(cfg["logging"]["dir"]) / "agent",
                            trial_id=a.trial_id)
        instruction = a.instruction
        while instruction:
            orch.run(instruction)
            if a.once:
                break
            instruction = s.console.prompt("\nNext instruction (Enter = quit): ").strip()
            if instruction == "x":                 # Ctrl+C at the prompt
                break
            orch.calls, orch.verify, orch.usage = [], [], []
    finally:
        s.close()
        print("The arm is holding (torque on). Release later: python tools/pose_arm.py --release")


if __name__ == "__main__":
    main()
