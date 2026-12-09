#!/usr/bin/env python
"""Operator GUI (PyQt5) for the SO-101 code-as-policy agent.
THIS MOVES THE ARM (except with --dry-run): you run it, at the robot.

  python run_gui.py --dry-run          # real camera + joints, no motion (Claude is called)
  python run_gui.py                    # you approve every code block with the Run button
  python run_gui.py --instruction "clear the table"     # start with this task

One window, the same agent loop as run_agent.py:
- left: the wrist camera live (rotated like the image Claude sees) and the last annotated detection,
  the skills' status line, the robot state, and STOP (Esc; Ctrl+C in the terminal does the same:
  the arm holds where it is, torque on);
- right: a chat (a message starts a task; during a task it is a note Claude gets with its next turn),
  the decision buttons (run this block? continue after a stop? did it work?), and the tabs
  Code (every block Claude writes, its status and output), Helpers (functions Claude defines, with
  diffs when it changes them) and Log (everything printed, as in the terminal).
Logs: logs/agent/<stamp>_<instruction>/ and logs/agent/results.csv, as with run_agent.py.
Credentials: `ant auth login` or ANTHROPIC_API_KEY (never written anywhere by this code).
Needs PyQt5 in the env (README: Install).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instruction", default=None, help="first task to run once connected")
    p.add_argument("--config", default=None)
    p.add_argument("--dry-run", action="store_true", help="read joints + camera only; no command is ever sent")
    p.add_argument("--no-confirm", action="store_true", help="run code blocks without asking (AUTO-RUN)")
    p.add_argument("--max-turns", type=int, default=None, help="max code blocks (default config agent.max_turns)")
    p.add_argument("--model", default=None, help="agent model (default config agent.model)")
    p.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--vision-model", default=None, help="model for the camera skills (default config vision.model)")
    p.add_argument("--max-vision-calls", type=int, default=None, help="cost cap per run (default config agent)")
    p.add_argument("--send-image", action="store_true", help="also send the scene_report image to the agent model")
    p.add_argument("--trial-id", default="")
    p.add_argument("--no-stream", action="store_true", help="no live camera view (captures for Claude still work)")
    a = p.parse_args()

    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")   # Wayland desktop: run through XWayland (Qt 5's xcb plugin)
    try:
        from PyQt5 import QtWidgets
    except ImportError:
        sys.exit("PyQt5 is not installed in this env: pip install PyQt5 (see README: Install)")
    from agent.orchestrator import Orchestrator
    from gui.console import GuiConsole
    from gui.main_window import MainWindow, QtStdout
    from gui.worker import AgentWorker
    from skills import api
    from skills.session import Session
    from skills.settings import load_config

    cfg = load_config(a.config)
    ag = cfg.setdefault("agent", {})
    if a.vision_model:
        cfg["vision"]["model"] = a.vision_model
    if a.max_vision_calls is not None:
        ag["max_vision_calls"] = a.max_vision_calls
    model = a.model or ag.get("model", "claude-sonnet-5-5")

    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    console = GuiConsole()                           # main thread: installs the Ctrl+C handler (= STOP)

    def open_session():                              # runs in the worker thread
        return api.bind(Session.open(cfg, dry_run=a.dry_run, window=not a.no_stream, console=console, label="gui",
                                     viewer=False))

    def make_orchestrator(session, events):
        import anthropic
        client = anthropic.Anthropic()               # `ant auth login` profile or ANTHROPIC_API_KEY
        return Orchestrator(session, client, model=model, effort=a.effort or ag.get("effort", "medium"),
                            max_turns=a.max_turns or int(ag.get("max_turns", 12)), confirm=not a.no_confirm,
                            send_image=a.send_image, log_root=Path(cfg["logging"]["dir"]) / "agent",
                            trial_id=a.trial_id, events=events)

    worker = AgentWorker(console, open_session, make_orchestrator)
    win = MainWindow(worker, console, dry_run=a.dry_run, confirm=not a.no_confirm, model=model,
                     camera_device=cfg["camera"]["device"], first_instruction=a.instruction)
    out = QtStdout(sys.__stdout__)
    out.text.connect(win.append_log)
    sys.stdout = out
    win.show()
    worker.start()
    try:
        rc = app.exec_()
    finally:
        sys.stdout = sys.__stdout__
    if worker.isRunning():
        worker.wait(5000)
    print("The arm is holding (torque on). Release later: python tools/pose_arm.py --release")
    sys.exit(rc)


if __name__ == "__main__":
    main()
