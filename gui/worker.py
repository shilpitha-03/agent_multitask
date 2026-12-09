"""AgentWorker: the thread that owns the robot session and runs the agent loop for the GUI.

Everything that blocks (opening the arm and camera, Claude calls, motions, operator prompts) runs
here, so the window stays responsive. The loop and the skills are the same code run_agent.py uses;
only the console (GuiConsole) and the event hook differ. Signals carry everything to the window.
"""
from __future__ import annotations

import queue
import sys
import traceback

from PyQt5 import QtCore


class AgentWorker(QtCore.QThread):
    event = QtCore.pyqtSignal(str, object)       # Orchestrator event: kind, data dict
    prompt = QtCore.pyqtSignal(str, object)      # a question for the operator: msg, valid answers (list or None)
    prompt_done = QtCore.pyqtSignal()
    ready = QtCore.pyqtSignal(object)            # the Session, once open
    failed = QtCore.pyqtSignal(str)              # could not open the session / build the agent
    busy = QtCore.pyqtSignal(bool)               # a task started (True) / ended (False)

    def __init__(self, console, open_session, make_orchestrator, parent=None):
        """open_session() -> Session and make_orchestrator(session, events) -> Orchestrator both run in this
        thread (so a slow serial port or camera never freezes the window)."""
        super().__init__(parent)
        self.console = console
        self._open_session, self._make_orchestrator = open_session, make_orchestrator
        self.session = None
        self.orch = None
        self._tasks: queue.Queue = queue.Queue()
        console.set_handlers(lambda msg, valid: self.prompt.emit(msg, valid), self.prompt_done.emit)

    def submit(self, instruction: str):
        self._tasks.put(instruction)

    def shutdown(self):
        """Finish the current task (if any), close the session and end the thread."""
        self._tasks.put(None)

    def add_note(self, text: str) -> bool:
        if self.orch is None:
            return False
        self.orch.add_note(text)
        return True

    def run(self):
        """Open the session, then run tasks until shutdown(). After a failed start the window can call
        start() again (Retry): this method then simply runs again from the top."""
        self.session = self.orch = None
        try:
            self.session = self._open_session()
            self.orch = self._make_orchestrator(self.session, lambda kind, data: self.event.emit(kind, data))
        except Exception as e:                                   # noqa: BLE001 - shown in the window
            traceback.print_exc(file=sys.stdout)                 # -> the Log tab (and the terminal)
            self.failed.emit(f"{type(e).__name__}: {e}")
            if self.session is not None:
                self._close_session()
            self.session = self.orch = None
            return
        self.ready.emit(self.session)
        try:
            while True:
                instruction = self._tasks.get()
                if instruction is None:
                    break
                if self.console.closed:
                    continue
                self.busy.emit(True)
                self.console.clear()
                try:
                    self.orch.run(instruction)
                except Exception as e:                           # noqa: BLE001 - the loop itself crashed
                    traceback.print_exc(file=sys.stdout)
                    self.event.emit("crash", {"error": f"{type(e).__name__}: {e}"})
                    try:
                        self.session.arm.hold()
                    except Exception:                            # noqa: BLE001
                        pass
                finally:
                    self.orch.calls, self.orch.verify, self.orch.usage = [], [], []
                    self.busy.emit(False)
        finally:
            self._close_session()

    def _close_session(self):
        try:
            self.session.close()                                 # torque unchanged: the arm keeps holding
        except Exception as e:                                   # noqa: BLE001
            print(f"(closing the session: {e})")
