"""GuiConsole: the operator console of run_gui.py, with the interface of skills.console.Console.

pick_place.Arm.move() / wait_still() and the Orchestrator only use: flag, reason, clear(),
requested() (= stop_requested) and prompt(msg, valid).
- A stop comes from the window's STOP button (or Ctrl+C in the terminal): the arm then holds where it
  is, torque on, exactly as with Enter / Ctrl+C in run_agent.py.
- prompt() hands the question to the window (on_prompt callback, called from the asking thread) and
  waits for answer(). A stop while waiting answers "x", like Ctrl+C at a terminal prompt.
"""
from __future__ import annotations

import queue
import signal


class GuiConsole:
    def __init__(self, install_sigint: bool = True):
        self.flag, self.reason = False, ""
        self.closed = False
        self.waiting = None                      # (msg, valid) while a prompt waits for the operator
        self._answers: queue.Queue[str] = queue.Queue()
        self._on_prompt = None
        self._on_done = None
        if install_sigint:
            try:
                signal.signal(signal.SIGINT, self._sigint)
            except ValueError:                   # not the main thread (tests)
                pass

    def set_handlers(self, on_prompt=None, on_done=None):
        """on_prompt(msg, valid) when an answer is needed; on_done() when that prompt is over."""
        self._on_prompt, self._on_done = on_prompt, on_done

    # ------------------------------------------------------------------ stop
    def _sigint(self, *_):
        self.request_stop("Ctrl+C")

    def request_stop(self, reason: str = "STOP button"):
        self.flag, self.reason = True, reason

    def shutdown(self):
        """The window is closing: stop any motion and answer every prompt from now on with 'x'."""
        self.closed = True
        self.request_stop("window closed")

    def clear(self):
        self.flag, self.reason = False, ""

    def requested(self) -> bool:
        """True once STOP was pressed (stays True until clear())."""
        return self.flag

    stop_requested = requested

    # ------------------------------------------------------------------ prompts
    def answer(self, text: str):
        """The operator's answer to the prompt that is waiting (called by the window)."""
        self._answers.put(str(text))

    def prompt(self, msg: str, valid=None) -> str:
        """Ask the window and wait. With `valid`, the answer is lower-cased and must be one of them;
        without, it is free text (case kept). A stop while waiting returns 'x'."""
        if self.closed:                          # closing: keep the stop flag set, answer at once
            return "x"
        self.clear()
        while not self._answers.empty():         # a stale click from an earlier prompt
            self._answers.get_nowait()
        valid = None if valid is None else list(valid)
        print(msg.strip())
        self.waiting = (msg, valid)
        if self._on_prompt is not None:
            self._on_prompt(msg, valid)
        try:
            while True:
                try:
                    ans = self._answers.get(timeout=0.1).strip()
                except queue.Empty:
                    if self.flag or self.closed:
                        print(f"   -> x  ({self.reason or 'stop'})")
                        return "x"
                    continue
                if valid is None:
                    print(f"   -> {ans!r}")
                    return ans
                ans = ans.lower()
                if ans in valid:
                    print(f"   -> {ans!r}")
                    return ans
                print(f"   answer one of: {', '.join(repr(v) if v else 'Enter' for v in valid)}")
        finally:
            self.waiting = None
            if self._on_done is not None:
                self._on_done()
