"""The ONE stdin reader of the process (tools, skills and the agent all share it).

Enter on an empty line or Ctrl+C while the arm moves = stop: pick_place.Arm.move() asks
requested() every tick, then holds (torque on) and raises pick_place.Stopped.
prompt() reads an answer from the same queue, so no two threads ever compete for stdin.
No OpenCV windows (the `lerobot` env's cv2 is headless), unlike pick_place.StopControl.
"""
from __future__ import annotations

import queue
import signal
import threading


class Console:
    def __init__(self, install_sigint: bool = True):
        self.lines, self.flag, self.reason = queue.Queue(), False, ""
        threading.Thread(target=self._reader, daemon=True, name="stdin").start()
        if install_sigint:
            try:
                signal.signal(signal.SIGINT, self._sigint)
            except ValueError:                       # not the main thread (tests)
                pass

    def _reader(self):
        while True:
            try:
                self.lines.put(input())
            except EOFError:
                return

    def _sigint(self, *_):
        self.flag, self.reason = True, "Ctrl+C"

    def clear(self):
        self.flag, self.reason = False, ""
        while not self.lines.empty():
            self.lines.get_nowait()

    def requested(self) -> bool:
        """True once Enter was pressed or Ctrl+C was hit (stays True until clear())."""
        if not self.flag and not self.lines.empty():
            self.lines.get_nowait()
            self.flag, self.reason = True, "Enter pressed"
        return self.flag

    stop_requested = requested

    def prompt(self, msg: str, valid=None) -> str:
        """Ask and wait for a line (lower-cased, stripped). Ctrl+C while waiting answers 'x'."""
        self.clear()
        while True:
            print(msg, end="", flush=True)
            while True:
                try:
                    ans = self.lines.get(timeout=0.2).strip().lower()
                    break
                except queue.Empty:
                    if self.flag:
                        print("x  (Ctrl+C)")
                        return "x"
            if valid is None or ans in valid:
                return ans
            print(f"   type one of: {', '.join(repr(v) if v else 'Enter' for v in valid)}")
