"""Live wrist-camera window, shared with the captures sent to Claude.

A V4L2 camera can only be opened by one program at a time, so `ffplay /dev/videoN` next to a
script that also captures would block it. Instead the script that moves the arm opens the camera
ONCE here:
  - a thread reads frames continuously (this also keeps the driver buffer fresh),
  - a second thread pipes them into an ffplay window ("SO-101 wrist camera"): the live view rotated
    like the image Claude sees, a status line with the current step, and on the right the last
    annotated detection. (The `lerobot` env's OpenCV has no GUI, so ffplay draws the window.)
  - grab() hands out a frame exposed AFTER the call (no stale buffered frame) for Claude.
Closing the window (q / Esc / x) only stops the view; the arm script carries on.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

import cv2
import numpy as np

from skills.geometry import rotate_image

BAR_H, GAP = 34, 6
TITLE = "SO-101 wrist camera"


class CameraStream:
    def __init__(self, cam_cfg: dict, rotation: int = -90, capture=None, window: bool = True, sink=None,
                 fps: float = 15.0):
        """cam_cfg: config.yaml 'camera' section. capture: any object with read() -> (ok, frame)
        (default: the wrist camera opened like skills.hardware.Camera, i.e. like the calibration).
        window: show the ffplay window. sink: object with write(bytes) instead of ffplay (tests)."""
        self.wh = (int(cam_cfg.get("width", 640)), int(cam_cfg.get("height", 480)))
        self.rotation, self.period = rotation, 1.0 / fps
        if capture is None:
            from skills.hardware import Camera
            self._camera = Camera(cam_cfg["device"], *self.wh, cam_cfg.get("fourcc"), 0)
            capture, self.fourcc = self._camera.cap, self._camera.fourcc
        else:
            self._camera, self.fourcc = None, "fake"
        self.cap = capture
        self.cond = threading.Condition()
        self.frame, self.seq, self.error = None, 0, None
        self.status, self.panel = "", None
        self.running = True
        # fixed output size (raw video into ffplay needs one size): live view | gap | detection
        lw, lh = (self.wh[1], self.wh[0]) if rotation in (90, -90, 270) else self.wh
        self.live_wh = (lw, lh)
        self.out_wh = (2 * lw + GAP, lh + BAR_H)
        threading.Thread(target=self._reader, daemon=True, name="camera-reader").start()
        self.proc = None
        if sink is None and window:
            sink = self._start_ffplay()
        self.sink = sink
        if sink is not None:
            threading.Thread(target=self._writer, daemon=True, name="camera-window").start()

    # ------------------------------------------------------------------ camera
    def _reader(self):
        fails = 0
        while self.running:
            ok, f = self.cap.read()
            if not ok or f is None:
                fails += 1
                if fails > 30:
                    with self.cond:
                        self.error = "camera read failed"
                        self.cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            fails = 0
            with self.cond:
                self.frame, self.seq = f, self.seq + 1
                self.cond.notify_all()

    def grab(self, skip: int = 2, timeout: float = 3.0) -> np.ndarray:
        """A raw (unrotated) frame whose exposure started after this call: waits for `skip` new
        frames, then returns the next one."""
        with self.cond:
            target = self.seq + skip + 1
            if not self.cond.wait_for(lambda: self.seq >= target or self.error, timeout):
                raise RuntimeError("camera: no new frame within %.1f s" % timeout)
            if self.error:
                raise RuntimeError(self.error)
            f = self.frame.copy()
        if (f.shape[1], f.shape[0]) != self.wh:
            raise RuntimeError(f"camera gives {f.shape[1]}x{f.shape[0]}, intrinsics are for {self.wh[0]}x{self.wh[1]}")
        return f

    # ------------------------------------------------------------------ what the window shows
    def set_status(self, text: str):
        self.status = str(text)

    def show(self, image_rot: np.ndarray | None):
        """Put an annotated (rotated) image next to the live view; None removes it."""
        self.panel = None if image_rot is None else image_rot.copy()

    def snapshot(self):
        """(live view rotated like Claude's image or None, last annotated detection or None, status text,
        error or None), for a viewer that draws its own window (run_gui.py)."""
        with self.cond:
            f = None if self.frame is None else self.frame.copy()
            err = self.error
        live = None if f is None else rotate_image(f, self.rotation)
        panel = self.panel
        return live, None if panel is None else panel.copy(), self.status, err

    def compose(self) -> np.ndarray | None:
        """status bar over [live view | last detection], always out_wh in size."""
        with self.cond:
            f = None if self.frame is None else self.frame.copy()
        if f is None:
            return None
        lw, lh = self.live_wh
        live = rotate_image(f, self.rotation)
        if live.shape[:2] != (lh, lw):
            live = cv2.resize(live, (lw, lh))
        panel = np.full((lh, lw, 3), 30, np.uint8)
        if self.panel is not None:
            p = self.panel
            s = min(lw / p.shape[1], lh / p.shape[0])
            p = cv2.resize(p, (int(p.shape[1] * s), int(p.shape[0] * s)))
            panel[:p.shape[0], :p.shape[1]] = p
        else:
            cv2.putText(panel, "last detection shows here", (20, lh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (150, 150, 150), 1, cv2.LINE_AA)
        row = np.hstack([live, np.full((lh, GAP, 3), 40, np.uint8), panel])
        bar = np.full((BAR_H, row.shape[1], 3), 25, np.uint8)
        cv2.putText(bar, ("LIVE  " + self.status)[:110], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 230, 90), 1,
                    cv2.LINE_AA)
        return np.vstack([bar, row])

    # ------------------------------------------------------------------ window
    def _start_ffplay(self):
        exe = shutil.which("ffplay")
        if exe is None:
            raise RuntimeError("ffplay not found (sudo apt install ffmpeg)")
        w, h = self.out_wh
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-fflags", "nobuffer", "-flags", "low_delay",
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{w}x{h}",
               "-framerate", str(round(1 / self.period)), "-window_title", TITLE, "-i", "-"]
        # own session: Ctrl+C in the terminal (= stop & hold the arm) must not close the window
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        return self.proc.stdin

    def _writer(self):
        while self.running:
            t = time.monotonic()
            img = self.compose()
            if img is not None:
                try:
                    self.sink.write(img.tobytes())
                    if hasattr(self.sink, "flush"):
                        self.sink.flush()
                except (BrokenPipeError, OSError, ValueError):   # window closed: just stop drawing
                    return
            time.sleep(max(0.0, self.period - (time.monotonic() - t)))

    # ------------------------------------------------------------------ lifecycle
    def close(self):
        self.running = False
        try:
            if self.proc is not None:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        finally:
            if self._camera is not None:
                self._camera.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_stream(cam_cfg: dict, rotation: int, window: bool = True):
    """CameraStream, or None with a printed reason (the scripts then work without it)."""
    try:
        s = CameraStream(cam_cfg, rotation, window=window)
        if s.proc is not None:
            print(f"Wrist camera live in the '{TITLE}' window (closing it does not stop the arm)")
        return s
    except Exception as e:                        # noqa: BLE001
        print(f"(no live camera window: {e})")
        return None
