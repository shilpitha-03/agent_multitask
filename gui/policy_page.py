"""The page for one learned policy (XVLA, SmolVLA, ...): live camera feed, task box, Start, STOP, log.

PolicyWorker (a thread) owns the runner (gui/policy_runner.py):
  connect -> live view (runner.observe(), ~15 Hz) while the weights load in a second thread
  Start   -> runner.reset(task), then runner.step(task) at the runner's rate until STOP / the time limit
  after an episode, STOP or an error: runner.hold() (the arm holds where it is, torque on), then the
  live view again. Leaving the page: runner.disconnect() (torque stays on).
The window pulls the latest images with a timer, so a fast policy never floods the GUI.
"""
from __future__ import annotations

import threading
import time
import traceback

from PyQt5 import QtCore, QtGui, QtWidgets

from gui.code_panel import mono_font
from gui.main_window import ImageLabel
from gui.policy_runner import NotLinked, is_linked, rate

PREVIEW_HZ = 15.0
STATES = {  # state -> (chip text, colour)
    "connecting": ("Connecting ...", "#757575"), "loading": ("Loading the policy ...", "#1565c0"),
    "camera": ("Camera only: not linked", "#ef6c00"), "ready": ("Ready", "#2e7d32"),
    "running": ("RUNNING: the arm moves", "#6a1b9a"), "homing": ("GOING TO REST: the arm moves", "#6a1b9a"),
    "error": ("Error", "#c62828"),
    "closed": ("Closed", "#757575")}


def banner_text(spec: dict) -> str:
    """The line under the title: what this page will really do ('' = a linked policy, live)."""
    linked = is_linked(spec)
    if spec.get("fake_camera"):
        return ("<b>Fake camera, pretend policy:</b> no camera, no robot, no model. Start runs a pretend episode, "
                "to test the page.")
    if spec.get("dry_run"):
        if linked:
            return ("<b>Dry run:</b> the policy runs on the real camera and joint readings, but no action is sent "
                    "and nothing is written to the servos: the arm does not move.")
        return ("<b>Dry run, not linked yet:</b> the real camera; no robot, no model. Start runs a pretend "
                "episode, to test the page.")
    if not linked:
        return ("<b>Not linked to a policy yet: camera only.</b> Set its <tt>checkpoint</tt> in policies.yaml "
                "(see docs/GUI_POLICIES.md); Start is disabled until then.")
    return ""


class PolicyWorker(QtCore.QThread):
    state = QtCore.pyqtSignal(str, str)          # state (STATES key), detail
    message = QtCore.pyqtSignal(str)             # a line for the page's log
    episode_done = QtCore.pyqtSignal(object)     # {"task", "steps", "seconds", "reason"}

    def __init__(self, runner, parent=None):
        super().__init__(parent)
        self.runner = runner
        self._lock = threading.Lock()
        self._frames: dict = {}
        self._info: dict = {}
        self._request = None
        self._stop = threading.Event()
        self._quit = threading.Event()
        self.loaded = False
        self.load_error = ""
        self.current = ""

    # ------------------------------------------------------------------ called from the GUI thread
    def start_episode(self, task: str, seconds: float):
        with self._lock:
            self._request = ("episode", task, float(seconds))
        self._stop.clear()

    def go_home(self):
        with self._lock:
            self._request = ("home",)
        self._stop.clear()

    def stop_episode(self):
        with self._lock:
            self._request = None
        self._stop.set()

    def shutdown(self):
        self.stop_episode()
        self._quit.set()

    def latest(self):
        with self._lock:
            return dict(self._frames), dict(self._info)

    # ------------------------------------------------------------------ the thread
    def _set(self, state: str, detail: str = ""):
        self.current = state
        self.state.emit(state, detail)

    def _publish(self, frames, info=None):
        with self._lock:
            if frames:
                self._frames = dict(frames)
            self._info = dict(info or {})

    def _load(self):
        try:
            self.message.emit(self.runner.load() or "policy loaded")
            self.loaded = True
            if self.current == "loading":
                self._set("ready", "Type a task and press Start")
        except Exception as e:                   # noqa: BLE001 - shown on the page
            self.load_error = f"{type(e).__name__}: {e}"
            self.message.emit("loading the policy failed:\n" + traceback.format_exc())
            if self.current == "loading":
                self._set("error", f"Loading the policy failed: {self.load_error}")

    def run(self):
        self._quit.clear()
        self._stop.clear()
        self._request = None
        self.loaded, self.load_error = False, ""
        self._set("connecting", "Connecting to the robot and the cameras ...")
        try:
            self.message.emit(self.runner.connect() or "connected")
        except Exception as e:                   # noqa: BLE001
            self.message.emit("connect failed:\n" + traceback.format_exc())
            self._set("error", f"Could not connect: {type(e).__name__}: {e}")
            try:
                self.runner.disconnect()
            except Exception:                    # noqa: BLE001
                pass
            return
        if self.runner.linked:
            self._set("loading", "Loading the policy weights (the camera keeps running) ...")
            threading.Thread(target=self._load, daemon=True, name="policy-load").start()
        else:
            self._set("camera", "Camera only: this policy is not linked yet (policies.yaml)")
        fails = 0
        try:
            while not self._quit.is_set():
                with self._lock:
                    req, self._request = self._request, None
                if req is not None:
                    if req[0] == "home":
                        self._home()
                    elif self.loaded:
                        self._episode(*req[1:])
                    else:
                        self.message.emit("Start ignored: the policy is not loaded")
                    continue
                try:
                    self._publish(self.runner.observe())
                    fails = 0
                except Exception as e:           # noqa: BLE001
                    fails += 1
                    if fails in (1, 30):
                        self.message.emit(f"camera: {type(e).__name__}: {e}")
                self._quit.wait(1.0 / PREVIEW_HZ)
        finally:
            try:
                self.runner.disconnect()
                self.message.emit("disconnected (torque unchanged: the arm holds)")
            except Exception as e:               # noqa: BLE001
                self.message.emit(f"disconnect: {type(e).__name__}: {e}")
            self._set("closed", "")

    def _home(self):
        """runner.go_home (slowly to the rest pose); STOP interrupts it. Then hold, and back to the live view."""
        before = self.current
        self._stop.clear()
        self._set("homing", "Going to the rest pose (STOP holds the arm where it is)")
        try:
            self.message.emit(self.runner.go_home(self._stop, self.message.emit) or "at the rest pose")
        except Exception as e:                   # noqa: BLE001 - shown on the page
            self.message.emit(f"go to rest: {type(e).__name__}: {e}")
        finally:
            try:
                self.runner.hold()
            except Exception as e:               # noqa: BLE001
                self.message.emit(f"hold failed: {type(e).__name__}: {e}")
        if not self._quit.is_set():
            back = before if before in ("loading", "ready") else "ready"
            if back == "ready" and not self.loaded:
                back = "loading"
            self._set(back, "Type a task and press Start" if back == "ready" else
                      "Loading the policy weights (the camera keeps running) ...")

    def _episode(self, task: str, seconds: float):
        self._stop.clear()
        self._set("running", f"Running: {task}")
        self.message.emit(f"episode: {task!r}, at most {seconds:.0f} s")
        period = 1.0 / max(self.runner.fps, 1e-3)
        n, recent, reason = 0, [], "time limit"
        t0 = time.perf_counter()
        try:
            self.runner.reset(task)
            while True:
                if self._stop.is_set() or self._quit.is_set():
                    reason = "stopped"
                    break
                elapsed = time.perf_counter() - t0
                if elapsed >= seconds:
                    break
                ts = time.perf_counter()
                frames = self.runner.step(task)
                n += 1
                recent = (recent + [ts])[-30:]
                self._publish(frames, {"steps": n, "elapsed": elapsed, "seconds": seconds, "hz": rate(recent),
                                       "task": task})
                dt = time.perf_counter() - ts
                if dt < period:
                    self._stop.wait(period - dt)
        except NotLinked as e:
            reason = f"not linked: {e}"
        except Exception as e:                   # noqa: BLE001
            reason = f"error: {type(e).__name__}: {e}"
            self.message.emit("the policy step failed:\n" + traceback.format_exc())
        finally:
            try:
                self.runner.hold()
            except Exception as e:               # noqa: BLE001
                self.message.emit(f"hold failed: {type(e).__name__}: {e}")
        took = time.perf_counter() - t0
        self.message.emit(f"episode ended ({reason}): {n} steps in {took:.1f} s; the arm holds where it is")
        self.episode_done.emit({"task": task, "steps": n, "seconds": took, "reason": reason})
        self._publish(None)
        if not self._quit.is_set():
            self._set("ready", "Episode over: the arm holds where it is. Start again, or go Home.")


class PolicyPage(QtWidgets.QWidget):
    def __init__(self, spec: dict, runner, parent=None):
        super().__init__(parent)
        self.spec, self.runner = spec, runner
        self.state = ""
        self.closing = False
        self.dry = bool(spec.get("dry_run") or spec.get("fake_camera"))
        self.worker = PolicyWorker(runner, self)
        self._build()
        self.worker.state.connect(self.on_state)
        self.worker.message.connect(self.log_line)
        self.worker.episode_done.connect(self.on_episode_done)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_view)
        self.timer.start(66)
        self.worker.start()

    # ------------------------------------------------------------------ layout
    def _build(self):
        title = QtWidgets.QLabel(self.spec.get("title", ""))
        title.setTextFormat(QtCore.Qt.PlainText)
        title.setStyleSheet("font-size:22px;font-weight:bold;")
        sub = QtWidgets.QLabel(self.spec.get("subtitle", ""))
        sub.setTextFormat(QtCore.Qt.PlainText)
        sub.setStyleSheet("color:#555;")
        sub.setWordWrap(True)
        ck = self.spec.get("checkpoint")
        self.ckpt = QtWidgets.QLabel(f"checkpoint: {ck}" if ck else "checkpoint: not set")
        self.ckpt.setFont(mono_font())
        self.ckpt.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.chip = QtWidgets.QLabel("")
        head = QtWidgets.QGridLayout()
        head.addWidget(title, 0, 0)
        head.addWidget(self.chip, 0, 1, QtCore.Qt.AlignRight)
        head.addWidget(sub, 1, 0)
        head.addWidget(self.ckpt, 2, 0, 1, 2)
        self.banner = QtWidgets.QLabel(banner_text(self.spec))
        self.banner.setWordWrap(True)
        dry = self.dry
        self.banner.setStyleSheet("border-radius:4px;padding:6px;" + (
            "background:#e3f2fd;border:1px solid #1565c0;" if dry else "background:#fff3e0;border:1px solid #ef6c00;"))
        self.banner.setVisible(bool(self.banner.text()))
        mode = QtWidgets.QLabel("DRY RUN: the arm does not move" if dry else
                                "LIVE: the arm moves" if is_linked(self.spec) else "camera only")
        mode.setStyleSheet("background:%s;color:white;font-weight:bold;padding:2px 8px;border-radius:3px;"
                           % ("#1565c0" if dry else "#6a1b9a" if is_linked(self.spec) else "#757575"))
        head.addWidget(mode, 1, 1, QtCore.Qt.AlignRight)

        # cameras
        self.cam_labels: dict = {}
        self.cam_boxes: dict = {}
        self.cam_grid = QtWidgets.QGridLayout()
        cams_w = QtWidgets.QWidget()
        cams_w.setLayout(self.cam_grid)
        for name in (self.spec.get("cameras") or {"camera": {}}):
            self._camera_label(name)

        # controls
        self.task = QtWidgets.QComboBox()
        self.task.setEditable(True)
        self.task.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        for t in self.spec.get("tasks") or []:
            self.task.addItem(str(t))
        self.task.lineEdit().setPlaceholderText("Language instruction for the policy")
        self.task.setMinimumWidth(320)
        self.seconds = QtWidgets.QSpinBox()
        self.seconds.setRange(5, 600)
        self.seconds.setSuffix(" s")
        self.seconds.setValue(int(self.spec.get("episode_s") or 60))
        self.start_btn = QtWidgets.QPushButton("Start policy")
        self.start_btn.setMinimumHeight(48)
        self.start_btn.setStyleSheet("QPushButton{background:#2e7d32;color:white;font-size:17px;font-weight:bold;}"
                                     "QPushButton:disabled{background:#a5c8a7;color:#f5f5f5;}")
        self.start_btn.clicked.connect(self.on_start)
        self.stop_btn = QtWidgets.QPushButton("STOP  (Esc)")
        self.stop_btn.setMinimumHeight(56)
        self.stop_btn.setStyleSheet("QPushButton{background:#c62828;color:white;font-size:20px;font-weight:bold;}"
                                    "QPushButton:disabled{background:#e0a0a0;color:#f5f5f5;}")
        self.stop_btn.setToolTip("Stop now: the arm holds where it is (torque stays on).")
        self.stop_btn.clicked.connect(self.on_stop)
        sc = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        sc.setContext(QtCore.Qt.WindowShortcut)
        sc.activated.connect(self.on_stop)
        self.home_btn = QtWidgets.QPushButton("Go to rest")
        self.home_btn.setMinimumHeight(36)
        self.home_btn.setToolTip("Move the arm slowly to the rest pose (poses.yaml 'rest', as the agent's go_rest). "
                                 "The gripper stays as it is. STOP (Esc) holds the arm where it is.")
        self.home_btn.clicked.connect(self.on_home)
        self.home_btn.setVisible(bool(getattr(self.runner, "can_go_home", False)))
        self.retry_btn = QtWidgets.QPushButton("Retry connection")
        self.retry_btn.clicked.connect(self.on_retry)
        self.retry_btn.hide()
        self.detail = QtWidgets.QLabel("")
        self.detail.setWordWrap(True)
        self.progress = QtWidgets.QLabel("")
        self.progress.setFont(mono_font())
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono_font())
        self.log.setMaximumBlockCount(3000)

        form = QtWidgets.QFormLayout()
        form.addRow("Task", self.task)
        form.addRow("Time limit", self.seconds)
        ctl = QtWidgets.QVBoxLayout()
        ctl.addLayout(form)
        ctl.addWidget(self.start_btn)
        ctl.addWidget(self.stop_btn)
        ctl.addWidget(self.home_btn)
        ctl.addWidget(self.retry_btn)
        ctl.addWidget(self.detail)
        ctl.addWidget(self.progress)
        log_box = QtWidgets.QGroupBox("Log")
        QtWidgets.QVBoxLayout(log_box).addWidget(self.log)
        ctl.addWidget(log_box, 1)
        right = QtWidgets.QWidget()
        right.setLayout(ctl)
        right.setMinimumWidth(380)
        right.setMaximumWidth(520)

        body = QtWidgets.QHBoxLayout()
        body.addWidget(cams_w, 1)
        body.addWidget(right)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(head)
        lay.addWidget(self.banner)
        lay.addLayout(body, 1)
        self._buttons()

    def _camera_label(self, name: str):
        lab = ImageLabel(f"{name}: connecting ...")
        lab.setMinimumSize(320, 240)
        box = QtWidgets.QGroupBox(f"Camera: {name}")
        QtWidgets.QVBoxLayout(box).addWidget(lab)
        self.cam_labels[name], self.cam_boxes[name] = lab, box
        n = len(self.cam_boxes) - 1
        cols = 1 if len(self.cam_boxes) == 1 else 2
        self.cam_grid.addWidget(box, n // cols, n % cols)
        if len(self.cam_boxes) == 2:                    # 2 cameras: side by side
            first = next(iter(self.cam_boxes.values()))
            self.cam_grid.removeWidget(first)
            self.cam_grid.addWidget(first, 0, 0)
            self.cam_grid.removeWidget(box)
            self.cam_grid.addWidget(box, 0, 1)
        return lab

    # ------------------------------------------------------------------ state
    def on_state(self, state: str, detail: str):
        self.state = state
        text, colour = STATES.get(state, (state, "#757575"))
        if state == "running" and self.dry:
            text = "RUNNING (dry run: the arm does not move)"
        self.chip.setText(text)
        self.chip.setStyleSheet(f"background:{colour};color:white;font-weight:bold;padding:4px 10px;"
                                "border-radius:4px;font-size:14px;")
        self.detail.setText(detail)
        self.detail.setStyleSheet("color:#c62828;font-weight:bold;" if state == "error" else "color:#333;")
        self.retry_btn.setVisible(state == "error" and not self.worker.isRunning() and not self.closing)
        if state == "error" and self.worker.isRunning() is False:
            for lab in self.cam_labels.values():
                if not lab.has_image():
                    lab.set_message("Not connected (see the log)")
        self._buttons()
        if state == "error" and not self.worker.isRunning():
            QtCore.QTimer.singleShot(200, self._show_retry)

    def _show_retry(self):
        self.retry_btn.setVisible(self.state == "error" and not self.worker.isRunning() and not self.closing)

    def _buttons(self):
        running = self.state in ("running", "homing")
        self.start_btn.setEnabled(self.state == "ready" and self.worker.loaded)
        self.stop_btn.setEnabled(running)
        self.home_btn.setEnabled(self.state in ("ready", "loading") and bool(getattr(self.runner, "can_go_home", False)))
        self.task.setEnabled(not running)
        self.seconds.setEnabled(not running)

    @property
    def running(self) -> bool:
        return self.state in ("running", "homing")

    # ------------------------------------------------------------------ actions
    def on_start(self):
        task = self.task.currentText().strip()
        if not task:
            self.detail.setText("Type a task (language instruction) first.")
            self.task.setFocus()
            return
        if not (self.state == "ready" and self.worker.loaded):
            return
        self.start_btn.setEnabled(False)
        self.log_line(f"Start: {task!r}")
        self.worker.start_episode(task, self.seconds.value())

    def on_home(self):
        if self.state not in ("ready", "loading") or not getattr(self.runner, "can_go_home", False):
            return
        self.home_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.log_line("Go to rest")
        self.worker.go_home()

    def on_stop(self):
        if self.running:
            self.worker.stop_episode()
            self.log_line("STOP: the arm holds where it is (torque on)")

    def on_retry(self):
        if self.worker.isRunning() or self.closing:
            return
        self.retry_btn.hide()
        self.log_line("Retrying the connection ...")
        self.worker.start()

    def on_episode_done(self, d: dict):
        self.progress.setText(f"Last episode: {d['steps']} steps in {d['seconds']:.1f} s ({d['reason']})")

    def log_line(self, text: str):
        self.append_log(time.strftime("%H:%M:%S ") + text.rstrip("\n") + "\n")

    def append_log(self, text: str):
        cur = self.log.textCursor()
        cur.movePosition(QtGui.QTextCursor.End)
        cur.insertText(text)
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()

    def update_view(self):
        frames, info = self.worker.latest()
        for name, rgb in frames.items():
            lab = self.cam_labels.get(name) or self._camera_label(name)
            if rgb is not None and getattr(rgb, "ndim", 0) >= 2:
                lab.set_image(rgb[..., ::-1] if rgb.ndim == 3 else rgb)      # RGB -> BGR for ImageLabel
        if info and self.running:
            self.progress.setText(f"{info['elapsed']:5.1f} / {info['seconds']:.0f} s   {info['steps']} steps   "
                                  f"{info['hz']:4.1f} Hz")
        for name, lab in self.cam_labels.items():
            if not lab.has_image() and self.state in ("loading", "ready", "camera"):
                lab.set_message(f"{name}: waiting for frames ...")

    # ------------------------------------------------------------------ leaving
    def close_page(self) -> bool:
        """Stop and disconnect (asks first while the policy runs). False = the operator said no."""
        if self.running:
            r = QtWidgets.QMessageBox.question(
                self, "Leave", "The policy is running. Stop it (the arm holds where it is, torque on) and leave?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if r != QtWidgets.QMessageBox.Yes:
                return False
        self.closing = True
        self.worker.shutdown()
        deadline = time.time() + 20
        while self.worker.isRunning() and time.time() < deadline:
            QtWidgets.QApplication.processEvents()
            self.worker.wait(50)
        self.timer.stop()
        return True
