"""The operator window: wrist camera | chat (+ decision buttons) over the Code / Helpers / Log tabs.

- Chat: a message while no task runs starts a task; during a task it is a note that goes to Claude
  with its next turn; while a free-text question waits (e.g. why a block was rejected) it answers it.
- Decision bar: the questions run_agent.py asks in the terminal (run this block? continue after a
  stop? did it work?) as buttons.
- STOP (or Esc, or Ctrl+C in the terminal): the arm holds where it is, torque on.
"""
from __future__ import annotations

import html
import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from gui.code_panel import CodeTab, HelpersTab, mono_font

# valid answers (as the Orchestrator asks them) -> (question shown, [(button, answer, style)])
PROMPTS = {
    ("y", "n", "a", "x"): ("Run this code block on the robot?",
                           [("Run on the robot", "y", "go"), ("Reject", "n", ""), ("Abort task", "a", "")]),
    ("c", "a", "x"): ("The arm is holding where it is (torque on). Tell Claude what happened and continue, or "
                      "abort the task?", [("Continue", "c", "go"), ("Abort task", "a", "")]),
    ("a", "c", "x"): ("Stop requested while Claude was thinking. Continue or abort the task?",
                      [("Continue", "c", "go"), ("Abort task", "a", "")]),
    ("y", "n", ""): ("Did the robot do what you asked?",
                     [("Yes, it worked", "y", "go"), ("No", "n", ""), ("Skip", "", "")]),
}
BUTTON_STYLE = {"go": "QPushButton{background:#2e7d32;color:white;font-weight:bold;padding:6px 14px;}",
                "": "QPushButton{padding:6px 14px;}"}


def failure_hint(msg: str) -> str:
    """What to check when the session could not start (shown under the error in the chat)."""
    m = msg.lower()
    if any(k in m for k in ("no status packet", "failed to write", "failed to read", "missing motor", "incorrect status")):
        return ("The follower arm stopped answering on its serial port. SUPPORT THE ARM: it may have lost torque "
                "(connecting reconfigures the servos with torque off when torque was not on everywhere). Check the "
                "arm's power supply and the cable from the controller board to the first servo. If a servo tripped "
                "its overload protection (e.g. after holding a stretched pose), switch the arm's power off and on. "
                "Then press Retry. Tip: python tools/pose_arm.py (Enter = hold) turns torque back on, and the GUI "
                "then attaches without reconfiguring anything.")
    if any(k in m for k in ("could not connect", "no such file", "permission denied", "could not open port")):
        return ("The arm's serial port could not be opened. Is the follower plugged in (ls /dev/serial/by-id/), "
                "does robot.port in config.yaml match, and is no other program using it?")
    if "camera" in m:
        return ("Camera problem: check camera.device in config.yaml (v4l2-ctl --list-devices) and that no other "
                "program is using it (fuser -v <device>). Or start with --no-stream.")
    if any(k in m for k in ("api_key", "auth", "credential")):
        return "Claude credentials: run `ant auth login`, or set ANTHROPIC_API_KEY in this shell, then restart."
    return "The full error is in the Log tab."


class QtStdout(QtCore.QObject):
    """sys.stdout replacement: echoes to the terminal and sends the text to the Log tab (thread-safe)."""
    text = QtCore.pyqtSignal(str)
    encoding = "utf-8"

    def __init__(self, echo=None):
        super().__init__()
        self.echo = echo

    def write(self, s):
        if self.echo is not None:
            try:
                self.echo.write(s)
            except Exception:                    # noqa: BLE001 - a closed terminal must not break the loop
                pass
        if s:
            self.text.emit(s)
        return len(s)

    def flush(self):
        if self.echo is not None:
            try:
                self.echo.flush()
            except Exception:                    # noqa: BLE001
                pass

    def isatty(self):
        return False


class ImageLabel(QtWidgets.QLabel):
    """Shows a BGR numpy image scaled to fit (keeps the aspect ratio), or a message."""

    def __init__(self, message: str):
        super().__init__(message)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background:#151515;color:#bbbbbb;border:1px solid #333;")
        self._pix = None
        self._msg = message

    def has_image(self) -> bool:
        return self._pix is not None

    def set_image(self, bgr: np.ndarray):
        img = bgr if bgr.ndim == 3 else np.stack([bgr] * 3, axis=-1)
        rgb = np.ascontiguousarray(img[..., :3][..., ::-1])
        h, w = rgb.shape[:2]
        self._pix = QtGui.QPixmap.fromImage(QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy())
        self._msg = None
        self._rescale()

    def set_message(self, text: str):
        if self._pix is None and self._msg == text:
            return
        self._pix, self._msg = None, text
        self.clear()
        self.setText(text)

    def resizeEvent(self, e):                  # noqa: N802 (Qt name)
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))


def _badge(text: str, bg: str) -> QtWidgets.QLabel:
    b = QtWidgets.QLabel(text)
    b.setStyleSheet(f"background:{bg};color:white;font-weight:bold;padding:2px 8px;border-radius:3px;")
    return b


class MainWindow(QtWidgets.QMainWindow):
    page_closed = QtCore.pyqtSignal()           # closed and shut down (the app window then goes home)

    def __init__(self, worker, console, *, dry_run: bool, confirm: bool, model: str, camera_device: str = "",
                 first_instruction: str | None = None, skill_names=None):
        super().__init__()
        self.worker, self.console = worker, console
        self.dry_run, self.confirm, self.model, self.device = dry_run, confirm, model, str(camera_device)
        self.first_instruction = (first_instruction or "").strip() or None
        self.session = None
        self.ready = self.running = False
        self.task = 0                            # task counter (code blocks are numbered per task)
        self.block = 0                           # the current task's latest block number
        self._stop_shown = False
        self._closing = False
        if skill_names is None:
            from skills import api
            skill_names = [f.__name__ for f in api.FUNCTIONS]
        self.setWindowTitle("SO-101 agent" + ("  [DRY RUN]" if dry_run else ""))
        self.resize(1500, 900)
        self._build(skill_names)
        worker.event.connect(self.on_event)
        worker.prompt.connect(self.on_prompt)
        worker.prompt_done.connect(self.on_prompt_done)
        worker.ready.connect(self.on_ready)
        worker.failed.connect(self.on_failed)
        worker.busy.connect(self.on_busy)
        self.cam_timer = QtCore.QTimer(self)
        self.cam_timer.timeout.connect(self.update_camera)
        self.cam_timer.start(66)                 # ~15 Hz, the stream's own rate
        self.poll_timer = QtCore.QTimer(self)    # lets Python run its Ctrl+C handler inside Qt's loop
        self.poll_timer.timeout.connect(self._poll)
        self.poll_timer.start(200)
        self.say("system", "Connecting to the arm and the camera ..."
                 + (" (dry run: joints are read once, no command is ever sent)" if dry_run else ""))

    # ------------------------------------------------------------------ layout
    def _build(self, skill_names):
        # left: camera
        self.live = ImageLabel("Connecting to the camera ...")
        self.detection = ImageLabel("The last detection shows here")
        live_box, det_box = QtWidgets.QGroupBox("Live (as Claude sees it)"), QtWidgets.QGroupBox("Last detection")
        for box, w in ((live_box, self.live), (det_box, self.detection)):
            QtWidgets.QVBoxLayout(box).addWidget(w)
        self.cam_status = QtWidgets.QLabel("")
        self.cam_status.setFont(mono_font())
        self.cam_status.setWordWrap(True)
        self.state_label = QtWidgets.QLabel("")
        self.state_label.setWordWrap(True)
        badges = QtWidgets.QHBoxLayout()
        badges.addWidget(_badge("DRY RUN: the arm does not move", "#1565c0") if self.dry_run
                         else _badge("LIVE: the arm moves", "#6a1b9a"))
        badges.addWidget(_badge("you approve every block", "#2e7d32") if self.confirm
                         else _badge("AUTO-RUN: blocks run without asking", "#c62828"))
        badges.addStretch(1)
        self.stop_btn = QtWidgets.QPushButton("STOP  (Esc)")
        self.stop_btn.setMinimumHeight(56)
        self.stop_btn.setStyleSheet("QPushButton{background:#c62828;color:white;font-size:20px;font-weight:bold;}"
                                    "QPushButton:disabled{background:#e0a0a0;color:#f5f5f5;}")
        self.stop_btn.setToolTip("Stop now: the arm holds where it is (torque stays on). Ctrl+C in the terminal "
                                 "does the same.")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.on_stop)
        sc = QtWidgets.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        sc.setContext(QtCore.Qt.ApplicationShortcut)
        sc.activated.connect(self.on_stop)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        cams = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        cams.addWidget(live_box)
        cams.addWidget(det_box)
        cams.setSizes([500, 300])
        ll.addWidget(cams, 1)
        ll.addWidget(self.cam_status)
        ll.addLayout(badges)
        ll.addWidget(self.state_label)
        ll.addWidget(self.stop_btn)

        # right top: chat + decision bar
        self.chat = QtWidgets.QTextBrowser()
        self.chat.setOpenLinks(False)
        self.activity = QtWidgets.QLabel("")
        self.activity.setStyleSheet("color:#555;font-style:italic;")
        self.decision = QtWidgets.QFrame()
        self.decision.setStyleSheet("QFrame{background:#fff8e1;border:1px solid #f9a825;border-radius:4px;}"
                                    "QLabel{border:none;}")
        dl = QtWidgets.QVBoxLayout(self.decision)
        self.decision_text = QtWidgets.QLabel("")
        self.decision_text.setWordWrap(True)
        self.decision_text.setStyleSheet("font-weight:bold;")
        self.decision_buttons = QtWidgets.QHBoxLayout()
        dl.addWidget(self.decision_text)
        dl.addLayout(self.decision_buttons)
        self.decision.hide()
        self.input = QtWidgets.QLineEdit()
        self.input.setPlaceholderText("Connecting ...")
        self.input.setEnabled(False)
        self.input.returnPressed.connect(self.on_send)
        self.send_btn = QtWidgets.QPushButton("Send")
        self.send_btn.setEnabled(False)
        self.send_btn.clicked.connect(self.on_send)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        chat_box = QtWidgets.QGroupBox("Chat with the robot")
        cl = QtWidgets.QVBoxLayout(chat_box)
        cl.addWidget(self.chat, 1)
        cl.addWidget(self.activity)
        cl.addWidget(self.decision)
        cl.addLayout(row)

        # right bottom: tabs
        self.code_tab = CodeTab(skill_names)
        self.helpers_tab = HelpersTab(skill_names)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono_font())
        self.log.setMaximumBlockCount(5000)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.code_tab, "Code")
        self.tabs.addTab(self.helpers_tab, "Helpers")
        self.tabs.addTab(self.log, "Log")

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(chat_box)
        right.addWidget(self.tabs)
        right.setSizes([430, 470])
        main = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main.addWidget(left)
        main.addWidget(right)
        main.setSizes([620, 880])
        self.setCentralWidget(main)

    # ------------------------------------------------------------------ chat
    def say(self, who: str, text: str):
        """who: you | note | claude | finish | system | error."""
        style = {"you": ("You", "#1a73e8"), "note": ("You → note for Claude's next turn", "#1a73e8"),
                 "claude": ("Claude", "#d84315"), "finish": ("Claude: done", "#2e7d32"),
                 "system": ("", "#666666"), "error": ("", "#c62828")}[who]
        body = html.escape(text).replace("\n", "<br>")
        if who in ("system", "error"):
            h = f"<p style='color:{style[1]};margin:4px 0'><i>{body}</i></p>"
        else:
            h = (f"<p style='margin:6px 0'><b style='color:{style[1]}'>{style[0]}</b><br>"
                 f"{'<b>' if who == 'finish' else ''}{body}{'</b>' if who == 'finish' else ''}</p>")
        self.chat.append(h)
        self.chat.moveCursor(QtGui.QTextCursor.End)

    def on_send(self):
        text = self.input.text().strip()
        waiting = self.console.waiting
        if waiting is not None and waiting[1] is None:          # a free-text question (e.g. "why?")
            self.input.clear()
            self.say("you", text or "(no reason)")
            self.console.answer(text)
            return
        if not text:
            return
        if not self.ready:
            self.say("system", "Still connecting; try again in a moment.")
            return
        self.input.clear()
        if self.running:
            if self.worker.add_note(text):
                self.say("note", text)
            return
        self.start_task(text)

    def start_task(self, text: str):
        self.running = True
        self._set_running_ui(True)
        self.say("you", text)
        self.worker.submit(text)

    # ------------------------------------------------------------------ decisions
    def on_prompt(self, msg: str, valid):
        self._clear_decision()
        if valid is None:
            self.decision_text.setText(msg.strip().rstrip(":") + "\nType it in the chat box and press Enter.")
            self._add_decision_button("No reason", "", "")
            self.input.setPlaceholderText("Reason for Claude (Enter = no reason)")
            self.input.setFocus()
        else:
            question, buttons = PROMPTS.get(tuple(valid), (msg.strip(), [(v or "Enter", v, "") for v in valid
                                                                           if v != "x"]))
            self.decision_text.setText(question)
            for label, ans, style in buttons:
                self._add_decision_button(label, ans, style)
            if tuple(valid) == ("y", "n", "a", "x"):
                self.tabs.setCurrentWidget(self.code_tab)
        self.decision.show()
        self.activity.setText("Waiting for you ...")

    def on_prompt_done(self):
        self._clear_decision()
        self.decision.hide()
        self._placeholder()

    def _add_decision_button(self, label: str, ans: str, style: str):
        self._add_button(label, lambda a=ans, lab=label: self._answer(a, lab), style)

    def _add_button(self, label: str, callback, style: str = ""):
        b = QtWidgets.QPushButton(label)
        b.setStyleSheet(BUTTON_STYLE.get(style, ""))
        b.clicked.connect(lambda _=False: callback())
        self.decision_buttons.addWidget(b)

    def decision_button(self, label: str):
        """The decision bar's button with this label, or None (used by the tests)."""
        for i in range(self.decision_buttons.count()):
            w = self.decision_buttons.itemAt(i).widget()
            if w is not None and w.text() == label and not self.decision.isHidden():
                return w
        return None

    def _answer(self, ans: str, label: str):
        self.decision.hide()
        self.say("system", f"You: {label}")
        self.console.answer(ans)

    def _clear_decision(self):
        while self.decision_buttons.count():
            w = self.decision_buttons.takeAt(0).widget()
            if w is not None:
                w.deleteLater()

    # ------------------------------------------------------------------ stop
    def on_stop(self):
        if not self.running or self.console.flag:
            return
        self.console.request_stop("STOP button")
        self._stop_shown = True
        self.say("error", "STOP: the arm holds where it is (torque on).")

    def _poll(self):
        if not self.console.flag:
            self._stop_shown = False
        elif self.console.reason == "Ctrl+C":
            if not self.running and not self._closing:
                self.close()
            elif not self._stop_shown:
                self._stop_shown = True
                self.say("error", "STOP (Ctrl+C): the arm holds where it is (torque on).")

    # ------------------------------------------------------------------ worker signals
    def on_ready(self, session):
        self.session = session
        self.ready = True
        self.input.setEnabled(True)
        self.send_btn.setEnabled(True)
        self._placeholder()
        if self.worker.orch is not None:
            self.state_label.setText(self.worker.orch.state())
        self.say("system", "Ready. Type an instruction, e.g. \"put the yellow cube in the brown cup\" or "
                           "\"clear the table\".")
        if self.first_instruction:
            self.start_task(self.first_instruction)

    def on_failed(self, msg: str):
        self.say("error", f"Could not start: {msg}")
        self.say("system", failure_hint(msg))
        self.live.set_message("Not connected")
        self.input.setPlaceholderText("Not connected: fix the problem, then press Retry")
        self._clear_decision()
        self.decision_text.setText("Not connected. Fix the problem above, then retry (full error in the Log tab).")
        self._add_button("Retry connection", self._retry, "go")
        self.decision.show()

    def _retry(self):
        if self.worker.isRunning() or self._closing:
            return
        self.decision.hide()
        self._clear_decision()
        self.say("system", "Retrying: connecting to the arm and the camera ...")
        self.live.set_message("Connecting to the camera ...")
        self.worker.start()

    def on_busy(self, busy: bool):
        self.running = busy
        self._set_running_ui(busy)
        if not busy and self.session is not None:
            self.session.status("")              # the loop leaves its last status ("thinking ...") behind

    def _set_running_ui(self, running: bool):
        self.stop_btn.setEnabled(running)
        if not running:
            self.activity.setText("")
        self._placeholder()

    def _placeholder(self):
        if not self.ready:
            return
        self.input.setPlaceholderText("Note for Claude's next turn (it reads it after the current step)"
                                      if self.running else "Type an instruction for the robot and press Enter")

    def on_event(self, kind: str, d: dict):
        if kind == "run_start":
            self.task += 1
            self.block = 0
            self.say("system", f"Task {self.task} started ({d.get('model')}). Log: {d.get('log')}")
            self.state_label.setText(d.get("state", ""))
        elif kind == "thinking":
            self.activity.setText("Claude is thinking ...")
        elif kind == "assistant":
            text = d.get("text", "").strip()
            if text and text != "REGENERATE":
                self.say("claude", text.removeprefix("REGENERATE").strip())
        elif kind == "invalid":
            self.say("system", f"Claude's reply did not follow the format ({d.get('why')}); asking again.")
        elif kind == "code":
            self.block = d["n"]
            self.code_tab.add_block(self.task, d["n"], d["code"], d.get("problems"))
            n_lines = len(d["code"].splitlines())
            self.say("system", f"Code block #{d['n']} ({n_lines} lines): see the Code tab.")
            self.tabs.setCurrentWidget(self.code_tab)
        elif kind == "decision":
            dec, reason = d.get("decision"), d.get("reason", "")
            if dec == "run":
                self.code_tab.set_status(self.task, d["n"], "running", reason)
                self.activity.setText(f"Running block #{d['n']} ... (STOP or Esc to stop the arm)")
            elif dec == "rejected":
                self.code_tab.set_status(self.task, d["n"], "rejected", reason)
            elif dec == "refused":
                self.code_tab.set_status(self.task, d["n"], "refused", reason)
                self.say("error", f"Block #{d['n']} refused by the safety filter: {reason}. Claude is told why.")
            elif dec == "aborted":
                self.code_tab.set_status(self.task, d["n"], "aborted")
        elif kind == "output":
            self.code_tab.set_output(self.task, d["n"], d.get("out", ""), d.get("err"), d.get("kind"))
            self.state_label.setText(d.get("state", ""))
            if d.get("err"):
                self.say("error", f"Block #{d['n']}: {d['err']}")
            code = self.code_tab.blocks.get(self.code_tab.key(self.task, d["n"]), {}).get("code", "")
            ns = getattr(self.worker.orch, "ns", None)
            changes = self.helpers_tab.update_from_block(self.task, d["n"], code,
                                                         keep=(lambda name: name in ns) if ns is not None else None)
            for name, how in changes:
                self.say("system", f"Claude {'defined' if how == 'new' else 'changed'} the helper {name}(): "
                                   "see the Helpers tab.")
        elif kind == "notes_delivered":
            self.say("system", "Delivered to Claude: " + " | ".join(d.get("notes", [])))
        elif kind == "finish":
            outcome, summary = d.get("outcome"), d.get("summary", "")
            self.code_tab.mark_unfinished(self.task)
            if outcome == "FINISH":
                self.say("finish", summary or "(no summary)")
            else:
                self.say("error", f"Task ended: {outcome}. {summary}")
            for n in d.get("undelivered_notes") or []:
                self.say("system", f"Not delivered (the task ended first): {n!r}. Send it again to start a task.")
        elif kind == "end":
            r = d.get("result", {})
            tok_in = (r.get("input_tokens") or 0) + (r.get("cache_read_tokens") or 0)
            self.say("system", f"{r.get('outcome')}: {r.get('turns')} code blocks, {r.get('vision_calls')} vision "
                               f"calls, {r.get('wall_s')} s, {tok_in} input / {r.get('output_tokens')} output tokens. "
                               f"Log: {r.get('log')}")
            if r.get("holding_at_end"):
                self.say("error", f"Still holding the {r['holding_at_end']}.")
        elif kind == "crash":
            self.say("error", f"The agent loop crashed: {d.get('error')} (the arm holds; details in the terminal)")

    # ------------------------------------------------------------------ camera
    def update_camera(self):
        st = getattr(self.session, "stream", None) if self.session is not None else None
        if st is None:
            if self.ready:
                self.live.set_message("No live camera stream (started with --no-stream, or the camera failed to "
                                      "open: see the Log tab). Captures for Claude still work.")
            return
        live, panel, status, err = st.snapshot()
        if err:
            self.live.set_message(f"Camera error: {err}\n\nIs another program using the camera? Check with:\n"
                                  f"fuser -v {self.device}\nthen restart run_gui.py.")
        elif live is not None:
            self.live.set_image(live)
        else:
            self.live.set_message("Waiting for the first camera frame ...")
        if panel is not None:
            self.detection.set_image(panel)
        self.cam_status.setText(status or "")

    def append_log(self, text: str):
        cur = self.log.textCursor()
        cur.movePosition(QtGui.QTextCursor.End)
        cur.insertText(text)
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()

    # ------------------------------------------------------------------ closing
    def closeEvent(self, e):                   # noqa: N802 (Qt name)
        if self._closing:
            e.accept()
            return
        if self.running:
            r = QtWidgets.QMessageBox.question(
                self, "Quit", "A task is running. Stop the arm (it holds where it is, torque on) and quit?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if r != QtWidgets.QMessageBox.Yes:
                e.ignore()
                return
        self._closing = True
        self.say("system", "Closing: stopping, then closing the session ...")
        self.console.shutdown()
        self.worker.shutdown()
        deadline = time.time() + 30
        while self.worker.isRunning() and time.time() < deadline:
            QtWidgets.QApplication.processEvents()
            self.worker.wait(50)
        self.cam_timer.stop()
        self.poll_timer.stop()
        e.accept()
        self.page_closed.emit()
