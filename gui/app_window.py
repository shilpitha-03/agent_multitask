"""The demo window: the home page (choose a policy) and one policy page at a time.

- Claude API: the agent window (gui/main_window.py), unchanged, embedded as a page.
- XVLA / SmolVLA (and their fine-tuned versions): gui/policy_page.py (camera feed, task, Start / STOP).
Only one page holds the robot and the cameras at a time: going Home closes the page (stops it, asks
first while it runs) before another one can open. Ctrl+C in the terminal = the page's STOP; at home it
quits.
"""
from __future__ import annotations

import signal

from PyQt5 import QtCore, QtWidgets

from gui.home_page import HomePage
from gui.policy_page import PolicyPage


class AppWindow(QtWidgets.QMainWindow):
    def __init__(self, policies: list[dict], make_claude_page, make_runner, *, claude_status: str = "",
                 mode: str = "", start_key: str | None = None, install_sigint: bool = True):
        """make_claude_page(spec) -> a started gui.main_window.MainWindow; make_runner(spec) -> PolicyRunner."""
        super().__init__()
        self.policies = {p["key"]: p for p in policies}
        self.make_claude_page, self.make_runner = make_claude_page, make_runner
        self.install_sigint = install_sigint
        self.page = None                         # the open policy page (MainWindow or PolicyPage), or None
        self.page_key = None
        self._leaving = False
        self.setWindowTitle("SO-101 demo" + (f"  [{mode}]" if mode else ""))
        self.resize(1500, 900)

        self.home = HomePage(policies, claude_status=claude_status, mode=mode)
        self.home.chosen.connect(self.open_policy)
        self.home_btn = QtWidgets.QPushButton("←  Home")
        self.home_btn.setStyleSheet("QPushButton{font-size:15px;font-weight:bold;padding:6px 16px;}")
        self.home_btn.setToolTip("Stop and close this policy, back to the policy list")
        self.home_btn.clicked.connect(self.go_home)
        self.page_title = QtWidgets.QLabel("")
        self.page_title.setTextFormat(QtCore.Qt.PlainText)
        self.page_title.setStyleSheet("font-size:16px;font-weight:bold;color:#37474f;")
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(8, 6, 8, 2)
        bar.addWidget(self.home_btn)
        bar.addSpacing(12)
        bar.addWidget(self.page_title, 1)
        if mode:
            badge = QtWidgets.QLabel(mode)
            badge.setStyleSheet("background:#1565c0;color:white;font-weight:bold;padding:3px 10px;border-radius:4px;")
            bar.addWidget(badge)
        self.bar = QtWidgets.QWidget()
        self.bar.setLayout(bar)
        self.bar.hide()
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.home)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.bar)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self._sigint_hit = False
        self._install_sigint()
        self.poll = QtCore.QTimer(self)          # lets Python run its Ctrl+C handler inside Qt's loop
        self.poll.timeout.connect(self._poll)
        self.poll.start(200)
        if start_key:
            QtCore.QTimer.singleShot(0, lambda: self.open_policy(start_key))

    # ------------------------------------------------------------------ pages
    def open_policy(self, key: str):
        if self.page is not None or key not in self.policies:
            return
        spec = self.policies[key]
        try:
            if spec["kind"] == "claude":
                page = self.make_claude_page(spec)
                page.setWindowFlags(QtCore.Qt.Widget)        # a page inside this window
                page.page_closed.connect(lambda p=page: self._page_gone(p))
            else:
                page = PolicyPage(spec, self.make_runner(spec))
        except Exception as e:                   # noqa: BLE001 - e.g. a runner that fails to import
            QtWidgets.QMessageBox.critical(self, "Could not open", f"{spec.get('title')}: {type(e).__name__}: {e}")
            return
        self.page, self.page_key = page, key
        self.stack.addWidget(page)
        self.stack.setCurrentWidget(page)
        page.show()
        self.page_title.setText(spec.get("title", key))
        self.bar.show()

    def go_home(self) -> bool:
        """Close the open page (it asks first while something runs). False = the operator said no."""
        page = self.page
        if page is None:
            return True
        if isinstance(page, PolicyPage):
            if not page.close_page():
                return False
        else:
            self._leaving = True
            try:
                if not page.close():             # MainWindow.closeEvent: asks, stops, closes the session
                    return False
            finally:
                self._leaving = False
        self._remove(page)
        return True

    def _page_gone(self, page):
        """The Claude page closed by itself (e.g. Ctrl+C while idle)."""
        if page is self.page and not self._leaving:
            self._remove(page)

    def _remove(self, page):
        if page is not self.page:
            return
        self.stack.removeWidget(page)
        page.deleteLater()
        self.page = self.page_key = None
        self.stack.setCurrentWidget(self.home)
        self.bar.hide()
        self._install_sigint()                   # the Claude page's console had taken Ctrl+C

    # ------------------------------------------------------------------ Ctrl+C, log, closing
    def _install_sigint(self):
        if not self.install_sigint:
            return
        try:
            signal.signal(signal.SIGINT, lambda *_: setattr(self, "_sigint_hit", True))
        except ValueError:                       # not the main thread (tests)
            pass

    def _poll(self):
        if not self._sigint_hit:
            return
        self._sigint_hit = False
        if isinstance(self.page, PolicyPage):
            if self.page.running:
                self.page.on_stop()
            else:
                self.go_home()
        elif self.page is None:
            self.close()

    def append_log(self, text: str):
        if self.page is not None and hasattr(self.page, "append_log"):
            self.page.append_log(text)

    def closeEvent(self, e):                   # noqa: N802 (Qt name)
        if not self.go_home():
            e.ignore()
            return
        self.poll.stop()
        e.accept()
