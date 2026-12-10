"""The home page: one card per policy in policies.yaml. Click anywhere on a card (or press its number) to
open it."""
from __future__ import annotations

import html

from PyQt5 import QtCore, QtGui, QtWidgets

from gui.policy_runner import is_linked


class PolicyCard(QtWidgets.QFrame):
    clicked = QtCore.pyqtSignal(str)

    def __init__(self, spec: dict, number: int, status: str, colour: str):
        super().__init__()
        self.key = spec["key"]
        self.setObjectName("card")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setStyleSheet("#card{background:white;border:1px solid #cfd8dc;border-radius:8px;}"
                           "#card:hover{border:2px solid #1a73e8;}")
        title = QtWidgets.QLabel(f"<span style='color:#90a4ae'>{number}</span>&nbsp;&nbsp;"
                                 f"{html.escape(spec.get('title', ''))}")
        title.setStyleSheet("font-size:20px;font-weight:bold;border:none;")
        sub = QtWidgets.QLabel(spec.get("subtitle", ""))
        sub.setTextFormat(QtCore.Qt.PlainText)
        sub.setWordWrap(True)
        sub.setStyleSheet("color:#455a64;border:none;")
        self.status_label = QtWidgets.QLabel(status)
        self.status_label.setTextFormat(QtCore.Qt.PlainText)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color:{colour};font-weight:bold;border:none;")
        self.setToolTip(f"Open {spec.get('title', '')}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addStretch(1)
        lay.addWidget(self.status_label)
        self.setMinimumHeight(130)

    # the whole card is the button (its labels pass mouse events up to it)
    def mousePressEvent(self, e):              # noqa: N802 (Qt name)
        if e.button() == QtCore.Qt.LeftButton:
            e.accept()
        else:
            super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):            # noqa: N802 (Qt name)
        if e.button() == QtCore.Qt.LeftButton and self.rect().contains(e.pos()):
            self.clicked.emit(self.key)
        else:
            super().mouseReleaseEvent(e)


def card_status(spec: dict, claude_status: str = "") -> tuple[str, str]:
    """(status line, colour) shown on a card."""
    if spec["kind"] == "claude":
        return claude_status or "Uses the arm, the wrist camera and the Claude API", "#2e7d32"
    if spec.get("fake_camera"):
        return "Fake camera, pretend policy (UI test)", "#1565c0"
    if is_linked(spec):
        return ("Dry run: the policy runs, no action is sent" if spec.get("dry_run") else "Linked: ready to run",
                "#1565c0" if spec.get("dry_run") else "#2e7d32")
    return ("Not linked yet: camera + pretend episode" if spec.get("dry_run") else "Not linked yet: camera only",
            "#ef6c00")


class HomePage(QtWidgets.QWidget):
    chosen = QtCore.pyqtSignal(str)

    def __init__(self, policies: list[dict], *, claude_status: str = "", mode: str = ""):
        super().__init__()
        self.policies = policies
        self.cards: dict[str, PolicyCard] = {}
        head = QtWidgets.QLabel("SO-101: choose a policy")
        head.setStyleSheet("font-size:28px;font-weight:bold;")
        sub = QtWidgets.QLabel("Pick what drives the arm. ← Home (top left) brings you back here. On every page, STOP "
                               "(or Esc) stops the arm where it is, torque on.")
        sub.setWordWrap(True)
        sub.setStyleSheet("color:#455a64;font-size:14px;")
        top = QtWidgets.QHBoxLayout()
        top.addWidget(head, 1)
        if mode:
            badge = QtWidgets.QLabel(mode)
            badge.setStyleSheet("background:#1565c0;color:white;font-weight:bold;padding:4px 10px;border-radius:4px;")
            top.addWidget(badge)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(32, 24, 32, 24)
        lay.addLayout(top)
        lay.addWidget(sub)
        groups: dict[str, list] = {}
        for p in policies:
            groups.setdefault(p.get("group") or "", []).append(p)
        number = 0
        for g, items in groups.items():
            if g:
                gl = QtWidgets.QLabel(g)
                gl.setTextFormat(QtCore.Qt.PlainText)
                gl.setStyleSheet("font-size:15px;font-weight:bold;color:#37474f;margin-top:14px;")
                lay.addWidget(gl)
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(16)
            for p in items:
                number += 1
                text, colour = card_status(p, claude_status)
                card = PolicyCard(p, number, text, colour)
                card.clicked.connect(self.chosen.emit)
                self.cards[p["key"]] = card
                row.addWidget(card, 1)
                if number <= 9:
                    sc = QtWidgets.QShortcut(QtGui.QKeySequence(str(number)), self)
                    sc.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
                    sc.activated.connect(lambda k=p["key"]: self.chosen.emit(k))
            lay.addLayout(row)
        lay.addStretch(1)
        self.setStyleSheet("HomePage{background:#f5f7f8;}")
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
