"""The Code and Helpers tabs of the operator GUI, and their syntax highlighting.

Code:    every block Claude writes (per task), its status (waiting for you / running / ran / error /
         stopped / rejected / refused by the safety filter / not run) and what it printed.
Helpers: functions Claude defines in blocks that ran (they persist in its namespace), with a diff
         against the previous version when Claude redefines one.
"""
from __future__ import annotations

import builtins
import html
import keyword

from PyQt5 import QtCore, QtGui, QtWidgets

from gui.helpers import HelperLibrary

STATUS = {   # status -> (label, colour)
    "waiting": ("waiting for you", "#b26a00"),
    "running": ("running...", "#1565c0"),
    "ran": ("ran", "#2e7d32"),
    "error": ("error", "#c62828"),
    "stopped": ("stopped", "#ef6c00"),
    "rejected": ("rejected", "#757575"),
    "refused": ("refused by the safety filter", "#c62828"),
    "aborted": ("not run (task aborted)", "#757575"),
}


def mono_font() -> QtGui.QFont:
    f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
    f.setPointSize(max(f.pointSize(), 10))
    return f


def _fmt(color, bold=False, italic=False, background=None) -> QtGui.QTextCharFormat:
    f = QtGui.QTextCharFormat()
    f.setForeground(QtGui.QColor(color))
    if bold:
        f.setFontWeight(QtGui.QFont.Bold)
    if italic:
        f.setFontItalic(True)
    if background:
        f.setBackground(QtGui.QColor(background))
    return f


class PythonHighlighter(QtGui.QSyntaxHighlighter):
    """Keywords, builtins, the robot's skill functions, numbers, strings and comments (one line at a time)."""

    def __init__(self, document, skill_names=()):
        super().__init__(document)
        rx = QtCore.QRegularExpression
        self.rules = [(rx(r"\b(" + "|".join(keyword.kwlist) + r")\b"), _fmt("#0033b3", bold=True)),
                      (rx(r"\b(" + "|".join(n for n in dir(builtins) if n.islower() and not n.startswith("_"))
                          + r")\b(?=\s*\()"), _fmt("#00627a")),
                      (rx(r"\b(np|math)\b"), _fmt("#00627a")),
                      (rx(r"\b\d+(\.\d+)?\b"), _fmt("#7b1fa2"))]
        if skill_names:
            self.rules.append((rx(r"\b(" + "|".join(skill_names) + r")\b(?=\s*\()"), _fmt("#d84315", bold=True)))
        self.string_rx = rx(r"\"[^\"\\\\]*(\\\\.[^\"\\\\]*)*\"|'[^'\\\\]*(\\\\.[^'\\\\]*)*'")
        self.string_fmt = _fmt("#067d17")
        self.comment_fmt = _fmt("#8c8c8c", italic=True)

    def highlightBlock(self, text):            # noqa: N802 (Qt name)
        for rx, f in self.rules:
            it = rx.globalMatch(text)
            while it.hasNext():
                m = it.next()
                self.setFormat(m.capturedStart(), m.capturedLength(), f)
        spans = []
        it = self.string_rx.globalMatch(text)
        while it.hasNext():
            m = it.next()
            spans.append((m.capturedStart(), m.capturedStart() + m.capturedLength()))
            self.setFormat(m.capturedStart(), m.capturedLength(), self.string_fmt)
        for i, ch in enumerate(text):           # a '#' outside any string starts a comment
            if ch == "#" and not any(a <= i < b for a, b in spans):
                self.setFormat(i, len(text) - i, self.comment_fmt)
                break


class DiffHighlighter(QtGui.QSyntaxHighlighter):
    def highlightBlock(self, text):            # noqa: N802 (Qt name)
        if text.startswith(("+++", "---")):
            self.setFormat(0, len(text), _fmt("#424242", bold=True))
        elif text.startswith("+"):
            self.setFormat(0, len(text), _fmt("#1b5e20", background="#e6ffec"))
        elif text.startswith("-"):
            self.setFormat(0, len(text), _fmt("#b71c1c", background="#ffebe9"))
        elif text.startswith("@@"):
            self.setFormat(0, len(text), _fmt("#1565c0"))


def _viewer(highlighter=None, skill_names=()) -> QtWidgets.QPlainTextEdit:
    v = QtWidgets.QPlainTextEdit()
    v.setReadOnly(True)
    v.setFont(mono_font())
    v.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
    if highlighter is PythonHighlighter:
        v._hl = PythonHighlighter(v.document(), skill_names)        # keep a reference
    elif highlighter is DiffHighlighter:
        v._hl = DiffHighlighter(v.document())
    return v


class CodeTab(QtWidgets.QWidget):
    """List of code blocks (task, number, status) | the selected block's code and output."""

    def __init__(self, skill_names=(), parent=None):
        super().__init__(parent)
        self.blocks: dict[str, dict] = {}
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumWidth(190)
        self.header = QtWidgets.QLabel("Claude's code blocks appear here.")
        self.header.setWordWrap(True)
        self.code = _viewer(PythonHighlighter, skill_names)
        self.out = _viewer()
        self.out.setPlaceholderText("Output of the block")
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.header)
        tl.addWidget(self.code)
        right.addWidget(top)
        right.addWidget(self.out)
        right.setSizes([300, 160])
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(self.list)
        split.addWidget(right)
        split.setSizes([200, 600])
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split)
        self.list.currentItemChanged.connect(lambda cur, _prev: self._render(cur.data(QtCore.Qt.UserRole)
                                                                             if cur else None))

    @staticmethod
    def key(task: int, n: int) -> str:
        return f"{task}:{n}"

    def add_block(self, task: int, n: int, code: str, problems=()):
        k = self.key(task, n)
        item = QtWidgets.QListWidgetItem()
        item.setData(QtCore.Qt.UserRole, k)
        self.blocks[k] = {"task": task, "n": n, "code": code, "problems": list(problems or []), "status": "waiting",
                          "detail": "", "out": "", "err": None, "item": item}
        self.list.addItem(item)
        self._refresh_item(k)
        self.list.setCurrentItem(item)

    def set_status(self, task: int, n: int, status: str, detail: str = ""):
        k = self.key(task, n)
        if k not in self.blocks:
            return
        self.blocks[k].update(status=status, detail=detail or self.blocks[k]["detail"])
        self._refresh_item(k)

    def set_output(self, task: int, n: int, out: str, err, kind):
        k = self.key(task, n)
        if k not in self.blocks:
            return
        status = {"error": "error", "stopped": "stopped"}.get(kind, "ran")
        self.blocks[k].update(out=out or "", err=err, status=status)
        self._refresh_item(k)

    def mark_unfinished(self, task: int):
        """At the end of a task: blocks still waiting were never run."""
        for b in self.blocks.values():
            if b["task"] == task and b["status"] == "waiting":
                b["status"] = "aborted"
                self._refresh_item(self.key(task, b["n"]))

    def item_text(self, task: int, n: int) -> str:
        return self.blocks[self.key(task, n)]["item"].text()

    def _refresh_item(self, k: str):
        b = self.blocks[k]
        label, color = STATUS.get(b["status"], (b["status"], "#000000"))
        b["item"].setText(f"Task {b['task']} · #{b['n']}   {label}")
        b["item"].setForeground(QtGui.QBrush(QtGui.QColor(color)))
        cur = self.list.currentItem()
        if cur is not None and cur.data(QtCore.Qt.UserRole) == k:
            self._render(k)

    def _render(self, k):
        b = self.blocks.get(k) if k else None
        if b is None:
            return
        label, color = STATUS.get(b["status"], (b["status"], "#000000"))
        self.header.setText(f"<b>Task {b['task']} · block #{b['n']}</b> &nbsp; "
                            f"<span style='color:{color}'><b>{label}</b></span>"
                            + (f" &nbsp; <i>{html.escape(b['detail'])}</i>" if b["detail"] else ""))
        if self.code.toPlainText() != b["code"]:
            self.code.setPlainText(b["code"])
        parts = []
        if b["problems"]:
            parts += ["Refused before running (safety filter):"] + [f"  {p}" for p in b["problems"]]
        if b["status"] == "rejected":
            parts.append(f"Rejected by you. Reason given to Claude: {b['detail'] or '(none)'}")
        if b["out"]:
            parts.append(b["out"].rstrip())
        if b["err"]:
            parts += ["", f"ERROR: {b['err']}"]
        text = "\n".join(parts)
        if self.out.toPlainText() != text:
            self.out.setPlainText(text)
            self.out.moveCursor(QtGui.QTextCursor.End)


class HelpersTab(QtWidgets.QWidget):
    """Functions Claude defined (current source) and the diff of its latest change."""

    def __init__(self, skill_names=(), parent=None):
        super().__init__(parent)
        self.lib = HelperLibrary()
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumWidth(190)
        self.info = QtWidgets.QLabel("Functions Claude defines in its code blocks appear here. They stay "
                                     "available to it for the rest of the session.")
        self.info.setWordWrap(True)
        self.src = _viewer(PythonHighlighter, skill_names)
        self.diff = _viewer(DiffHighlighter)
        self.diff.setPlaceholderText("Diff against the previous version (when Claude redefines it)")
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(self.info)
        tl.addWidget(self.src)
        right.addWidget(top)
        right.addWidget(self.diff)
        right.setSizes([260, 200])
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(self.list)
        split.addWidget(right)
        split.setSizes([200, 600])
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split)
        self.list.currentItemChanged.connect(lambda cur, _prev: self._render(cur.data(QtCore.Qt.UserRole)
                                                                             if cur else None))

    def names(self) -> list[str]:
        return list(self.lib.items)

    def update_from_block(self, task: int, n: int, code: str, keep=None) -> list[tuple[str, str]]:
        changes = self.lib.update(code, f"task {task} #{n}", keep)
        for name, _kind in changes:
            items = [self.list.item(i) for i in range(self.list.count())]
            item = next((it for it in items if it.data(QtCore.Qt.UserRole) == name), None)
            if item is None:
                item = QtWidgets.QListWidgetItem()
                item.setData(QtCore.Qt.UserRole, name)
                self.list.addItem(item)
            hist = self.lib.items[name]
            item.setText(f"{name}()   " + (f"changed ×{len(hist) - 1}" if len(hist) > 1 else "new"))
            self.list.setCurrentItem(item)
            self._render(name)
        return changes

    def _render(self, name):
        if not name or name not in self.lib.items:
            return
        hist = self.lib.items[name]
        self.info.setText(f"<b>{name}</b> &nbsp; defined in {hist[0][0]}"
                          + (f", last changed in {hist[-1][0]} ({len(hist)} versions)" if len(hist) > 1 else ""))
        self.src.setPlainText(self.lib.current(name))
        self.diff.setPlainText(self.lib.diff(name))
