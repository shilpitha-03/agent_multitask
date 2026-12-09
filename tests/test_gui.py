"""gui/: the operator window, offscreen, with the fake arm / camera / Claude of test_api and test_agent.
No robot, no camera, no API, no display."""
import os
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
pytest.importorskip("PyQt5")
from PyQt5 import QtWidgets  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_agent import FakeClient, code  # noqa: E402
from test_api import CAP, CFG, make  # noqa: E402,F401  (fixture)

from agent.orchestrator import Orchestrator  # noqa: E402
from gui.console import GuiConsole  # noqa: E402
from gui.helpers import HelperLibrary, extract_helpers  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_for(app, cond, timeout=15.0, what="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


# ---------------------------------------------------------------- GuiConsole
def _ask_in_thread(con, msg, valid):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("ans", con.prompt(msg, valid)), daemon=True)
    t.start()
    for _ in range(200):
        if con.waiting is not None:
            break
        time.sleep(0.005)
    return t, out


def test_console_prompt_waits_for_the_answer():
    con = GuiConsole(install_sigint=False)
    asked, done = [], []
    con.set_handlers(lambda m, v: asked.append((m, v)), lambda: done.append(1))
    t, out = _ask_in_thread(con, "Run this code on the robot? y = run: ", ["y", "n", "a", "x"])
    assert con.waiting is not None and asked == [("Run this code on the robot? y = run: ", ["y", "n", "a", "x"])]
    con.answer("maybe")                          # not a valid answer: keeps waiting
    con.answer("Y")
    t.join(2)
    assert out["ans"] == "y" and done == [1] and con.waiting is None


def test_console_free_text_keeps_case():
    con = GuiConsole(install_sigint=False)
    t, out = _ask_in_thread(con, "Why? ", None)
    con.answer("  Cube Is Behind The Cup ")
    t.join(2)
    assert out["ans"] == "Cube Is Behind The Cup"


def test_console_stop_answers_x_and_sets_the_flag():
    con = GuiConsole(install_sigint=False)
    t, out = _ask_in_thread(con, "c = continue, a = abort: ", ["c", "a", "x"])
    con.request_stop()
    t.join(2)
    assert out["ans"] == "x" and con.requested() and con.reason == "STOP button"
    con.clear()
    assert not con.requested()


def test_console_after_shutdown_answers_x_at_once():
    con = GuiConsole(install_sigint=False)
    con.shutdown()
    assert con.prompt("Did it work? ", ["y", "n", ""]) == "x" and con.requested()


# ---------------------------------------------------------------- helpers
def test_extract_helpers():
    src = 'def go(x):\n    return pick(x)\n\nclass Plan:\n    pass\n\nprint(go("red cube"))\nfor i in range(2):\n' \
          '    def inner():\n        pass\n'
    h = extract_helpers(src)
    assert list(h) == ["go", "Plan"] and h["go"] == "def go(x):\n    return pick(x)"
    assert extract_helpers("def broken(:\n") == {}


def test_helper_library_tracks_versions_and_diffs():
    lib = HelperLibrary()
    assert lib.update("def f():\n    return 1\n", "task 1 #1") == [("f", "new")]
    assert lib.update("def f():\n    return 1\n", "task 1 #2") == []                   # unchanged
    assert lib.update("def f():\n    return 2\nx = 1", "task 1 #3") == [("f", "changed")]
    d = lib.diff("f")
    assert "-    return 1" in d and "+    return 2" in d and "task 1 #1" in d and "task 1 #3" in d
    assert lib.update("def g(): pass", "t", keep=lambda n: False) == [] and "g" not in lib.items


# ---------------------------------------------------------------- the window, end to end
class FakeCapture:
    def __init__(self, frame):
        self.frame = frame

    def read(self):
        time.sleep(0.02)
        return True, self.frame.copy()


BLOCK = ('def greet(name):\n    print("hello", name)\n\ngreet("operator")\nprint("holding:", is_holding())')
BLOCK2 = ('def greet(name):\n    print("hi again,", name)\n\ngreet("operator")')


def _window(app, make, tmp_path, replies, confirm=True):
    import cv2

    from gui.main_window import MainWindow
    from gui.worker import AgentWorker
    from skills.stream import CameraStream
    s, _ = make()
    console = GuiConsole(install_sigint=False)
    s.console = console
    frame = cv2.imread(str(CAP / "raw.png"))
    s.stream = CameraStream(CFG["camera"], -90, capture=FakeCapture(frame), window=False)
    client = FakeClient(replies)
    worker = AgentWorker(console, lambda: s,
                         lambda sess, ev: Orchestrator(sess, client, log_root=tmp_path / "agent", confirm=confirm,
                                                       events=ev))
    win = MainWindow(worker, console, dry_run=False, confirm=confirm, model="fake", camera_device="/dev/fake")
    win.show()
    worker.start()
    wait_for(app, lambda: win.ready, what="the session")
    return win, worker, s, client


def _close(app, win, worker, s):
    win.close()
    wait_for(app, lambda: not worker.isRunning(), what="the worker to end")
    s.stream.close()


def test_window_runs_a_task_end_to_end(app, make, tmp_path):
    shot = os.environ.get("GUI_SCREENSHOT")
    win, worker, s, client = _window(app, make, tmp_path, [
        "Define a greeting helper and check the gripper.\n```python\n" + BLOCK + "\n```",
        "Change the greeting.\n```python\n" + BLOCK2 + "\n```",
        "FINISH: greeted the operator twice"])
    try:
        wait_for(app, lambda: win.live.has_image(), what="a camera frame")
        win.input.setText("greet me")
        win.on_send()
        wait_for(app, lambda: win.decision_button("Run on the robot") is not None, what="the Run button")
        assert "#1" in win.code_tab.item_text(1, 1) and "waiting for you" in win.code_tab.item_text(1, 1)
        assert 'greet("operator")' in win.code_tab.code.toPlainText()
        win.input.setText("the cube is behind the cup")         # a note while the task runs
        win.on_send()
        win.decision_button("Run on the robot").click()
        wait_for(app, lambda: "ran" in win.code_tab.item_text(1, 1), what="block 1 to run")
        wait_for(app, lambda: win.decision_button("Run on the robot") is not None and 2 in
                 [b["n"] for b in win.code_tab.blocks.values()], what="block 2")
        if shot:
            win.grab().save(shot.replace(".png", "_waiting.png"))
        win.decision_button("Run on the robot").click()
        wait_for(app, lambda: win.decision_button("Yes, it worked") is not None, what="the success question")
        win.decision_button("Yes, it worked").click()
        wait_for(app, lambda: not win.running, what="the task to end")
        app.processEvents()
        chat = win.chat.toPlainText()
        assert "Define a greeting helper and check the gripper." in chat
        assert "greeted the operator twice" in chat and "You: Run on the robot" in chat
        assert "Delivered to Claude: the cube is behind the cup" in chat
        user_msgs = [str(m["content"]) for m in client.requests[-1]["messages"] if m["role"] == "user"]
        assert sum("Message from the operator: the cube is behind the cup" in m for m in user_msgs) == 1
        assert "hello operator" in win.code_tab.blocks["1:1"]["out"] and "ran" in win.code_tab.item_text(1, 2)
        assert win.helpers_tab.names() == ["greet"] and "changed" in win.helpers_tab.list.item(0).text()
        assert "+    print(\"hi again,\", name)" in win.helpers_tab.diff.toPlainText()
        assert not win.stop_btn.isEnabled()
        if shot:
            win.tabs.setCurrentWidget(win.helpers_tab)
            app.processEvents()
            win.grab().save(shot)
    finally:
        _close(app, win, worker, s)


def test_window_stop_and_abort(app, make, tmp_path):
    slow = 'for i in range(3):\n    look("scene")\n    look("home_look")\nprint("done")'
    win, worker, s, client = _window(app, make, tmp_path, ["Move around.\n```python\n" + slow + "\n```",
                                                           "FINISH: unused"])
    try:
        win.input.setText("move around")
        win.on_send()
        wait_for(app, lambda: win.decision_button("Run on the robot") is not None, what="the Run button")
        s.arm.stop_on_move = 1                                  # the 2nd move is "stopped" (as by STOP)
        win.decision_button("Run on the robot").click()
        wait_for(app, lambda: win.decision_button("Abort task") is not None, what="continue / abort after the stop")
        assert "stopped" in win.code_tab.item_text(1, 1)
        win.decision_button("Abort task").click()
        wait_for(app, lambda: win.decision_button("Skip") is not None, what="the success question")
        win.decision_button("Skip").click()
        wait_for(app, lambda: not win.running, what="the task to end")
        app.processEvents()
        assert "Task ended: aborted" in win.chat.toPlainText() and s.arm.holds >= 1
    finally:
        _close(app, win, worker, s)


def test_window_without_a_camera_stream(app, make, tmp_path):
    from gui.main_window import MainWindow
    from gui.worker import AgentWorker
    s, _ = make()
    console = GuiConsole(install_sigint=False)
    s.console = console
    worker = AgentWorker(console, lambda: s, lambda sess, ev: Orchestrator(sess, FakeClient([]), events=ev,
                                                                           log_root=tmp_path / "agent"))
    win = MainWindow(worker, console, dry_run=True, confirm=True, model="fake")
    worker.start()
    try:
        wait_for(app, lambda: win.ready, what="the session")
        win.update_camera()
        assert "No live camera stream" in win.live.text() and not win.live.has_image()
    finally:
        win.close()
        wait_for(app, lambda: not worker.isRunning(), what="the worker to end")


def test_window_reports_a_failed_start_and_retries(app, make, tmp_path):
    from gui.main_window import MainWindow
    from gui.worker import AgentWorker
    s, _ = make()
    console = GuiConsole(install_sigint=False)
    s.console = console
    tries = []

    def flaky():                                   # the error seen on the real arm, then a working session
        tries.append(1)
        if len(tries) == 1:
            raise ConnectionError("Failed to write 'I_Coefficient' on id_=1 with '0' after 1 tries. [TxRxResult] "
                                  "There is no status packet!")
        return s
    worker = AgentWorker(console, flaky, lambda sess, ev: Orchestrator(sess, FakeClient([]), events=ev,
                                                                       log_root=tmp_path / "agent"))
    win = MainWindow(worker, console, dry_run=False, confirm=True, model="fake", skill_names=["pick"])
    worker.start()
    try:
        wait_for(app, lambda: win.decision_button("Retry connection") is not None, what="the Retry button")
        chat = win.chat.toPlainText()
        assert "There is no status packet" in chat and "SUPPORT THE ARM" in chat and not win.input.isEnabled()
        wait_for(app, lambda: not worker.isRunning(), what="the failed start to end")
        win.decision_button("Retry connection").click()
        wait_for(app, lambda: win.ready, what="the session after Retry")
        assert len(tries) == 2 and win.input.isEnabled() and win.decision.isHidden()
    finally:
        win.close()
        wait_for(app, lambda: not worker.isRunning(), what="the worker to end")


def test_failure_hints():
    from gui.main_window import failure_hint
    assert "power" in failure_hint("ConnectionError: Failed to write 'I_Coefficient' ... no status packet!")
    assert "serial port could not be opened" in failure_hint("ConnectionError: Could not connect on port '/dev/x'")
    assert "fuser" in failure_hint("RuntimeError: Cannot open camera /dev/video4")
    assert "ant auth login" in failure_hint("AuthenticationError: invalid x-api-key / auth")
    assert "Log tab" in failure_hint("ValueError: something else")
