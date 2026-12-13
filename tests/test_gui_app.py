"""The demo window (home page, policy pages, the embedded Claude page), offscreen, with fake runners.
No robot, no camera, no API, no display."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
pytest.importorskip("PyQt5")
from PyQt5 import QtWidgets  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_agent import FakeClient  # noqa: E402
from test_api import CFG, make  # noqa: E402,F401  (fixture)
from test_gui import app, wait_for  # noqa: E402,F401  (fixture)

from agent.orchestrator import Orchestrator  # noqa: E402
from gui.app_window import AppWindow  # noqa: E402
from gui.console import GuiConsole  # noqa: E402
from gui.policy_page import PolicyPage, banner_text  # noqa: E402
from gui.policy_runner import (CameraOnlyRunner, DryRunRunner, PolicyRunner, check, load_policies,  # noqa: E402
                               make_runner, open_fake)

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["claude", "xvla", "smolvla", "xvla_synth", "smolvla_synth"]


def policies(**over):
    ps = load_policies(ROOT / "policies.yaml", CFG)
    for p in ps:
        if p["kind"] == "vla":
            p.update(over)
    return ps


class FakeRunner(PolicyRunner):
    def __init__(self, spec, fail_connect=0, fail_step_at=None):
        super().__init__(spec)
        self.calls, self.steps = [], 0
        self.fail_connect, self.fail_step_at = fail_connect, fail_step_at
        self.frame = np.full((48, 64, 3), 120, np.uint8)

    def connect(self):
        self.calls.append("connect")
        if self.fail_connect:
            self.fail_connect -= 1
            raise ConnectionError("There is no status packet!")
        return "fake robot"

    def load(self):
        time.sleep(0.05)
        self.calls.append("load")
        return "fake policy"

    def observe(self):
        time.sleep(0.01)
        return {"wrist": self.frame}

    def reset(self, task):
        self.calls.append(("reset", task))

    def step(self, task):
        self.steps += 1
        if self.steps == self.fail_step_at:
            raise RuntimeError("CUDA out of memory")
        return {"wrist": self.frame}

    def hold(self):
        self.calls.append("hold")

    def disconnect(self):
        self.calls.append("disconnect")


def window(app, runners, claude=None, **over):
    made = {}

    def factory(spec):
        r = runners(spec)
        made[spec["key"]] = r
        return r
    w = AppWindow(policies(**over), claude or (lambda spec: None), factory, install_sigint=False)
    w.show()
    app.processEvents()
    return w, made


def click(card):
    """A real left click on the card's subtitle (a label: the click must reach the card)."""
    from PyQt5 import QtCore
    from PyQt5.QtTest import QTest
    label = card.findChildren(QtWidgets.QLabel)[1]
    QTest.mouseClick(label, QtCore.Qt.LeftButton, pos=label.rect().center())


def open_page(app, w, key):
    click(w.home.cards[key])
    wait_for(app, lambda: isinstance(w.page, PolicyPage), what="the policy page")
    return w.page


# ---------------------------------------------------------------- policies.yaml
def test_policies_yaml_has_the_five_policies():
    ps = policies(checkpoint=None)                    # unlinked, whatever policies.yaml links
    assert [p["key"] for p in ps] == KEYS
    assert [p["kind"] for p in ps] == ["claude"] + ["vla"] * 4
    vla = ps[1]
    assert vla["robot"]["port"] == CFG["robot"]["port"] and vla["cameras"]["wrist"]["device"] == CFG["camera"]["device"]
    assert vla["fps"] == 30 and vla["episode_s"] == 60 and vla["tasks"] and vla["robot"]["calibration_dir"][0] == "/"
    assert isinstance(make_runner(vla), CameraOnlyRunner) and not make_runner(vla).linked     # not linked yet
    assert type(make_runner(dict(vla, dry_run=True))) is DryRunRunner
    fake = make_runner(dict(vla, fake_camera=True, checkpoint="x/y"))
    assert type(fake) is DryRunRunner and fake._open is open_fake
    from gui.lerobot_runner import LeRobotRunner
    r = make_runner(dict(vla, checkpoint="someone/smolvla_so101", dry_run=True))
    assert isinstance(r, LeRobotRunner) and r.dry_run


def test_check_opens_no_hardware():
    lines = check(policies(checkpoint=None))
    assert sum("NOT LINKED" in s for s in lines) == 4 and any(s.startswith("robot port") for s in lines)
    ps = policies(checkpoint="/nonexistent/ckpt")
    assert "local folder MISSING" in "\n".join(check(ps)) and "imports" in "\n".join(check(ps))


def test_banner_says_what_really_happens():
    vla = policies(checkpoint=None)[1]
    assert "camera only" in banner_text(vla)
    assert "pretend episode" in banner_text(dict(vla, dry_run=True))
    assert "no action is sent" in banner_text(dict(vla, dry_run=True, checkpoint="a/b"))
    assert "Fake camera" in banner_text(dict(vla, fake_camera=True))
    assert banner_text(dict(vla, checkpoint="a/b")) == ""                     # linked, live: no banner


# ---------------------------------------------------------------- the policy page
def test_home_start_stop_and_back_home(app):
    w, made = window(app, FakeRunner, checkpoint="fake/ckpt")
    try:
        assert set(w.home.cards) == set(KEYS) and w.page is None and w.bar.isHidden()
        page = open_page(app, w, "smolvla")
        assert not w.bar.isHidden() and "SmolVLA" in w.page_title.text()
        wait_for(app, lambda: page.cam_labels["wrist"].has_image(), what="a camera frame")
        wait_for(app, lambda: page.start_btn.isEnabled(), what="the policy to load")
        assert not page.stop_btn.isEnabled() and page.banner.isHidden()
        page.task.setEditText("pick up the red cube")
        page.start_btn.click()
        wait_for(app, lambda: page.running and made["smolvla"].steps > 5, what="steps")
        assert page.stop_btn.isEnabled() and not page.start_btn.isEnabled() and not page.task.isEnabled()
        assert "steps" in page.progress.text()
        page.stop_btn.click()
        wait_for(app, lambda: page.state == "ready", what="the episode to end")
        r = made["smolvla"]
        assert ("reset", "pick up the red cube") in r.calls and r.calls[-1] == "hold"
        assert "stopped" in page.progress.text() and "STOP" in page.log.toPlainText()
        assert w.go_home() and w.page is None and w.stack.currentWidget() is w.home
        assert r.calls[-1] == "disconnect"
    finally:
        w.close()


def test_time_limit_and_a_crashing_step(app):
    w, made = window(app, lambda s: FakeRunner(s, fail_step_at=40), checkpoint="fake/ckpt")
    try:
        page = open_page(app, w, "xvla")
        wait_for(app, lambda: page.start_btn.isEnabled(), what="the policy to load")
        page.worker.start_episode("go", 0.2)                   # the spin box's minimum is 5 s
        wait_for(app, lambda: "time limit" in page.progress.text(), what="the time limit")
        page.worker.start_episode("go", 30)
        wait_for(app, lambda: "error" in page.progress.text(), what="the step error")
        r = made["xvla"]
        assert r.calls.count("hold") == 2 and "CUDA out of memory" in page.log.toPlainText()
        assert page.state == "ready" and page.start_btn.isEnabled()            # back to the live view
    finally:
        w.close()


def test_failed_connect_then_retry(app):
    w, made = window(app, lambda s: FakeRunner(s, fail_connect=1), checkpoint="fake/ckpt")
    try:
        page = open_page(app, w, "xvla_synth")
        wait_for(app, lambda: not page.retry_btn.isHidden(), what="the Retry button")
        assert page.state == "error" and "no status packet" in page.detail.text().lower()
        assert not page.start_btn.isEnabled()
        page.retry_btn.click()
        wait_for(app, lambda: page.start_btn.isEnabled(), what="the retried connection")
        assert made["xvla_synth"].calls.count("connect") == 2
    finally:
        w.close()


class _Cap:
    def read(self):
        time.sleep(0.01)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


def test_not_linked_is_camera_only(app):
    w, _ = window(app, lambda s: CameraOnlyRunner(s, open_capture=lambda *a: _Cap()), checkpoint=None)
    try:
        page = open_page(app, w, "smolvla_synth")
        wait_for(app, lambda: page.cam_labels["wrist"].has_image(), what="a camera frame")
        wait_for(app, lambda: page.state == "camera", what="camera-only state")
        assert not page.start_btn.isEnabled() and not page.banner.isHidden() and "not linked" in page.chip.text()
    finally:
        w.close()


def test_dry_run_on_the_fake_camera(app):
    w, _ = window(app, make_runner, dry_run=True, fake_camera=True)
    try:
        assert "pretend" in w.home.cards["xvla"].status_label.text().lower()
        assert not w.home.findChildren(QtWidgets.QPushButton)                # no Open buttons: cards are clicked
        page = open_page(app, w, "xvla")
        wait_for(app, lambda: page.cam_labels["wrist"].has_image(), what="a fake frame")
        wait_for(app, lambda: page.start_btn.isEnabled(), what="the pretend policy")
        page.start_btn.click()
        wait_for(app, lambda: page.running, what="the pretend episode")
        assert "dry run" in page.chip.text()
        page.on_stop()
        wait_for(app, lambda: page.state == "ready", what="the end of the pretend episode")
    finally:
        w.close()


def test_leaving_a_running_policy_asks_first(app, monkeypatch):
    w, made = window(app, FakeRunner, checkpoint="fake/ckpt")
    try:
        page = open_page(app, w, "xvla")
        wait_for(app, lambda: page.start_btn.isEnabled(), what="the policy to load")
        page.start_btn.click()
        wait_for(app, lambda: page.running, what="running")
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
        assert w.go_home() is False and page.running and w.page is page
        monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
        assert w.go_home() is True and w.page is None
        assert made["xvla"].calls[-2:] == ["hold", "disconnect"]
    finally:
        w.close()


# ---------------------------------------------------------------- the Claude page
def test_claude_page_is_the_agent_window(app, make, tmp_path):
    from gui.main_window import MainWindow
    from gui.worker import AgentWorker
    s, _ = make()
    built = []

    def claude_page(spec):
        console = GuiConsole(install_sigint=False)
        s.console = console
        worker = AgentWorker(console, lambda: s, lambda sess, ev: Orchestrator(sess, FakeClient([]), events=ev,
                                                                               log_root=tmp_path / "agent"))
        win = MainWindow(worker, console, dry_run=True, confirm=True, model="fake")
        worker.start()
        built.append((win, worker))
        return win
    w, _ = window(app, FakeRunner, claude=claude_page)
    try:
        click(w.home.cards["claude"])
        wait_for(app, lambda: built and built[0][0].ready, what="the agent session")
        win, worker = built[0]
        assert w.page is win and w.stack.currentWidget() is win and w.page_title.text() == "Code-as-policy"
        w.append_log("hello log\n")
        assert "hello log" in win.log.toPlainText()
        assert w.go_home() and w.page is None
        wait_for(app, lambda: not worker.isRunning(), what="the agent worker to end")
        click(w.home.cards["claude"])                    # a fresh agent window each time
        wait_for(app, lambda: len(built) == 2 and built[1][0].ready, what="the second agent session")
    finally:
        w.close()
        for _, worker in built:
            wait_for(app, lambda wk=worker: not wk.isRunning(), what="workers to end")


# ---------------------------------------------------------------- LeRobotRunner plumbing (no hardware)
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class _Bus:
    def __init__(self):
        self.writes = []

    def sync_read(self, what, normalize=True):
        return {m: (1 if what == "Torque_Enable" else 10.0) for m in MOTORS}

    def sync_write(self, what, values):
        self.writes.append(what)


class _Robot:
    robot_type = "so_follower"

    def __init__(self):
        self.bus, self.sent = _Bus(), []
        self.cameras = {"wrist": None}
        self.observation_features = {**{f"{m}.pos": float for m in MOTORS}, "wrist": (48, 64, 3)}
        self.action_features = {f"{m}.pos": float for m in MOTORS}

    def get_observation(self):
        return {**{f"{m}.pos": 1.0 for m in MOTORS}, "wrist": np.zeros((48, 64, 3), np.uint8)}

    def send_action(self, a):
        self.sent.append(a)
        return a


class _Identity:
    def __call__(self, x):
        return x

    def reset(self):
        pass


@pytest.mark.parametrize("dry", [True, False])
def test_lerobot_runner_step(dry, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from lerobot.utils.feature_utils import hw_to_dataset_features

    from gui.lerobot_runner import LeRobotRunner

    class Policy:
        def select_action(self, x):
            assert x["observation.state"].shape[-1] == 6 and x["task"] in ("pick", ["pick"])
            return torch.arange(6, dtype=torch.float32)[None]

        def reset(self):
            pass
    r = LeRobotRunner(dict(policies()[1], checkpoint="a/b", dry_run=dry))
    r.robot = _Robot()
    r.features = {**hw_to_dataset_features(r.robot.observation_features, "observation"),
                  **hw_to_dataset_features(r.robot.action_features, "action")}
    r.action_names = list(r.features["action"]["names"])
    r.policy, r.pre, r.post = Policy(), _Identity(), _Identity()
    r.device, r.use_amp = torch.device("cpu"), False
    r.reset("pick")
    frames = r.step("pick")
    r.hold()
    assert list(frames) == ["wrist"] and frames["wrist"].shape == (48, 64, 3)
    if dry:
        assert r.robot.sent == [] and r.robot.bus.writes == [] and "action NOT sent" in capsys.readouterr().out
    else:
        assert r.robot.sent == [{f"{m}.pos": float(i) for i, m in enumerate(MOTORS)}]
        assert r.robot.bus.writes == ["Goal_Position"]                       # hold: freeze where it is


# ---------------------------------------------------------------- go to rest
def test_plan_home_rises_first_and_keeps_the_gripper():
    import yaml as _yaml
    from gui.policy_runner import plan_home
    from skills.geometry import load_kinematics
    from skills.settings import load_config
    cfg = load_config()
    kin, poses = load_kinematics(cfg), _yaml.safe_load(Path(cfg["poses_file"]).read_text())

    def xyz(q):
        return kin.fk(np.asarray(q, float))[:3, 3] * 1000.0
    rest, scene = poses["rest"]["joints_deg"], poses["scene"]["joints_deg"]
    grasp = [-28.6, 102.6, -56.4, 52.2, 83.5, 60.0]   # a real grasp (Dec 8 22:34), 9 mm up
    path, how = plan_home(grasp, rest, xyz, via=[("scene", scene)])
    assert np.allclose(path[-1][:5], rest) and all(q[5] == 60.0 for q in path)        # gripper unchanged
    assert max(np.max(np.abs(b[:5] - a[:5])) for a, b in zip(path, path[1:])) <= 20.0 / 30 + 1e-9
    p0 = xyz(grasp[:5])
    for q in path:                                         # 60 mm up before moving 40 mm away from the start
        p = xyz(q[:5])
        if np.hypot(*(p[:2] - p0[:2])) > 40 and np.hypot(*(p[:2] - xyz(rest)[:2])) > 40:
            assert p[2] >= 57
    with pytest.raises(RuntimeError, match="no safe path"):
        plan_home(grasp, rest, lambda q: (q[0] * 10.0, q[1] * 10.0, 5.0))   # everything low: refuse


class HomingRunner(FakeRunner):
    can_go_home = True

    def go_home(self, stop, log):
        self.calls.append("go_home")
        log("go to rest: fake path")
        for _ in range(200):
            if stop.wait(0.01):
                return "stopped on the way to rest"
        return "at the rest pose"


def test_go_to_rest_button_and_stop(app):
    w, made = window(app, HomingRunner, checkpoint="fake/ckpt")
    try:
        page = open_page(app, w, "smolvla")
        wait_for(app, lambda: page.start_btn.isEnabled(), what="the policy to load")
        assert page.home_btn.isVisible() and page.home_btn.isEnabled()
        page.home_btn.click()
        wait_for(app, lambda: page.state == "homing", what="going to rest")
        assert page.stop_btn.isEnabled() and not page.start_btn.isEnabled() and not page.home_btn.isEnabled()
        page.stop_btn.click()
        wait_for(app, lambda: page.state == "ready", what="back to ready")
        r = made["smolvla"]
        assert r.calls[-2:] == ["go_home", "hold"] and "stopped on the way to rest" in page.log.toPlainText()
        page.home_btn.click()
        wait_for(app, lambda: "at the rest pose" in page.log.toPlainText(), what="arriving at rest", timeout=10)
    finally:
        w.close()


def test_no_go_to_rest_without_a_robot(app):
    w, _ = window(app, lambda s: CameraOnlyRunner(s, open_capture=lambda *a: _Cap()), checkpoint=None)
    try:
        page = open_page(app, w, "xvla")
        assert page.home_btn.isHidden()
    finally:
        w.close()
