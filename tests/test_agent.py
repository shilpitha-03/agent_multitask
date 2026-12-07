"""agent/: the loop with a scripted fake Claude, the fake arm/camera/vision of test_api. No robot, no API."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_api import CAP, make  # noqa: E402,F401  (fixture)

from agent.orchestrator import Orchestrator, parse_reply, run_code, make_namespace  # noqa: E402
from agent.safety import check_code  # noqa: E402
from skills import api  # noqa: E402

pytestmark = pytest.mark.skipif(not (CAP / "detection.json").is_file(), reason="saved pick capture not available")


class ScriptedConsole:
    def __init__(self, answers=(), stop_after=None):
        self.answers, self.flag, self.reason, self.asked = list(answers), False, "", []
        self.stop_after, self.n = stop_after, 0

    def clear(self):
        self.flag = False

    def requested(self):
        self.n += 1
        if self.stop_after is not None and self.n >= self.stop_after:
            self.flag, self.reason = True, "Enter pressed"
        return self.flag

    def prompt(self, msg, valid=None):
        self.asked.append(msg)
        return self.answers.pop(0)


class FakeClient:
    """messages.stream(**kw) -> final message with the next scripted reply. A reply may be a
    callable(kw) -> text (to look at what was sent, or change the fake world between turns)."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.messages = self

    def stream(self, **kw):
        self.requests.append(kw)
        r = self.replies.pop(0)
        text = r(kw) if callable(r) else r
        msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                              usage=SimpleNamespace(input_tokens=100, output_tokens=50, cache_read_input_tokens=900,
                                                    cache_creation_input_tokens=0))

        class Ctx:
            def __enter__(self_):
                return SimpleNamespace(get_final_message=lambda: msg)

            def __exit__(self_, *a):
                return False
        return Ctx()


def last_user_text(kw):
    c = kw["messages"][-1]["content"]
    return c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))


def code(body):
    return f"REGENERATE\n```python\n{body}\n```"


def orch(s, client, console, tmp_path, **kw):
    s.console = console
    return Orchestrator(s, client, log_root=tmp_path / "agent", trial_id="T1", **kw)


FULL = code('r = pick("yellow cube")\nprint(r)\nif r == "picked":\n'
            '    print(place_in(destination_for("yellow cube")))\n    v = verify_in("brown cup", "yellow cube")')


def test_put_cube_in_cup(make, tmp_path):
    s, _ = make()
    seen = {}

    def finish(kw):
        seen["fb"] = last_user_text(kw)
        return "FINISH: the yellow cube is in the brown cup"
    client = FakeClient([FULL, finish])
    r = orch(s, client, ScriptedConsole(["y", "y"]), tmp_path).run("put the yellow cube in the brown cup")
    assert r["outcome"] == "FINISH" and r["turns"] == 1 and r["operator_success"] == "y"
    assert "picked" in seen["fb"] and "placed" in seen["fb"] and "vision calls used 3/" in seen["fb"]
    assert r["verify_results"] == [{"container": "brown cup", "object": "yellow cube", "inside": True,
                                    "confidence": 0.9}]
    kw = client.requests[0]
    assert kw["thinking"] == {"type": "adaptive"} and kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    for f in api.FUNCTIONS:                                       # docs generated from the docstrings
        assert f"### {f.__name__}(" in kw["system"][0]["text"]
    assert "yellow cube -> brown cup" in kw["system"][0]["text"]
    row = list(csv.DictReader(open(tmp_path / "agent/results.csv")))[0]
    assert row["trial_id"] == "T1" and row["outcome"] == "FINISH" and json.loads(row["verify_results"])[0]["inside"]
    log = Path(r["log"])
    assert (log / "code_01.py").is_file() and (log / "output_01.txt").is_file() and (log / "usage.json").is_file()


def test_missed_then_retry(make, tmp_path):
    s, _ = make(object_jaw=None)

    def second(kw):
        assert "missed" in last_user_text(kw)
        s.arm.object_jaw = 12.0                       # the cube is caught this time
        return code('look("home_look")\nprint(pick("yellow cube"))')
    client = FakeClient([code('print(pick("yellow cube"))'), second, "FINISH: picked on the second try"])
    r = orch(s, client, ScriptedConsole([""]), tmp_path, confirm=False).run("pick up the yellow cube")
    assert r["outcome"] == "FINISH" and r["turns"] == 2 and s.held["name"] == "yellow cube"
    assert [c["result"] for c in r["calls"] if c["skill"] == "pick"] == ["missed", "picked"]


def test_safety_filter_rejects_without_running(make, tmp_path):
    s, _ = make()

    def after(kw):
        assert "Refused before running" in last_user_text(kw)
        return "FINISH: cannot"
    client = FakeClient([code('import os\nos.system("ls")\nprint(pick("yellow cube"))'), after])
    con = ScriptedConsole([""])
    r = orch(s, client, con, tmp_path).run("do something")
    assert r["outcome"] == "FINISH" and not s.arm.moves and not any("Run this code" in q for q in con.asked)


def test_dry_run(make, tmp_path):
    s, _ = make(dry=True)
    client = FakeClient([FULL, "FINISH: done (dry run)"])
    r = orch(s, client, ScriptedConsole([""]), tmp_path, confirm=False).run("put the yellow cube in the brown cup")
    assert r["outcome"] == "FINISH" and r["dry_run"]
    assert "## DRY RUN" in client.requests[0]["system"][0]["text"]
    assert s.arm.moves and (s.arm.q != s.arm.real).any()            # virtual motion only


def test_stop_holds_and_asks(make, tmp_path):
    s, _ = make(stop_on_move=1)

    def after(kw):
        t = last_user_text(kw)
        assert "SkillStopped" in t and "operator stopped the arm" in t
        return "FINISH: stopped by the operator"
    con = ScriptedConsole(["y", "c", "n"])
    r = orch(s, FakeClient([code('print(pick("yellow cube"))'), after]), con, tmp_path).run("pick the yellow cube")
    assert r["outcome"] == "FINISH" and s.arm.holds >= 1
    assert any("c = tell Claude and continue" in q for q in con.asked)
    assert len(s.arm.moves) == 1                                   # nothing sent after the stop


def test_abort_after_error(make, tmp_path):
    s, _ = make()
    con = ScriptedConsole(["y", "a", ""])
    r = orch(s, FakeClient([code('look("no_such_pose")')]), con, tmp_path).run("x")
    assert r["outcome"] == "aborted" and "SkillError" in r["summary"]


def test_operator_rejects_block(make, tmp_path):
    s, _ = make()

    def after(kw):
        assert "too fast" in last_user_text(kw)
        return "FINISH: ok"
    con = ScriptedConsole(["n", "too fast", ""])
    r = orch(s, FakeClient([code('print(pick("yellow cube"))'), after]), con, tmp_path).run("x")
    assert r["outcome"] == "FINISH" and not s.arm.moves


def test_bad_format_twice_is_an_error(make, tmp_path):
    s, _ = make()
    r = orch(s, FakeClient(["I will pick it.", "Sure!"]), ScriptedConsole([""]), tmp_path).run("x")
    assert r["outcome"] == "error" and "reply format" in r["summary"]


def test_endless_loop_is_interrupted(make, tmp_path):
    s, _ = make()
    ns = make_namespace({})
    out, err, kind = run_code("n = 0\nwhile True:\n    n += 1", ns, ScriptedConsole(stop_after=5))
    assert kind == "stopped" and "CodeInterrupted" in err


def test_max_turns(make, tmp_path):
    s, _ = make()
    r = orch(s, FakeClient([code("print(1)")] * 3), ScriptedConsole([""]), tmp_path, confirm=False,
             max_turns=2).run("x")
    assert r["outcome"] == "max_turns" and r["turns"] == 2


def test_parse_reply():
    assert parse_reply(code("print(1)")) == ("code", "print(1)")
    assert parse_reply("FINISH: all done") == ("finish", "all done")
    assert parse_reply("**FINISH**: done") == ("finish", "done")
    assert parse_reply(code('print("FINISH")'))[0] == "code"
    assert parse_reply("FINISH: x\n" + code("print(1)"))[0] == "invalid"
    assert parse_reply(code("a=1") + code("b=2"))[0] == "invalid"
    assert parse_reply("hello")[0] == "invalid"


@pytest.mark.parametrize("bad", [
    "import os", "from os import system", "import subprocess", "open('x')", "().__class__.__bases__",
    "getattr(pick, 'f')", "eval('1')", "exec('1')", "__import__('os')", "x = pick.__globals__",
    "import numpy.ctypeslib as c; c.__dict__", "globals()", "sys.exit()", "def f():\n    global x"])
def test_check_code_refuses(bad):
    assert check_code(bad)


def test_check_code_allows_normal_code():
    assert check_code("import math\nimport numpy as np\nfor o in ['red cube']:\n    r = pick(o)\n"
                      "    print(r, math.hypot(1, 2), np.mean([1, 2]))") == []


def test_namespace_blocks_imports():
    ns = make_namespace({})
    out, err, kind = run_code("import json", ns, ScriptedConsole())
    assert kind == "error" and "not allowed" in err
    out, err, kind = run_code("import math\nprint(math.sqrt(4))", ns, ScriptedConsole())
    assert kind is None and "2.0" in out
