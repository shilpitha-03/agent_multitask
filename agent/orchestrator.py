"""The code-as-policy loop: instruction -> Claude writes code -> (you confirm) -> it runs on the arm ->
the printed output, errors and robot state go back to Claude -> ... until FINISH.

- One stdin reader for the whole process (the Session's Console): confirmations, stop requests and
  the end-of-run question all go through it.
- Generated code is checked by agent.safety before it runs, and runs in a restricted namespace
  (skills, numpy, math, a few builtins). Enter / Ctrl+C stops it: during a motion the arm holds
  (torque on, never released); during plain Python the code is interrupted.
- After a stop or an exception the arm holds and you decide: c = tell Claude and continue, a = abort.
- Optional hooks for a GUI (run_gui.py): events(kind, data) is called at each step of the loop, and
  add_note(text) queues an operator message that goes to Claude with its next turn.
"""
from __future__ import annotations

import base64
import builtins
import csv
import functools
import io
import json
import math
import queue
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from agent import prompts
from agent.safety import check_code
from skills import api
from skills.session import SkillError, SkillStopped

AGENT_FILE = "<agent_code>"
MAX_OUTPUT_CHARS = 4000
MAX_LINES_PER_BLOCK = 2_000_000          # plain-Python steps per block (an endless loop ends here)
CSV_FIELDS = ["trial_id", "time", "instruction", "agent_model", "vision_model", "dry_run", "turns", "vision_calls",
              "outcome", "summary", "operator_success", "verify_results", "wall_s", "input_tokens", "output_tokens",
              "cache_read_tokens", "cache_write_tokens", "log"]
SAFE_BUILTINS = ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "max",
                 "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "print", "True",
                 "False", "None", "Exception", "ValueError", "KeyError", "IndexError", "RuntimeError", "map", "filter",
                 "divmod", "pow", "hasattr", "repr", "format"]


class CodeInterrupted(Exception):
    """Enter / Ctrl+C while the agent's own Python (not a motion) was running."""


# ------------------------------------------------------------------ reply parsing
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
FINISH_RE = re.compile(r"^\s*\**FINISH\**\s*:?\s*(.*)", re.S | re.M)


def parse_reply(text: str):
    """('code', code) | ('finish', summary) | ('invalid', why)."""
    blocks = CODE_RE.findall(text)
    fin = FINISH_RE.search(CODE_RE.sub("", text))          # FINISH outside the code
    if blocks and fin:
        return "invalid", "the reply has both FINISH and a code block"
    if len(blocks) > 1:
        return "invalid", f"the reply has {len(blocks)} code blocks; send exactly one"
    if blocks:
        code = blocks[0].strip()
        return ("code", code) if code else ("invalid", "the code block is empty")
    if fin:
        return "finish", fin.group(1).strip().splitlines()[0] if fin.group(1).strip() else ""
    return "invalid", "no ```python code block and no FINISH line"


# ------------------------------------------------------------------ execution
class _Tee(io.TextIOBase):
    """Shows output live in the terminal and keeps a copy for Claude."""

    def __init__(self, out):
        self.out, self.buf = out, io.StringIO()

    def write(self, s):
        self.out.write(s)
        self.out.flush()
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.out.flush()


def _allowed_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".")[0] in ("numpy", "math"):
        return builtins.__import__(name, globals, locals, fromlist, level)
    raise ImportError(f"import {name} is not allowed")


def make_namespace(functions: dict) -> dict:
    b = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
    b["__import__"] = _allowed_import
    ns = {"__builtins__": b, "np": np, "numpy": np, "math": math, "SkillError": SkillError,
          "SkillStopped": SkillStopped}
    ns.update(functions)
    return ns


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    h = limit * 2 // 3
    return text[:h] + f"\n... [{len(text) - limit} characters cut] ...\n" + text[-(limit - h):]


def run_code(code: str, ns: dict, console) -> tuple[str, str | None, str | None]:
    """Run a checked code block. Returns (output, error text for Claude or None, kind) where kind is
    None, "stopped" (operator stop / SkillStopped) or "error"."""
    lines = [0]

    def local_trace(frame, event, arg):
        if event == "line":
            lines[0] += 1
            if lines[0] % 200 == 0 and console.requested():
                raise CodeInterrupted(console.reason or "stop requested")
            if lines[0] > MAX_LINES_PER_BLOCK:
                raise CodeInterrupted("the code ran too long (endless loop?)")
        return local_trace

    def global_trace(frame, event, arg):
        return local_trace if frame.f_code.co_filename == AGENT_FILE else None

    tee = _Tee(sys.stdout)
    err, kind = None, None
    console.clear()
    old_out = sys.stdout
    sys.stdout = tee
    sys.settrace(global_trace)
    try:
        exec(compile(code, AGENT_FILE, "exec"), ns)       # noqa: S102 - code passed agent.safety.check_code
    except (SkillStopped, CodeInterrupted) as e:
        err, kind = f"{type(e).__name__}: {e}", "stopped"
    except Exception as e:                                  # noqa: BLE001 - reported to Claude
        tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == AGENT_FILE]
        where = f" (your code, line {tb[-1].lineno}: {tb[-1].line})" if tb else ""
        err, kind = f"{type(e).__name__}: {e}{where}", "error"
    finally:
        sys.settrace(None)
        sys.stdout = old_out
    return tee.buf.getvalue(), err, kind


# ------------------------------------------------------------------ the loop
class Orchestrator:
    def __init__(self, session, client, model="claude-sonnet-5-5", effort="medium", max_turns=12, confirm=True,
                 send_image=False, log_root="logs/agent", trial_id="", max_tokens=16000, ask_success=True,
                 events=None):
        """events: optional callable(kind, data_dict), called from the thread that runs the loop (a GUI
        hook; kinds: run_start, thinking, assistant, invalid, code, decision, output, notes_delivered,
        finish, end). It must not raise; if it does, the error is printed and the loop carries on."""
        self.s, self.client, self.model, self.effort = session, client, model, effort
        self.events, self._notes = events, queue.Queue()
        self.max_turns, self.confirm, self.send_image, self.trial_id = max_turns, confirm, send_image, trial_id
        self.max_tokens, self.ask_success = max_tokens, ask_success
        self.log_root = Path(log_root)
        self.usage = []
        self.calls, self.verify, self.new_images = [], [], []
        self.ns = make_namespace({f.__name__: self._wrap(f) for f in api.FUNCTIONS})

    def _wrap(self, f):
        @functools.wraps(f)
        def w(*a, **k):
            r = f(*a, **k)
            self.calls.append({"skill": f.__name__, "args": [repr(x) for x in a], "kwargs": {k_: repr(v) for k_, v in
                                                                                           k.items()},
                               "result": r if isinstance(r, (str, bool)) else {kk: vv for kk, vv in r.items()
                                                                                if kk != "image"}})
            if f.__name__ == "verify_in":
                self.verify.append({"container": a[0] if a else k.get("container"), "object": a[1] if len(a) > 1
                                    else k.get("obj"), "inside": r["inside"], "confidence": r["confidence"]})
            if f.__name__ == "scene_report":
                self.new_images.append(r["image"])
            return r
        return w

    # ---------------------------------------------------------------- helpers
    def _emit(self, event: str, /, **data):
        if self.events is None:
            return
        try:
            self.events(event, data)
        except Exception as e:                       # noqa: BLE001 - a listener must never break the loop
            print(f"(event listener failed on {event!r}: {e})")

    def add_note(self, text: str):
        """Queue a message from the operator; it is sent with Claude's next turn. Thread-safe."""
        text = str(text).strip()
        if text:
            self._notes.put(text)

    def _drain_notes(self) -> list[str]:
        notes = []
        while True:
            try:
                notes.append(self._notes.get_nowait())
            except queue.Empty:
                return notes

    def _take_notes(self) -> str:
        """Pending operator notes as text for Claude's next message ('' if none)."""
        notes = self._drain_notes()
        if notes:
            self._emit("notes_delivered", notes=notes)
        return "\n".join(f"Message from the operator: {n}" for n in notes)

    def state(self) -> str:
        s = self.s
        held = f"holding the {s.held['name']}" if s.held else "not holding anything"
        return (f"{held}; vision calls used {s.vision_calls}/{s.max_vision_calls}"
                + ("; DRY RUN" if s.dry_run else ""))

    def call_model(self, system, messages):
        kw = dict(model=self.model, max_tokens=self.max_tokens,
                  system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                  messages=messages, thinking={"type": "adaptive"}, output_config={"effort": self.effort},
                  cache_control={"type": "ephemeral"})
        t0 = time.time()
        with self.client.messages.stream(**kw) as st:
            resp = st.get_final_message()
        u = resp.usage
        rec = {"latency_s": round(time.time() - t0, 2), "input_tokens": getattr(u, "input_tokens", 0) or 0,
               "output_tokens": getattr(u, "output_tokens", 0) or 0,
               "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
               "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
               "stop_reason": resp.stop_reason, "request_id": getattr(resp, "_request_id", None)}
        self.usage.append(rec)
        return resp, rec

    def _image_blocks(self):
        out = []
        if self.send_image:
            for f in self.new_images[-1:]:
                data = base64.standard_b64encode(Path(f).read_bytes()).decode("ascii")
                out.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
        self.new_images = []
        return out

    def _hold(self):
        try:
            self.s.arm.hold()
        except Exception as e:                       # noqa: BLE001
            print(f"(hold failed: {e})")

    # ---------------------------------------------------------------- run
    def run(self, instruction: str) -> dict:
        s, con = self.s, self.s.console
        s.vision_calls = 0                               # the budget is per instruction
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = "".join(c if c.isalnum() else "_" for c in instruction.lower())[:40].strip("_")
        log = self.log_root / f"{stamp}_{slug}"
        log.mkdir(parents=True, exist_ok=True)
        s.run_dir = log / "skills"
        s.run_dir.mkdir(exist_ok=True)
        system = prompts.build_system_prompt(s.cfg, s.poses(), s.containers(), s.dry_run)
        (log / "system_prompt.txt").write_text(system)
        messages = [{"role": "user", "content": prompts.first_message(instruction, self.state())}]
        t_start, turns, outcome, summary, reformat_left = time.time(), 0, "max_turns", "", 1
        print(f"\n=== Agent: {self.model} ({self.effort}) | {instruction!r} | log {log}")
        self._emit("run_start", instruction=instruction, log=str(log), model=self.model, dry_run=s.dry_run,
                   confirm=self.confirm, state=self.state())
        try:
            while True:
                print(f"\n--- asking {self.model} ...")
                s.status(f"agent: thinking ({self.model}) ...")
                self._emit("thinking", turn=turns + 1, model=self.model)
                try:
                    resp, rec = self.call_model(system, messages)
                except Exception as e:               # noqa: BLE001
                    from skills.perception import _describe_api_error
                    outcome, summary = "error", f"model call failed: {_describe_api_error(e)}"
                    print(f"!! {summary}")
                    break
                if con.requested():                  # Enter / Ctrl+C while Claude was thinking
                    if con.prompt("\nStop requested. a = abort the run, c = continue: ", ["a", "c", "x"]) != "c":
                        outcome, summary = "aborted", "operator stopped the run"
                        break
                n = len(self.usage)
                (log / f"turn_{n:02d}_request.json").write_text(json.dumps(messages[-1], indent=2, default=str))
                (log / f"turn_{n:02d}_response.json").write_text(json.dumps(
                    {"usage": rec, "content": [b.model_dump() if hasattr(b, "model_dump") else vars(b)
                                               for b in resp.content]}, indent=2, default=str))
                messages.append({"role": "assistant", "content": resp.content})
                text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
                if resp.stop_reason == "refusal":
                    outcome, summary = "error", "the model refused"
                    break
                kind, val = parse_reply(text) if resp.stop_reason != "max_tokens" else ("invalid", "reply cut off")
                said = CODE_RE.sub("", text).strip()
                if said:
                    print(f"[{self.model}] {said}")
                    shown = FINISH_RE.sub("", said).strip() if kind == "finish" else said   # FINISH: own event
                    if shown:
                        self._emit("assistant", text=shown)
                if kind == "invalid":
                    self._emit("invalid", why=val)
                    if reformat_left <= 0:
                        outcome, summary = "error", f"reply format: {val}"
                        break
                    reformat_left -= 1
                    notes = self._take_notes()
                    messages.append({"role": "user", "content": f"Your reply did not follow the format ({val}). "
                                                                "Reply with one sentence + one ```python block, or "
                                                                "FINISH: <summary>." + (f"\n{notes}" if notes else "")})
                    continue
                reformat_left = 1
                if kind == "finish":
                    outcome, summary = "FINISH", val
                    print(f"\n=== FINISH: {val}")
                    break
                if turns >= self.max_turns:
                    outcome, summary = "max_turns", f"stopped after {turns} code blocks"
                    print(f"\n=== {summary} (--max-turns)")
                    break
                turns += 1
                code = val
                (log / f"code_{turns:02d}.py").write_text(code + "\n")
                print(f"\n--- code block {turns}/{self.max_turns}:")
                for i, line in enumerate(code.splitlines(), 1):
                    print(f"{i:3d} | {line}")
                problems = check_code(code)
                self._emit("code", n=turns, code=code, problems=problems)
                if problems:
                    print("!! REFUSED by the safety filter: " + "; ".join(problems))
                    self._emit("decision", n=turns, decision="refused", reason="; ".join(problems))
                    out, err, ekind, note = "", "Refused before running (safety filter): " + "; ".join(problems), \
                        "refused", ""
                else:
                    if self.confirm:
                        ans = con.prompt("Run this code on the robot? y = run, n = reject, a = abort run: ",
                                         ["y", "n", "a", "x"])
                        if ans in ("a", "x"):
                            self._emit("decision", n=turns, decision="aborted", reason="")
                            outcome, summary = "aborted", "operator aborted before running a block"
                            break
                        if ans == "n":
                            why = con.prompt("Why? (one line for Claude, Enter = no reason): ")
                            self._emit("decision", n=turns, decision="rejected", reason=why)
                            messages.append({"role": "user", "content": prompts.feedback_message(
                                "", f"The operator did not run this code. {why}".strip(), self.state(),
                                self._take_notes())})
                            (log / f"output_{turns:02d}.txt").write_text(f"REJECTED by operator: {why}\n")
                            continue
                    self._emit("decision", n=turns, decision="run", reason="" if self.confirm else "auto-run")
                    s.status(f"agent: running code block {turns}")
                    out, err, ekind = run_code(code, self.ns, con)
                    self._emit("output", n=turns, out=out, err=err, kind=ekind, state=self.state())
                    note = ""
                    if ekind is not None:
                        self._hold()
                        print(f"\n!! {err}\n   The arm is holding where it is (torque on).")
                        ans = con.prompt("c = tell Claude and continue, a = abort the run: ", ["c", "a", "x"])
                        if ans != "c":
                            (log / f"output_{turns:02d}.txt").write_text(out + f"\nERROR: {err}\n")
                            outcome, summary = "aborted", f"operator aborted after: {err}"
                            break
                        note = ("The operator stopped the arm; it is holding where it stopped. "
                                "The operator chose to continue.") if ekind == "stopped" else ""
                (log / f"output_{turns:02d}.txt").write_text(out + (f"\nERROR: {err}\n" if err else ""))
                note = "\n".join(x for x in (note, self._take_notes()) if x)
                content = prompts.feedback_message(truncate(out), err, self.state(), note)
                imgs = self._image_blocks()
                messages.append({"role": "user", "content": imgs + [{"type": "text", "text": content}] if imgs
                                 else content})
        except KeyboardInterrupt:
            self._hold()
            outcome, summary = "aborted", "KeyboardInterrupt"
        wall = time.time() - t_start
        undelivered = self._drain_notes()
        self._emit("finish", outcome=outcome, summary=summary, undelivered_notes=undelivered)
        success = ""
        if self.ask_success:
            success = con.prompt("\nDid the robot do what you asked? y / n (Enter = skip): ", ["y", "n", ""])
        tot = {k: sum(u[k] for u in self.usage) for k in ("input_tokens", "output_tokens", "cache_read_tokens",
                                                           "cache_write_tokens")}
        result = {"trial_id": self.trial_id, "time": datetime.now().isoformat(timespec="seconds"),
                  "instruction": instruction, "agent_model": self.model, "vision_model": s.cfg["vision"]["model"],
                  "dry_run": s.dry_run, "turns": turns, "vision_calls": s.vision_calls, "outcome": outcome,
                  "summary": summary, "operator_success": success, "verify_results": self.verify,
                  "wall_s": round(wall, 1), **tot, "log": str(log), "calls": self.calls,
                  "holding_at_end": s.held["name"] if s.held else None, "undelivered_notes": undelivered}
        (log / "usage.json").write_text(json.dumps(self.usage, indent=2))
        (log / "result.json").write_text(json.dumps(result, indent=2, default=str))
        csv_path = self.log_root / "results.csv"
        new = not csv_path.is_file()
        with csv_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(dict(result, verify_results=json.dumps(self.verify)))
        print(f"\n=== {outcome}: {summary} | {turns} code blocks, {s.vision_calls} vision calls, "
              f"{tot['input_tokens'] + tot['cache_read_tokens']} input / {tot['output_tokens']} output tokens, "
              f"{wall:.0f} s\nLog: {log}")
        self._emit("end", result=result)
        return result
