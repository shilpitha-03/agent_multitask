"""Static check of the code the agent model writes, BEFORE it runs (rejections go back to the model).

Allowed: the skill functions, numpy / math, plain Python. Refused: any import except numpy and math,
file / process / introspection access (open, exec, eval, os, sys, subprocess, getattr, ...), and any
name or attribute containing "__" (the usual way out of a restricted namespace).
The namespace the code runs in is restricted as well (agent/orchestrator.py: make_namespace).
"""
from __future__ import annotations

import ast

ALLOWED_IMPORTS = {"numpy", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "os", "sys", "subprocess", "shutil", "pathlib", "socket", "importlib",
                "builtins", "type", "object", "memoryview", "help", "exit", "quit", "signal", "threading",
                "multiprocessing", "ctypes", "pickle", "io"}


def check_code(code: str) -> list[str]:
    """Problems found in `code` (empty list = OK to run)."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        return [f"syntax error line {e.lineno}: {e.msg}"]
    problems = []

    def bad(node, msg):
        problems.append(f"line {getattr(node, 'lineno', '?')}: {msg}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    bad(node, f"import {a.name} is not allowed (only numpy and math)")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                bad(node, f"from {node.module} import ... is not allowed (only numpy and math)")
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                bad(node, f"'{node.id}' is not allowed")
            elif "__" in node.id:
                bad(node, f"names containing '__' are not allowed ({node.id})")
        elif isinstance(node, ast.Attribute):
            if "__" in node.attr:
                bad(node, f"attributes containing '__' are not allowed (.{node.attr})")
            elif node.attr in BANNED_NAMES:
                bad(node, f"attribute .{node.attr} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad(node, "global / nonlocal are not allowed")
        elif isinstance(node, ast.alias) and "__" in (node.asname or ""):
            bad(node, "names containing '__' are not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value and \
                any(w in node.value for w in ("__class__", "__subclasses__", "__globals__", "__builtins__",
                                              "__import__", "__dict__", "__code__")):
            bad(node, "dunder strings are not allowed")
    return problems
