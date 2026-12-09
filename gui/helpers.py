"""Helper functions (and classes) Claude defines in its code blocks: what they are and how they changed.

The agent's namespace persists between code blocks and tasks (agent/orchestrator.py), so a function
Claude defines once can be called later. This keeps every version of each one, so the GUI can show the
current source and a diff when Claude redefines it. No Qt here (tested on its own).
"""
from __future__ import annotations

import ast
import difflib


def extract_helpers(code: str) -> dict[str, str]:
    """Top-level def / async def / class statements in a code block -> {name: source}. {} on a syntax error."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            src = ast.get_source_segment(code, node)
            if src is not None:
                out[node.name] = src
    return out


class HelperLibrary:
    """name -> list of (origin, source) versions, oldest first."""

    def __init__(self):
        self.items: dict[str, list[tuple[str, str]]] = {}

    def update(self, code: str, origin: str, keep=None) -> list[tuple[str, str]]:
        """Record the helpers a code block that RAN defines. keep(name) -> bool filters them (e.g. only
        names that really exist in the namespace afterwards). Returns [(name, "new" | "changed")]."""
        changes = []
        for name, src in extract_helpers(code).items():
            if keep is not None and not keep(name):
                continue
            hist = self.items.setdefault(name, [])
            if hist and hist[-1][1] == src:
                continue
            changes.append((name, "changed" if hist else "new"))
            hist.append((origin, src))
        return changes

    def current(self, name: str) -> str:
        return self.items[name][-1][1]

    def diff(self, name: str) -> str:
        """Unified diff between the last two versions ('' if there is only one)."""
        hist = self.items.get(name) or []
        if len(hist) < 2:
            return ""
        (o1, a), (o2, b) = hist[-2], hist[-1]
        a, b = (x if x.endswith("\n") else x + "\n" for x in (a, b))
        return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), f"{name}  ({o1})",
                                            f"{name}  ({o2})"))
