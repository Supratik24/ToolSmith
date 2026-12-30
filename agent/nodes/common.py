"""Helpers shared by the agent nodes."""
from __future__ import annotations

import ast
import json
import re
from functools import lru_cache
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=None)
def _template(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")


def render(template: str, /, **values) -> str:
    """Fill {placeholders} for the given keys only, so JSON braces in prompts stay intact."""
    text = _template(template)
    for k, v in values.items():
        if not isinstance(v, str):
            v = json.dumps(v, indent=2, default=str)
        text = text.replace("{" + k + "}", v)
    return text


def signature_of(code: str, name: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return f"{name}(...)"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            a = node.args
            parts = []
            defaults = [None] * (len(a.args) - len(a.defaults)) + list(a.defaults)
            for arg, d in zip(a.args, defaults):
                p = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
                if d is not None:
                    p += f" = {ast.unparse(d)}"
                parts.append(p)
            for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                p = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
                parts.append(p + (f" = {ast.unparse(d)}" if d is not None else ""))
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            return f"{name}({', '.join(parts)}){ret}"
    return f"{name}(...)"


def describe_tools(tools: list[dict]) -> str:
    if not tools:
        return "(none - the library has no matching tools yet)"
    lines = []
    for t in tools:
        rate = t.get("success_rate")
        extra = f" [used {t.get('usage_count', 0)}x" + (f", {rate:.0%} success]" if rate is not None else "]")
        lines.append(f"- {t['name']}: {t['description']} | {t['signature']}{extra}")
    return "\n".join(lines)


def spec_text(spec: dict) -> str:
    return json.dumps(spec, indent=2)


def strip_fences(code: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", code or "", re.S)
    return (m.group(1) if m else (code or "")).strip() + "\n"
