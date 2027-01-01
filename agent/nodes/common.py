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
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            a = node.args
            parts = []
            pos = list(a.posonlyargs) + list(a.args)
            defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
            for idx, (arg, d) in enumerate(zip(pos, defaults)):
                p = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
                if d is not None:
                    p += f" = {ast.unparse(d)}"
                parts.append(p)
                if a.posonlyargs and idx + 1 == len(a.posonlyargs):
                    parts.append("/")
            if a.vararg:
                p = "*" + a.vararg.arg + (f": {ast.unparse(a.vararg.annotation)}" if a.vararg.annotation else "")
                parts.append(p)
            elif a.kwonlyargs:
                parts.append("*")
            for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                p = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
                parts.append(p + (f" = {ast.unparse(d)}" if d is not None else ""))
            if a.kwarg:
                p = "**" + a.kwarg.arg + (f": {ast.unparse(a.kwarg.annotation)}" if a.kwarg.annotation else "")
                parts.append(p)
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
            return f"{prefix}{name}({', '.join(parts)}){ret}"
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
