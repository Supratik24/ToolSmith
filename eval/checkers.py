"""Automatic checkers for benchmark answers (declarative, stored in tasks.jsonl)."""
from __future__ import annotations

import re
from pathlib import Path

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def evidence(result: dict) -> str:
    """Answer text plus raw tool outputs (or a baseline script's stdout)."""
    parts = [result.get("answer", "")]
    parts += [r.get("output", "") for r in result.get("step_results", []) if r.get("ok")]
    return "\n".join(str(p) for p in parts)


def check(spec: dict, result: dict) -> bool:
    kind = spec["type"]
    text = evidence(result)
    if kind == "number":
        target, tol = float(spec["value"]), float(spec.get("tol", 0.01))
        return any(abs(n - target) <= max(tol, 1e-9) for n in numbers_in(text))
    if kind == "contains_any":
        low = text.lower()
        return any(t.lower() in low for t in spec["texts"])
    if kind == "file":
        exts = tuple(spec["ext"])
        return any(Path(o).suffix.lower() in exts and Path(o).exists() and Path(o).stat().st_size > 0
                   for o in result.get("outputs", []))
    if kind == "all":
        return all(check(s, result) for s in spec["checks"])
    raise ValueError(f"unknown checker {kind}")
