"""Tiny event bus: every agent step emits an event for the live trace (UI, WebSocket, trace file)."""
from __future__ import annotations

import json
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Callable

Listener = Callable[[dict], None]

_listeners: ContextVar[tuple[Listener, ...]] = ContextVar("toolsmith_listeners", default=())
_trace_file: ContextVar[Path | None] = ContextVar("toolsmith_trace_file", default=None)


def subscribe(fn: Listener) -> None:
    _listeners.set(_listeners.get() + (fn,))


def set_trace_file(path: Path | None) -> None:
    _trace_file.set(path)


def reset() -> None:
    _listeners.set(())
    _trace_file.set(None)


def emit(kind: str, node: str, message: str, data: dict | None = None) -> dict:
    event = {"ts": round(time.time(), 3), "type": kind, "node": node, "message": message, "data": data or {}}
    path = _trace_file.get()
    if path is not None:
        try:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, default=str) + "\n")
        except OSError:
            pass
    for fn in _listeners.get():
        try:
            fn(event)
        except Exception:  # a broken listener must never break the agent
            pass
    return event
