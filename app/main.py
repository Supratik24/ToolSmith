"""FastAPI backend: REST for tasks, tools and stats; WebSocket /trace streams live agent steps.

    uvicorn app.main:api --port 8000
"""
from __future__ import annotations

import asyncio
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import config  # noqa: E402
from agent.graph import run_task  # noqa: E402
from library.store import get_library  # noqa: E402
from llm.client import get_client  # noqa: E402

UPLOADS = config.RUNS_DIR / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
WEB = Path(__file__).resolve().parent / "ui" / "web" / "index.html"
_run_lock = threading.Lock()  # the agent uses process-wide singletons: one task at a time

api = FastAPI(title="ToolSmith", version="1.0", description="Self-tool-building AI agent")


class TaskIn(BaseModel):
    task: str
    files: list[str] = []
    use_critic: bool | None = None


def _resolve_files(names: list[str]) -> list[Path]:
    """Only files from data/ or uploads/ may be handed to the agent."""
    out = []
    for n in names:
        name = Path(n).name
        for base in (UPLOADS, config.DATA_DIR):
            p = base / name
            if p.is_file():
                out.append(p)
                break
        else:
            raise HTTPException(404, f"file not found: {name} (upload it first)")
    return out


def _run(task: TaskIn, listener=None) -> dict:
    with _run_lock:
        return run_task(task.task, _resolve_files(task.files), use_critic=task.use_critic, listener=listener)


@api.get("/", response_class=HTMLResponse)
def index():
    return WEB.read_text(encoding="utf-8") if WEB.exists() else "<h1>ToolSmith API</h1><a href='/docs'>/docs</a>"


@api.get("/health")
def health():
    return {"ok": True, "providers": get_client().describe()}


@api.get("/files")
def files():
    names = {p.name for base in (config.DATA_DIR, UPLOADS) if base.exists() for p in base.iterdir() if p.is_file()}
    return sorted(names)


@api.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename or "upload").name)
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "file too large (20 MB max)")
    (UPLOADS / name).write_bytes(data)
    return {"name": name, "bytes": len(data)}


@api.post("/task")
async def task(body: TaskIn):
    _resolve_files(body.files)
    return await run_in_threadpool(_run, body)


@api.get("/tools")
def tools(include_old: bool = False):
    return get_library().list_tools(include_old=include_old)


@api.get("/tools/{name}")
def tool(name: str, version: int | None = None):
    lib = get_library()
    info = lib.get(name, version)
    if not info:
        raise HTTPException(404, "no such tool")
    return {**info, "code": lib.code(name, version), "tests": lib.tests(name, version)}


@api.get("/stats")
def stats():
    return get_library().stats()


@api.get("/runs")
def runs(limit: int = 50):
    return get_library().runs(limit)


@api.get("/runs/{run_id}/outputs/{filename}")
def output(run_id: str, filename: str):
    if not re.fullmatch(r"[\w-]+", run_id):
        raise HTTPException(400, "bad run id")
    p = (config.RUNS_DIR / run_id / "outputs" / Path(filename).name).resolve()
    if not p.is_file() or config.RUNS_DIR.resolve() not in p.parents:
        raise HTTPException(404, "no such output")
    return FileResponse(p)


@api.websocket("/trace")
async def trace(ws: WebSocket):
    """Client sends {"task": ..., "files": [...]}; server streams every agent event, then the result."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        while True:
            body = TaskIn(**(await ws.receive_json()))
            queue: asyncio.Queue = asyncio.Queue()

            def listener(event: dict) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "event", "event": event})

            async def worker():
                try:
                    result = await run_in_threadpool(_run, body, listener)
                    await queue.put({"type": "result", "result": result})
                except Exception as e:  # report instead of dropping the socket
                    detail = e.detail if isinstance(e, HTTPException) else f"{type(e).__name__}: {e}"
                    await queue.put({"type": "error", "error": detail})

            job = asyncio.create_task(worker())
            while True:
                msg = await queue.get()
                await ws.send_json(_jsonable(msg))
                if msg["type"] in {"result", "error"}:
                    break
            await job
    except WebSocketDisconnect:
        return


def _jsonable(o):
    import json

    return json.loads(json.dumps(o, default=str))
