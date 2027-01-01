"""FastAPI backend: REST for tasks, tools and stats; WebSocket /trace streams live agent steps.

    uvicorn app.main:api --port 8000
"""
from __future__ import annotations

import asyncio
import re
import secrets
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect  # noqa: E402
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
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_SAFE_INLINE_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}

api = FastAPI(title="ToolSmith", version="1.0", description="Self-tool-building AI agent")


class TaskIn(BaseModel):
    task: str
    files: list[str] = []
    use_critic: bool | None = None


def _check_token(token: str | None) -> bool:
    expected = config.API_TOKEN
    if not expected:
        return True
    return bool(token) and secrets.compare_digest(token, expected)


def _require_auth(request: Request) -> None:
    if not config.API_TOKEN:
        return
    auth = request.headers.get("authorization", "")
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    token = bearer or request.headers.get("x-api-key", "").strip()
    if not _check_token(token):
        raise HTTPException(401, "unauthorized")


def _safe_filename(raw: str | None) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw or "upload").name).lstrip(".")
    if not name or name in {".", ".."}:
        return "upload"
    return name[:120]


def _resolve_files(names: list[str]) -> list[Path]:
    """Only files from data/ or uploads/ may be handed to the agent."""
    out = []
    for n in names:
        name = _safe_filename(n)
        for base in (config.DATA_DIR, UPLOADS):
            base_resolved = base.resolve()
            p = (base_resolved / name).resolve()
            if p.is_relative_to(base_resolved) and p.is_file() and not p.is_symlink():
                out.append(p)
                break
        else:
            raise HTTPException(404, f"file not found: {name} (upload it first)")
    return out


def _run(task: TaskIn, listener=None) -> dict:
    if not _run_lock.acquire(timeout=5.0):
        raise HTTPException(429, "another task is currently running; try again shortly")
    try:
        return run_task(task.task, _resolve_files(task.files), use_critic=task.use_critic, listener=listener)
    finally:
        _run_lock.release()


@api.get("/", response_class=HTMLResponse)
def index():
    return WEB.read_text(encoding="utf-8") if WEB.exists() else "<h1>ToolSmith API</h1><a href='/docs'>/docs</a>"


@api.get("/health")
def health():
    return {"ok": True, "auth_required": bool(config.API_TOKEN), "providers": get_client().describe()}


@api.get("/files", dependencies=[Depends(_require_auth)])
def files():
    names = {p.name for base in (config.DATA_DIR, UPLOADS) if base.exists() for p in base.iterdir() if p.is_file()}
    return sorted(names)


@api.post("/upload", dependencies=[Depends(_require_auth)])
async def upload(file: UploadFile = File(...)):
    name = _safe_filename(file.filename)
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > _MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large (20 MB max)")
        chunks.append(chunk)
    dest = (UPLOADS.resolve() / name).resolve()
    if not dest.is_relative_to(UPLOADS.resolve()):
        raise HTTPException(400, "invalid filename")
    dest.write_bytes(b"".join(chunks))
    return {"name": name, "bytes": total}


@api.post("/task", dependencies=[Depends(_require_auth)])
async def task(body: TaskIn):
    _resolve_files(body.files)
    return await run_in_threadpool(_run, body)


@api.get("/tools", dependencies=[Depends(_require_auth)])
def tools(include_old: bool = False):
    return get_library().list_tools(include_old=include_old)


@api.get("/tools/{name}", dependencies=[Depends(_require_auth)])
def tool(name: str, version: int | None = None):
    lib = get_library()
    info = lib.get(name, version)
    if not info:
        raise HTTPException(404, "no such tool")
    return {**info, "code": lib.code(name, version), "tests": lib.tests(name, version)}


@api.get("/stats", dependencies=[Depends(_require_auth)])
def stats():
    return get_library().stats()


@api.get("/runs", dependencies=[Depends(_require_auth)])
def runs(limit: int = 50):
    return get_library().runs(limit)


@api.get("/runs/{run_id}/outputs/{filename}", dependencies=[Depends(_require_auth)])
def output(run_id: str, filename: str):
    if not re.fullmatch(r"[\w-]+", run_id):
        raise HTTPException(400, "bad run id")
    safe_name = _safe_filename(filename)
    runs_root = config.RUNS_DIR.resolve()
    p = (runs_root / run_id / "outputs" / safe_name).resolve()
    if not p.is_file() or p.is_symlink() or runs_root not in p.parents:
        raise HTTPException(404, "no such output")
    disp = "inline" if p.suffix.lower() in _SAFE_INLINE_IMAGES else "attachment"
    return FileResponse(
        p,
        filename=p.name,
        content_disposition_type=disp,
        headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; sandbox"},
    )


@api.websocket("/trace")
async def trace(ws: WebSocket):
    """Client sends {"task": ..., "files": [...]}; server streams every agent event, then the result."""
    if config.API_TOKEN:
        auth = ws.headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        token = bearer or ws.headers.get("x-api-key", "").strip() or ws.query_params.get("token", "")
        if not _check_token(token):
            await ws.close(code=1008)
            return
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        while True:
            raw = await ws.receive_json()
            if not isinstance(raw, dict):
                await ws.send_json({"type": "error", "error": "invalid payload"})
                continue
            body = TaskIn(**raw)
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
