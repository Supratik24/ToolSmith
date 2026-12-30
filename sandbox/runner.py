"""Run generated code + pytest in an isolated sandbox and return pass/fail and logs.

Backends:
  * DockerBackend - the real sandbox from the blueprint: no network, 256 MB RAM, half a CPU,
    read-only root filesystem, all capabilities dropped, a timeout.
  * LocalBackend  - fallback when Docker is not running (e.g. Hugging Face Spaces, CI). Runs a
    separate Python process in a temp folder with a timeout (plus memory/CPU rlimits on Linux).
    It is weaker isolation, so the AST safety check is the main guard there.
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import config
from agent.events import emit

SANDBOX_DIR = Path(__file__).resolve().parent


@dataclass
class RunResult:
    passed: bool
    log: str
    returncode: int
    backend: str
    seconds: float
    timed_out: bool = False
    outputs: list[Path] = field(default_factory=list)

    @property
    def summary(self) -> str:
        m = re.findall(r"(\d+) (passed|failed|error|errors)", self.log)
        if m:
            return ", ".join(f"{n} {w}" for n, w in m)
        return "timed out" if self.timed_out else ("ok" if self.passed else f"exit code {self.returncode}")


def _materialize(root: Path, files: dict[str, str | bytes | Path]) -> None:
    for rel, content in files.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Path):
            shutil.copy2(content, dest)
        elif isinstance(content, bytes):
            dest.write_bytes(content)
        else:
            dest.write_text(content, encoding="utf-8")


def _collect(root: Path, subdir: str | None, dest: Path | None) -> list[Path]:
    if not subdir or dest is None:
        return []
    src = root / subdir
    if not src.exists():
        return []
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for p in src.rglob("*"):
        if p.is_file():
            target = dest / p.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            out.append(target)
    return out


class LocalBackend:
    name = "local"

    def run(self, workdir: Path, argv: list[str], timeout: int) -> tuple[int, str, bool]:
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA",
                                "USERPROFILE", "HOME", "LANG", "PROGRAMDATA"}}
        env.update({"MPLBACKEND": "Agg", "MPLCONFIGDIR": str(workdir / ".mpl"), "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONIOENCODING": "utf-8", "NO_PROXY": "*", "HTTP_PROXY": "http://0.0.0.0:9",
                    "HTTPS_PROXY": "http://0.0.0.0:9"})
        preexec = None
        if os.name == "posix":
            def preexec():  # pragma: no cover - linux only
                import resource
                mem = 512 * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
                resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout))
        cmd = [sys.executable, "-E"] + argv[1:] if argv[0] == "python" else argv
        try:
            p = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout, preexec_fn=preexec)
            return p.returncode, (p.stdout or "") + (p.stderr or ""), False
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"")
            out = out.decode(errors="replace") if isinstance(out, bytes) else out
            return 124, out + f"\nTIMEOUT: sandbox run exceeded {timeout}s", True


class DockerBackend:
    name = "docker"

    def __init__(self) -> None:
        import docker  # type: ignore

        self.client = docker.from_env(timeout=10)
        self.client.ping()
        self._ensure_image()

    def _ensure_image(self) -> None:
        import docker  # type: ignore

        try:
            self.client.images.get(config.SANDBOX_IMAGE)
        except docker.errors.ImageNotFound:
            emit("sandbox", "sandbox", f"building Docker image '{config.SANDBOX_IMAGE}' (first run only)")
            self.client.images.build(path=str(SANDBOX_DIR), tag=config.SANDBOX_IMAGE, rm=True)

    def run(self, workdir: Path, argv: list[str], timeout: int) -> tuple[int, str, bool]:
        import requests

        c = self.client.containers.run(
            config.SANDBOX_IMAGE, argv,
            volumes={str(workdir): {"bind": "/workspace", "mode": "rw"}},
            working_dir="/workspace", network_disabled=True,
            mem_limit=config.SANDBOX_MEM, memswap_limit=config.SANDBOX_MEM, nano_cpus=config.SANDBOX_NANO_CPUS,
            pids_limit=64, read_only=True, tmpfs={"/tmp": "size=64m"}, cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            environment={"MPLBACKEND": "Agg", "MPLCONFIGDIR": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
            detach=True)
        timed_out = False
        try:
            result = c.wait(timeout=timeout)
            code = int(result.get("StatusCode", 1))
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            timed_out, code = True, 124
            c.kill()
        logs = c.logs().decode(errors="replace")
        c.remove(force=True)
        if timed_out:
            logs += f"\nTIMEOUT: sandbox run exceeded {timeout}s"
        if code == 137:
            logs += f"\nKILLED: container exceeded its {config.SANDBOX_MEM} memory limit"
        return code, logs, timed_out


_backend = None


def get_backend():
    global _backend
    if _backend is not None:
        return _backend
    mode = config.SANDBOX_MODE
    if mode in {"auto", "docker"}:
        try:
            _backend = DockerBackend()
            emit("sandbox", "sandbox", "using Docker sandbox (no network, 256 MB, 0.5 CPU)")
            return _backend
        except Exception as e:
            if mode == "docker":
                raise RuntimeError(f"Docker sandbox requested but unavailable: {e}") from e
            emit("sandbox", "sandbox", f"Docker unavailable ({type(e).__name__}); using local subprocess sandbox")
    _backend = LocalBackend()
    return _backend


def set_backend(b) -> None:
    global _backend
    _backend = b


def execute(files: dict[str, str | bytes | Path], argv: list[str], timeout: int | None = None,
            collect: str | None = None, collect_to: Path | None = None) -> RunResult:
    backend = get_backend()
    timeout = timeout or config.SANDBOX_TIMEOUT
    base = os.environ.get("SANDBOX_WORKDIR") or None
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="toolsmith-", dir=base) as d:
        root = Path(d)
        _materialize(root, files)
        if collect:
            (root / collect).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        code, log, timed_out = backend.run(root, argv, timeout)
        outputs = _collect(root, collect, collect_to)
        return RunResult(passed=(code == 0), log=log[-6000:], returncode=code, backend=backend.name,
                         seconds=round(time.time() - t0, 2), timed_out=timed_out, outputs=outputs)


def _has_pytest_timeout(backend) -> bool:
    return backend.name == "docker" or importlib.util.find_spec("pytest_timeout") is not None


def run_tests(code: str, tests: str, modules: dict[str, str] | None = None, timeout: int | None = None) -> RunResult:
    """Write tool.py + test_tool.py (+ any library tools it composes) and run pytest."""
    files: dict[str, str | bytes | Path] = {"tool.py": code, "test_tool.py": tests}
    for name, src in (modules or {}).items():
        files[f"{name}.py"] = src
    argv = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", "-rN", "test_tool.py"]
    if _has_pytest_timeout(get_backend()):
        argv.insert(4, f"--timeout={config.TEST_TIMEOUT}")
    return execute(files, argv, timeout=timeout)
