"""Static safety check run on every piece of generated code BEFORE it is executed.

Layer 1 of ToolSmith's defence (layer 2 is the Docker sandbox, layer 3 the Critic):
  * the Python ``ast`` module blocks dangerous imports, calls and attribute tricks;
  * ``bandit`` (if installed) blocks HIGH-severity findings;
  * ``ruff`` (if installed) adds lint warnings for the Debugger (never blocks).
"""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import config

BANNED_MODULES = {
    "subprocess", "socket", "ssl", "socketserver", "asyncio", "selectors",
    "requests", "urllib", "urllib2", "urllib3", "http", "httpx", "aiohttp", "ftplib", "smtplib",
    "telnetlib", "poplib", "imaplib", "nntplib", "xmlrpc", "webbrowser",
    "ctypes", "cffi", "multiprocessing", "threading", "_thread", "concurrent", "signal", "pty", "fcntl",
    "resource", "mmap", "shutil", "importlib", "pkgutil", "runpy", "code", "codeop", "pickle", "marshal",
    "shelve", "dill", "builtins", "__builtin__", "gc", "inspect", "sysconfig", "site", "venv", "ensurepip",
    "winreg", "msvcrt", "_winapi", "posix", "nt", "pwd", "grp", "tkinter", "turtle", "sqlite3", "dbm",
}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input", "globals", "locals", "vars",
                "memoryview", "exit", "quit"}
BANNED_OS_ATTRS = {
    "system", "popen", "remove", "unlink", "rmdir", "removedirs", "rename", "renames", "replace", "kill",
    "killpg", "fork", "forkpty", "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp",
    "execvpe", "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "posix_spawn", "posix_spawnp", "chmod", "chown", "lchown", "putenv", "unsetenv", "setuid", "setgid",
    "startfile", "symlink", "link", "truncate", "chdir", "chroot", "environ",
}
BANNED_SYS_ATTRS = {"modules", "exit", "setrecursionlimit", "settrace", "setprofile", "_getframe", "addaudithook"}
BANNED_DUNDERS = {"__subclasses__", "__globals__", "__builtins__", "__code__", "__bases__", "__mro__",
                  "__closure__", "__getattribute__", "__dict__", "__class__", "__loader__", "__spec__",
                  "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame", "tb_frame"}
REFLECTION = {"getattr", "setattr", "delattr", "hasattr"}


@dataclass
class SafetyResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def report(self) -> str:
        lines = [f"BLOCKED: {i}" for i in self.issues] + [f"lint: {w}" for w in self.warnings]
        return "\n".join(lines)


def allowed_modules(extra: set[str] | None = None, for_tests: bool = False) -> set[str]:
    std = set(getattr(sys, "stdlib_module_names", ())) - BANNED_MODULES
    allowed = std | {p.split(".")[0] for p in config.ALLOWED_PACKAGES} | {"tool"}
    if for_tests:
        allowed |= {"pytest"}
    return allowed | (extra or set())


def check_code(code: str, *, for_tests: bool = False, function_name: str | None = None,
               extra_modules: set[str] | None = None, run_linters: bool = True) -> SafetyResult:
    res = SafetyResult(ok=True)
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return SafetyResult(False, [f"SyntaxError line {e.lineno}: {e.msg}"])

    allowed = allowed_modules(extra_modules, for_tests)
    os_aliases, sys_aliases = {"os"}, {"sys"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root not in allowed:
                    res.issues.append(f"line {node.lineno}: import of '{a.name}' is not allowed")
                if root == "os":
                    os_aliases.add(a.asname or "os")
                if root == "sys":
                    sys_aliases.add(a.asname or "sys")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".")[0]
            if node.level == 0 and root not in allowed:
                res.issues.append(f"line {node.lineno}: import from '{mod}' is not allowed")
            for a in node.names:
                if root == "os" and a.name in BANNED_OS_ATTRS | {"*"}:
                    res.issues.append(f"line {node.lineno}: 'from os import {a.name}' is not allowed")
                if root == "sys" and a.name in BANNED_SYS_ATTRS | {"*"}:
                    res.issues.append(f"line {node.lineno}: 'from sys import {a.name}' is not allowed")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id in BANNED_CALLS:
                    res.issues.append(f"line {node.lineno}: call to '{f.id}()' is not allowed")
                if f.id in REFLECTION and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                        and isinstance(node.args[1].value, str) and node.args[1].value.startswith("_"):
                    res.issues.append(f"line {node.lineno}: reflective access to '{node.args[1].value}'")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_DUNDERS:
                res.issues.append(f"line {node.lineno}: access to '{node.attr}' is not allowed")
            if isinstance(node.value, ast.Name):
                if node.value.id in os_aliases and node.attr in BANNED_OS_ATTRS:
                    res.issues.append(f"line {node.lineno}: 'os.{node.attr}' is not allowed")
                if node.value.id in sys_aliases and node.attr in BANNED_SYS_ATTRS:
                    res.issues.append(f"line {node.lineno}: 'sys.{node.attr}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in {"__builtins__", "__loader__"}:
            res.issues.append(f"line {node.lineno}: access to '{node.id}' is not allowed")

    if function_name and not for_tests:
        names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if function_name not in names:
            res.issues.append(f"no top-level function named '{function_name}' (found: {sorted(names) or 'none'})")

    if run_linters and not for_tests:
        res.issues += _bandit_high(code)
    if run_linters:
        res.warnings += _ruff_warnings(code)
    res.issues = list(dict.fromkeys(res.issues))
    res.ok = not res.issues
    return res


def _tmp_py(code: str) -> Path:
    fd = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8")
    fd.write(code)
    fd.close()
    return Path(fd.name)


def _bandit_high(code: str) -> list[str]:
    try:
        import bandit  # noqa: F401
    except ImportError:
        return []
    path = _tmp_py(code)
    try:
        r = subprocess.run([sys.executable, "-m", "bandit", "-q", "-f", "json", "-lll", str(path)],
                           capture_output=True, text=True, timeout=60)
        data = json.loads(r.stdout or "{}")
        return [f"bandit {x['test_id']} line {x['line_number']}: {x['issue_text']}"
                for x in data.get("results", []) if x.get("issue_severity") == "HIGH"]
    except Exception:
        return []
    finally:
        path.unlink(missing_ok=True)


def _ruff_warnings(code: str) -> list[str]:
    exe = shutil.which("ruff")
    cmd = [exe] if exe else [sys.executable, "-m", "ruff"]
    path = _tmp_py(code)
    try:
        r = subprocess.run(cmd + ["check", "--no-cache", "--quiet", "--select", "F", "--output-format", "concise",
                                  str(path)], capture_output=True, text=True, timeout=60)
        out = []
        for line in r.stdout.splitlines():
            if ":" in line and "F401" not in line:
                out.append(line.replace(str(path), "code"))
        return out[:10]
    except Exception:
        return []
    finally:
        path.unlink(missing_ok=True)
