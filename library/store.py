"""Tool library: ChromaDB for meaning-based search, SQLite for metadata, folders for code.

Layout under TOOLSMITH_HOME (default ./library):
    tools/<name>/v<k>/tool.py, test_tool.py, meta.json
    db/            ChromaDB persistent store (one entry per tool = its latest active version)
    meta.sqlite    tools, usage and runs tables (usage count, success rate, versions, metrics)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tools (
    name TEXT NOT NULL, version INTEGER NOT NULL, description TEXT, signature TEXT, tags TEXT,
    path TEXT, created_at REAL, scores TEXT, status TEXT DEFAULT 'active', build_attempts INTEGER,
    build_seconds REAL, uses_tools TEXT, dependencies TEXT, test_summary TEXT,
    PRIMARY KEY (name, version));
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, version INTEGER, ts REAL, success INTEGER,
    run_id TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, task TEXT, setup TEXT, started REAL, duration REAL, success INTEGER, answer TEXT,
    tools_built TEXT, tools_reused TEXT, tools_failed TEXT, llm_calls INTEGER, debug_attempts INTEGER,
    safety_blocks INTEGER, first_try_passes INTEGER, tools_attempted INTEGER, steps INTEGER,
    reused_steps INTEGER);
"""


# --------------------------------------------------------------------------- embeddings
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings  # noqa: E402
from chromadb.utils.embedding_functions import register_embedding_function  # noqa: E402


@register_embedding_function
class HashEmbedding(EmbeddingFunction[Documents]):
    """Dependency-free fallback: hashed word + character-trigram bag, L2-normalised."""

    dim = 512

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        import numpy as np

        return [np.array(self._embed(t), dtype=np.float32) for t in input]

    @staticmethod
    def name() -> str:
        return "toolsmith-hash"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "HashEmbedding":
        return HashEmbedding()

    def default_space(self):
        return "cosine"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
        feats = words + [w[i:i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if f in words else 0.5
        n = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / n for v in vec]


def make_embedder(kind: str | None = None):
    kind = kind or config.EMBEDDINGS
    from chromadb.utils import embedding_functions as ef

    if kind in {"auto", "gemini"} and config.GEMINI_API_KEY:
        try:
            return ef.GoogleGenerativeAiEmbeddingFunction(api_key=config.GEMINI_API_KEY,
                                                          model_name=config.GEMINI_EMBED_MODEL)
        except Exception:
            if kind == "gemini":
                raise
    if kind in {"auto", "minilm"}:
        try:
            return ef.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2", device="cpu")
        except Exception:
            if kind == "minilm":
                raise
    return HashEmbedding()


# --------------------------------------------------------------------------- library
class ToolLibrary:
    def __init__(self, home: Path | str | None = None, embeddings: str | None = None) -> None:
        self.home = Path(home or config.HOME).resolve()
        self.tools_dir = self.home / "tools"
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.home / "meta.sqlite", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._embeddings = embeddings
        self._col = None

    # Chroma is created lazily so listing/stats never load the embedding model.
    @property
    def col(self):
        if self._col is None:
            import chromadb

            client = chromadb.PersistentClient(path=str(self.home / "db"))
            self._col = client.get_or_create_collection(
                "tools", embedding_function=make_embedder(self._embeddings), metadata={"hnsw:space": "cosine"})
        return self._col

    # ----------------------------------------------------------------- search
    def search(self, task: str, k: int | None = None, max_distance: float | None = None) -> list[dict]:
        k = k or config.SEARCH_K
        max_distance = config.SEARCH_MAX_DISTANCE if max_distance is None else max_distance
        with self._lock:
            n = self.col.count()
            if n == 0:
                return []
            r = self.col.query(query_texts=[task], n_results=min(k, n))
        hits = []
        for meta, dist in zip(r["metadatas"][0], r["distances"][0]):
            if dist <= max_distance:
                info = self.get(meta["name"])
                if info and info["status"] == "active":
                    info["distance"] = round(dist, 3)
                    hits.append(info)
        return hits

    # ----------------------------------------------------------------- save
    def save(self, *, name: str, description: str, signature: str, code: str, tests: str,
             tags: list[str] | None = None, scores: dict | None = None, build_attempts: int = 0,
             build_seconds: float = 0.0, uses_tools: list[str] | None = None,
             dependencies: list[str] | None = None, test_summary: str = "", spec: dict | None = None) -> dict:
        with self._lock:
            row = self.db.execute("SELECT MAX(version) v FROM tools WHERE name=?", (name,)).fetchone()
            version = (row["v"] or 0) + 1
            folder = self.tools_dir / name / f"v{version}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "tool.py").write_text(code, encoding="utf-8")
            (folder / "test_tool.py").write_text(tests, encoding="utf-8")
            meta = {"name": name, "version": version, "description": description, "signature": signature,
                    "tags": tags or [], "scores": scores or {}, "uses_tools": uses_tools or [],
                    "dependencies": dependencies or [], "spec": spec or {}, "test_summary": test_summary,
                    "created_at": time.time()}
            (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            # Older versions stay on disk but are no longer the active one.
            self.db.execute("UPDATE tools SET status='superseded' WHERE name=? AND status!='superseded'", (name,))
            self.db.execute(
                "INSERT INTO tools VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (name, version, description, signature, json.dumps(tags or []), str(folder), time.time(),
                 json.dumps(scores or {}), "active", build_attempts, build_seconds,
                 json.dumps(uses_tools or []), json.dumps(dependencies or []), test_summary))
            self.db.commit()
            doc = f"{name.replace('_', ' ')}: {description} Signature: {signature}. Tags: {', '.join(tags or [])}"
            self.col.upsert(ids=[name], documents=[doc],
                            metadatas=[{"name": name, "signature": signature, "path": str(folder),
                                        "version": version}])
        return self.get(name)

    # ----------------------------------------------------------------- read
    def _row_to_info(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ("tags", "scores", "uses_tools", "dependencies"):
            d[k] = json.loads(d.get(k) or ("{}" if k == "scores" else "[]"))
        u = self.db.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(success),0) ok FROM usage WHERE name=?", (d["name"],)).fetchone()
        d["usage_count"] = u["n"]
        d["success_count"] = u["ok"]
        d["success_rate"] = round(u["ok"] / u["n"], 3) if u["n"] else None
        return d

    def get(self, name: str, version: int | None = None) -> dict | None:
        with self._lock:
            if version is None:
                r = self.db.execute("SELECT * FROM tools WHERE name=? ORDER BY (status='active') DESC, version DESC "
                                    "LIMIT 1", (name,)).fetchone()
            else:
                r = self.db.execute("SELECT * FROM tools WHERE name=? AND version=?", (name, version)).fetchone()
            return self._row_to_info(r) if r else None

    def code(self, name: str, version: int | None = None) -> str | None:
        info = self.get(name, version)
        if not info:
            return None
        return (Path(info["path"]) / "tool.py").read_text(encoding="utf-8")

    def tests(self, name: str, version: int | None = None) -> str | None:
        info = self.get(name, version)
        return (Path(info["path"]) / "test_tool.py").read_text(encoding="utf-8") if info else None

    def has_active(self, name: str) -> bool:
        info = self.get(name)
        return bool(info and info["status"] == "active")

    def list_tools(self, include_old: bool = False) -> list[dict]:
        with self._lock:
            q = "SELECT * FROM tools" + ("" if include_old else " WHERE status!='superseded'") + \
                " ORDER BY created_at"
            return [self._row_to_info(r) for r in self.db.execute(q).fetchall()]

    def modules_for(self, names: list[str]) -> dict[str, str]:
        """Source of the given tools plus every library tool they compose (transitively)."""
        out: dict[str, str] = {}
        stack = list(names)
        while stack:
            n = stack.pop()
            if n in out:
                continue
            info = self.get(n)
            if not info:
                continue
            out[n] = self.code(n)
            stack += info["uses_tools"]
        return out

    # ----------------------------------------------------------------- usage + versioning
    def record_usage(self, name: str, success: bool, run_id: str = "", error: str = "") -> None:
        with self._lock:
            info = self.get(name)
            if not info:
                return
            self.db.execute("INSERT INTO usage(name, version, ts, success, run_id, error) VALUES (?,?,?,?,?,?)",
                            (name, info["version"], time.time(), int(success), run_id, error[:500]))
            # A saved tool that keeps failing is flagged; the Planner then builds v<k+1>.
            recent = self.db.execute("SELECT success FROM usage WHERE name=? AND version=? ORDER BY id DESC LIMIT 4",
                                     (name, info["version"])).fetchall()
            fails = sum(1 for r in recent if not r["success"])
            if not success and fails >= 2 and fails / len(recent) >= 0.5:
                self.db.execute("UPDATE tools SET status='needs_rebuild' WHERE name=? AND version=?",
                                (name, info["version"]))
                try:
                    self.col.delete(ids=[name])
                except Exception:
                    pass
            self.db.commit()

    # ----------------------------------------------------------------- runs + stats
    def record_run(self, run: dict) -> None:
        cols = ["id", "task", "setup", "started", "duration", "success", "answer", "tools_built", "tools_reused",
                "tools_failed", "llm_calls", "debug_attempts", "safety_blocks", "first_try_passes",
                "tools_attempted", "steps", "reused_steps"]
        vals = [json.dumps(run.get(c)) if isinstance(run.get(c), (list, dict)) else run.get(c) for c in cols]
        with self._lock:
            self.db.execute(f"INSERT OR REPLACE INTO runs({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
            self.db.commit()

    def runs(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM runs ORDER BY started DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("tools_built", "tools_reused", "tools_failed"):
                d[k] = json.loads(d[k] or "[]")
            out.append(d)
        return out

    def stats(self) -> dict:
        with self._lock:
            t = self.db.execute("SELECT COUNT(DISTINCT name) n, COUNT(*) versions FROM tools").fetchone()
            active = self.db.execute("SELECT COUNT(*) n FROM tools WHERE status='active'").fetchone()["n"]
            u = self.db.execute("SELECT COUNT(*) n, COALESCE(SUM(success),0) ok FROM usage").fetchone()
            saved = self.db.execute(
                "SELECT COALESCE(SUM(t.build_seconds),0) s FROM usage u JOIN tools t "
                "ON u.name=t.name AND u.version=t.version "
                "WHERE u.success=1 AND u.run_id NOT IN (SELECT id FROM runs WHERE tools_built LIKE "
                "'%\"' || u.name || '\"%')").fetchone()["s"]
            r = self.db.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(success),0) ok, COALESCE(AVG(duration),0) avg_s, "
                "COALESCE(SUM(llm_calls),0) calls, COALESCE(SUM(debug_attempts),0) dbg, "
                "COALESCE(SUM(safety_blocks),0) blocks, COALESCE(SUM(first_try_passes),0) ftp, "
                "COALESCE(SUM(tools_attempted),0) att, COALESCE(SUM(steps),0) steps, "
                "COALESCE(SUM(reused_steps),0) reused FROM runs").fetchone()
        return {
            "tools_created": t["n"], "tool_versions": t["versions"], "active_tools": active,
            "tests_passed": t["versions"],  # every saved version passed its tests
            "tool_calls": u["n"], "tool_call_success_rate": round(u["ok"] / u["n"], 3) if u["n"] else None,
            "reuse_count": r["reused"], "time_saved_seconds": round(saved, 1),
            "runs": r["n"], "run_success_rate": round(r["ok"] / r["n"], 3) if r["n"] else None,
            "avg_run_seconds": round(r["avg_s"], 1), "llm_calls": r["calls"], "debug_attempts": r["dbg"],
            "safety_blocks": r["blocks"],
            "first_try_pass_rate": round(r["ftp"] / r["att"], 3) if r["att"] else None,
            "tool_reuse_rate": round(r["reused"] / r["steps"], 3) if r["steps"] else None,
        }


_default: ToolLibrary | None = None


def get_library() -> ToolLibrary:
    global _default
    if _default is None:
        _default = ToolLibrary()
    return _default


def set_library(lib: ToolLibrary | None) -> None:
    global _default
    _default = lib
