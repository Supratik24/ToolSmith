"""Central settings for ToolSmith, read from environment variables / .env."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _bool(name: str, default: bool) -> bool:
    v = _env(name)
    return default if not v else v.lower() in {"1", "true", "yes", "on"}


# Where the tool library (code, ChromaDB, SQLite) and run outputs live.
HOME = Path(_env("TOOLSMITH_HOME", str(ROOT / "library"))).resolve()
RUNS_DIR = Path(_env("TOOLSMITH_RUNS", str(ROOT / "runs"))).resolve()
DATA_DIR = Path(_env("TOOLSMITH_DATA", str(ROOT / "data"))).resolve()

# Sandbox: "auto" uses Docker when the daemon is reachable, else a local subprocess.
SANDBOX_MODE = _env("SANDBOX_MODE", "auto")  # auto | docker | local
SANDBOX_IMAGE = _env("SANDBOX_IMAGE", "toolsmith-sandbox")
SANDBOX_MEM = _env("SANDBOX_MEM", "256m")
SANDBOX_NANO_CPUS = int(_env("SANDBOX_NANO_CPUS", "500000000"))  # half a CPU
SANDBOX_TIMEOUT = int(_env("SANDBOX_TIMEOUT", "60"))
TEST_TIMEOUT = int(_env("TEST_TIMEOUT", "10"))  # per-test pytest-timeout

ALLOWED_PACKAGES = [p.strip() for p in _env("ALLOWED_PACKAGES", "pandas,numpy,matplotlib").split(",") if p.strip()]

MAX_DEBUG_ATTEMPTS = int(_env("MAX_DEBUG_ATTEMPTS", "3"))
SEARCH_K = int(_env("SEARCH_K", "5"))
SEARCH_MAX_DISTANCE = float(_env("SEARCH_MAX_DISTANCE", "0.6"))
ENABLE_CRITIC = _bool("ENABLE_CRITIC", True)
CRITIC_MIN_SCORE = int(_env("CRITIC_MIN_SCORE", "3"))

# Embeddings: auto | gemini | minilm | hash
EMBEDDINGS = _env("EMBEDDINGS", "auto")

# LLM providers (OpenAI-compatible). A provider without a key is skipped.
GEMINI_API_KEY = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
GROQ_API_KEY = _env("GROQ_API_KEY")
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY")
ANTHROPIC_API_KEY = _env("ANTHROPIC_API_KEY")
OLLAMA_BASE_URL = _env("OLLAMA_BASE_URL", "http://localhost:11434/v1")
USE_OLLAMA = _bool("USE_OLLAMA", True)

GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_EMBED_MODEL = _env("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GROQ_CODE_MODEL = _env("GROQ_CODE_MODEL", "openai/gpt-oss-120b")
OPENROUTER_MODEL = _env("OPENROUTER_MODEL", "openai/gpt-oss-20b:free")
OLLAMA_GENERAL_MODEL = _env("OLLAMA_GENERAL_MODEL", "llama3.2:3b")
OLLAMA_CODER_MODEL = _env("OLLAMA_CODER_MODEL", "qwen2.5-coder:3b")
CLAUDE_FAST_MODEL = _env("CLAUDE_FAST_MODEL", "claude-haiku-5-5")
CLAUDE_SMART_MODEL = _env("CLAUDE_SMART_MODEL", "claude-sonnet-5-5")
# Paid upgrade: when true and ANTHROPIC_API_KEY is set, Claude is tried first.
PREFER_CLAUDE = _bool("PREFER_CLAUDE", False)

LLM_TIMEOUT = float(_env("LLM_TIMEOUT", "180"))
OLLAMA_NUM_CTX = int(_env("OLLAMA_NUM_CTX", "8192"))
