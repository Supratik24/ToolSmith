import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SANDBOX_MODE", "local")
os.environ.setdefault("EMBEDDINGS", "hash")

import pytest  # noqa: E402

import config  # noqa: E402
from library import store  # noqa: E402
from sandbox import runner  # noqa: E402


@pytest.fixture()
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "SANDBOX_MODE", "local")
    runner.set_backend(None)
    library = store.ToolLibrary(tmp_path / "library", embeddings="hash")
    store.set_library(library)
    yield library
    store.set_library(None)
    runner.set_backend(None)
