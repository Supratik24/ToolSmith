import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from llm import client as llm_client
from llm.client import LLMClient, LLMError, Provider


class StubOpenAI:
    """Mimics client.chat.completions.create with a scripted list of results/exceptions."""

    def __init__(self, script):
        self.script = list(script)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))], usage=None)


def _rate_limit():
    req = httpx.Request("POST", "http://x")
    return openai.RateLimitError("429", response=httpx.Response(429, request=req, headers={"retry-after": "1"}),
                                 body=None)


def make(providers_script: dict[str, list]):
    c = LLMClient()
    c.providers = {n: Provider(n, "http://x", "key") for n in providers_script}
    c.routes = {"planner": [(n, "m") for n in providers_script]}
    c._clients = {n: StubOpenAI(s) for n, s in providers_script.items()}
    return c


def test_failover_on_429_to_next_provider():
    c = make({"groq": [_rate_limit()], "gemini": ['{"ok": 1}']})
    assert c.complete("planner", [{"role": "user", "content": "x"}]) == '{"ok": 1}'
    assert c._cooldown["groq"] > time.time()


def test_single_provider_waits_out_its_cooldown_instead_of_failing():
    c = make({"ollama": [_rate_limit(), "second try"]})
    with pytest.raises(LLMError):
        c.complete("planner", [{"role": "user", "content": "x"}])
    t0 = time.time()
    assert c.complete("planner", [{"role": "user", "content": "x"}]) == "second try"
    assert time.time() - t0 >= 0.5


def test_complete_json_retries_once_on_bad_json():
    from agent.state import Plan

    c = make({"gemini": ["not json at all", '{"steps": [], "reasoning": "ok"}']})
    assert c.complete_json("planner", "plan it", Plan).reasoning == "ok"


def test_planner_failure_is_not_a_success(lib, tmp_path):
    from agent.graph import run_task

    llm_client.set_client(make({"gemini": []}))  # empty script -> IndexError; wrap as LLM failure below

    class Down(LLMClient):
        def complete(self, *a, **k):
            raise LLMError("all providers down")

    llm_client.set_client(Down())
    try:
        out = run_task("anything")
    finally:
        llm_client.set_client(None)
    assert out["success"] == 0
    assert out["errors"] and "planner" in out["errors"][0]
