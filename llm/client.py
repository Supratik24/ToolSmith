"""One OpenAI-compatible client for every agent, with provider failover.

Each agent role has an ordered list of (provider, model). A provider whose key is
missing is skipped; a provider that returns 429 / 5xx / a connection error is put
on a short cooldown and the next one is tried. Ollama is the offline backup.
"""
from __future__ import annotations

import json
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

import config
from agent.events import emit

try:  # Optional Langfuse tracing: drop-in replacement for the OpenAI client.
    if config._env("LANGFUSE_PUBLIC_KEY"):
        from langfuse.openai import OpenAI  # type: ignore
    else:
        raise ImportError
except ImportError:
    from openai import OpenAI

import openai

T = TypeVar("T", bound=BaseModel)


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str
    supports_json_mode: bool = True

    @property
    def available(self) -> bool:
        return bool(self.api_key)


def _providers() -> dict[str, Provider]:
    return {
        "gemini": Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", config.GEMINI_API_KEY),
        "groq": Provider("groq", "https://api.groq.com/openai/v1", config.GROQ_API_KEY),
        "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", config.OPENROUTER_API_KEY),
        "anthropic": Provider("anthropic", "https://api.anthropic.com/v1/", config.ANTHROPIC_API_KEY, supports_json_mode=False),
        "ollama": Provider("ollama", config.OLLAMA_BASE_URL, "ollama" if config.USE_OLLAMA else ""),
    }


def role_routes() -> dict[str, list[tuple[str, str]]]:
    """Ordered (provider, model) list per agent role, following the blueprint's model table."""
    fast = ("gemini", config.GEMINI_MODEL)
    code = ("groq", config.GROQ_CODE_MODEL)
    free = ("openrouter", config.OPENROUTER_MODEL)
    o_gen = ("ollama", config.OLLAMA_GENERAL_MODEL)
    o_code = ("ollama", config.OLLAMA_CODER_MODEL)
    routes = {
        "planner": [fast, code, free, o_gen],
        "builder": [code, fast, free, o_code],
        "test_writer": [fast, code, free, o_code],
        "debugger": [code, fast, free, o_code],
        "executor": [fast, code, free, o_gen],
        "critic": [free, fast, code, o_gen],
        "baseline": [code, fast, free, o_code],
    }
    if config.PREFER_CLAUDE:
        smart = {"builder", "debugger", "critic", "baseline"}
        for role, chain in routes.items():
            model = config.CLAUDE_SMART_MODEL if role in smart else config.CLAUDE_FAST_MODEL
            chain.insert(0, ("anthropic", model))
    return routes


class LLMError(RuntimeError):
    pass


@dataclass
class CallStats:
    calls: int = 0
    failures: int = 0
    seconds: float = 0.0
    by_role: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0


_stats: ContextVar[CallStats | None] = ContextVar("toolsmith_llm_stats", default=None)


def start_stats() -> CallStats:
    s = CallStats()
    _stats.set(s)
    return s


def current_stats() -> CallStats | None:
    return _stats.get()


class LLMClient:
    def __init__(self) -> None:
        self.providers = _providers()
        self.routes = role_routes()
        self._clients: dict[str, OpenAI] = {}
        self._cooldown: dict[str, float] = {}
        self._json_mode_broken: set[tuple[str, str]] = set()
        self._lock = threading.Lock()

    # -- plumbing -----------------------------------------------------------
    def _client(self, p: Provider) -> OpenAI:
        with self._lock:
            if p.name not in self._clients:
                self._clients[p.name] = OpenAI(base_url=p.base_url, api_key=p.api_key,
                                               timeout=config.LLM_TIMEOUT, max_retries=0)
            return self._clients[p.name]

    def chain_for(self, role: str) -> list[tuple[Provider, str]]:
        out = []
        for pname, model in self.routes.get(role, self.routes["planner"]):
            p = self.providers[pname]
            if p.available and model:
                out.append((p, model))
        return out

    def describe(self) -> dict[str, list[str]]:
        return {r: [f"{p.name}:{m}" for p, m in self.chain_for(r)] for r in self.routes}

    # -- public API ---------------------------------------------------------
    def complete(self, role: str, messages: list[dict], temperature: float = 0.0, json_mode: bool = False) -> str:
        chain = self.chain_for(role)
        if not chain:
            raise LLMError("No LLM provider configured. Set GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY "
                           "in .env, or run Ollama locally (USE_OLLAMA=true).")
        # If every provider is cooling down (e.g. all rate-limited), wait for the soonest one
        # instead of failing instantly - with a single provider this is the normal case.
        soonest = min(self._cooldown.get(p.name, 0) for p, _ in chain)
        if soonest > time.time():
            wait = min(soonest - time.time(), 90)
            emit("llm_failover", role, f"all providers cooling down; waiting {wait:.0f}s")
            time.sleep(wait)
            for p, _ in chain:
                if self._cooldown.get(p.name, 0) <= time.time() + 1:
                    self._cooldown.pop(p.name, None)
        errors = []
        for p, model in chain:
            if self._cooldown.get(p.name, 0) > time.time():
                errors.append(f"{p.name}: cooling down")
                continue
            kwargs: dict = {"model": model, "messages": messages, "temperature": temperature}
            use_json = json_mode and p.supports_json_mode and (p.name, model) not in self._json_mode_broken
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            t0 = time.time()
            try:
                try:
                    resp = self._client(p).chat.completions.create(**kwargs)
                except openai.BadRequestError:
                    if not use_json:
                        raise
                    # Some models reject JSON mode: remember and retry without it.
                    self._json_mode_broken.add((p.name, model))
                    kwargs.pop("response_format", None)
                    resp = self._client(p).chat.completions.create(**kwargs)
            except openai.RateLimitError as e:
                wait = _retry_after(e) or 30
                self._cooldown[p.name] = time.time() + wait
                errors.append(f"{p.name}: rate limited (cooldown {wait:.0f}s)")
                emit("llm_failover", role, f"{p.name} rate-limited, trying next provider", {"provider": p.name})
                continue
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                # A timeout from the local Ollama means "slow", not "down": no cooldown for it.
                if not (p.name == "ollama" and isinstance(e, openai.APITimeoutError)):
                    self._cooldown[p.name] = time.time() + 15
                errors.append(f"{p.name}: {type(e).__name__}")
                emit("llm_failover", role, f"{p.name} unavailable ({type(e).__name__}), trying next", {"provider": p.name})
                continue
            except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError,
                    openai.BadRequestError, openai.UnprocessableEntityError) as e:
                errors.append(f"{p.name}:{model}: {type(e).__name__}: {str(e)[:200]}")
                emit("llm_failover", role, f"{p.name} refused the request ({type(e).__name__}), trying next",
                     {"provider": p.name})
                continue
            dt = time.time() - t0
            text = (resp.choices[0].message.content or "") if resp.choices else ""
            stats = current_stats()
            if stats is not None:
                stats.calls += 1
                stats.seconds += dt
                stats.by_role[role] = stats.by_role.get(role, 0) + 1
                if resp.usage:
                    stats.prompt_tokens += resp.usage.prompt_tokens or 0
                    stats.completion_tokens += resp.usage.completion_tokens or 0
            emit("llm_call", role, f"{p.name}:{model} answered in {dt:.1f}s",
                 {"provider": p.name, "model": model, "seconds": round(dt, 2)})
            return text
        stats = current_stats()
        if stats is not None:
            stats.failures += 1
        raise LLMError("All LLM providers failed: " + "; ".join(errors))

    def complete_json(self, role: str, prompt: str, schema: type[T], temperature: float = 0.0,
                      salvage: Callable[[str], dict | None] | None = None) -> T:
        """Ask for JSON, validate it with Pydantic, retry once with the error if parsing fails."""
        messages = [
            {"role": "system", "content": "You are one agent inside ToolSmith. Reply with ONE valid JSON object "
                                          "and nothing else: no prose, no markdown fences."},
            {"role": "user", "content": prompt},
        ]
        last_err = ""
        for attempt in range(2):
            text = self.complete(role, messages, temperature=temperature, json_mode=True)
            try:
                data = extract_json(text)
                return schema.model_validate(data)
            except (ValueError, ValidationError) as e:
                if salvage is not None:
                    data = salvage(text)
                    if data is not None:
                        try:
                            return schema.model_validate(data)
                        except ValidationError:
                            pass
                last_err = str(e)[:800]
                emit("parse_retry", role, f"reply was not valid JSON ({last_err[:120]}); retrying once")
                messages = messages + [
                    {"role": "assistant", "content": text[:6000]},
                    {"role": "user", "content": f"That reply could not be parsed: {last_err}\n"
                                                f"Return ONLY the corrected JSON object."},
                ]
        raise LLMError(f"{role}: invalid JSON after retry: {last_err}")


def _retry_after(e: Exception) -> float | None:
    try:
        v = e.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return float(v) if v else None
    except Exception:
        return None


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates fences and raw newlines in strings)."""
    if not text or not text.strip():
        raise ValueError("empty reply")
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    last = None
    for c in candidates:
        try:
            obj = json.loads(c, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as e:
            last = e
    raise ValueError(f"no JSON object found: {last}")


_PY = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def python_blocks(text: str) -> list[str]:
    return [b.strip() for b in _PY.findall(text or "") if b.strip()]


_client: LLMClient | None = None


def get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def set_client(c) -> None:
    """Swap the client (used by tests with a scripted fake LLM)."""
    global _client
    _client = c
