"""Builder + Test Writer: write the function and its pytest tests separately from the same spec."""
from __future__ import annotations

import contextvars
import time
from concurrent.futures import ThreadPoolExecutor

import config
from agent.events import emit
from agent.nodes.common import render, spec_text, strip_fences
from agent.state import AgentState, BuilderReply, TestsReply
from library.store import get_library
from llm.client import LLMError, get_client, python_blocks


def _salvage_code(text: str):
    blocks = python_blocks(text)
    return {"code": blocks[0], "dependencies": []} if blocks else None


def _salvage_tests(text: str):
    blocks = python_blocks(text)
    return {"tests": blocks[0]} if blocks else None


def write_code(spec: dict) -> BuilderReply:
    lib = get_library()
    composable = []
    for t in spec.get("uses_tools", []):
        info = lib.get(t)
        if info:
            composable.append(f"- {t}: {info['description']} | {info['signature']}")
    prompt = render("builder", spec=spec_text(spec), name=spec["name"],
                    arg_names=", ".join(spec.get("inputs", {})) or "(none)",
                    composable="\n".join(composable) or "(none)",
                    allowed_packages=", ".join(config.ALLOWED_PACKAGES))
    return get_client().complete_json("builder", prompt, BuilderReply, temperature=0.2, salvage=_salvage_code)


def write_tests(spec: dict) -> TestsReply:
    # The Test Writer sees only the spec, never the code, so tests are not written to fit the code.
    prompt = render("test_writer", spec=spec_text({k: v for k, v in spec.items() if k != "uses_tools"}),
                    name=spec["name"], arg_names=", ".join(spec.get("inputs", {})) or "(none)",
                    allowed_packages=", ".join(config.ALLOWED_PACKAGES))
    return get_client().complete_json("test_writer", prompt, TestsReply, temperature=0.2, salvage=_salvage_tests)


def run(state: AgentState) -> dict:
    spec, rest = state.pending_specs[0], state.pending_specs[1:]
    emit("node", "build", f"building new tool '{spec['name']}': {spec.get('purpose', '')}", {"spec": spec})
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_code = pool.submit(contextvars.copy_context().run, write_code, spec)
        f_tests = pool.submit(contextvars.copy_context().run, write_tests, spec)
        try:
            code_reply, tests_reply = f_code.result(), f_tests.result()
        except LLMError as e:
            emit("error", "build", f"could not generate '{spec['name']}': {e}")
            return {"current_spec": spec, "pending_specs": rest, "code": "", "tests": "", "attempts":
                    config.MAX_DEBUG_ATTEMPTS, "tests_passed": False, "test_log": f"LLM error: {e}",
                    "build_started": t0, "tools_attempted": state.tools_attempted + 1}
    code, tests = strip_fences(code_reply.code), strip_fences(tests_reply.tests)
    emit("code", "build", f"wrote {len(code.splitlines())} lines of code and "
                          f"{tests.count('def test_')} tests in {time.time() - t0:.1f}s",
         {"name": spec["name"], "code": code, "tests": tests})
    return {"current_spec": spec, "pending_specs": rest, "code": code, "tests": tests,
            "dependencies": code_reply.dependencies, "attempts": 0, "tests_passed": False, "test_log": "",
            "build_started": t0, "tools_attempted": state.tools_attempted + 1}
