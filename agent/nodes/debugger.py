"""Debugger: reads the pytest error, decides whether the code or the test is wrong, sends a fix."""
from __future__ import annotations

import config
from agent.events import emit
from agent.nodes.common import render, spec_text, strip_fences
from agent.state import AgentState, DebugReply
from llm.client import LLMError, get_client


def run(state: AgentState) -> dict:
    attempt = state.attempts + 1
    spec = state.current_spec or {}
    prompt = render("debugger", spec=spec_text(spec), code=state.code, tests=state.tests,
                    attempt=str(attempt), max_attempts=str(config.MAX_DEBUG_ATTEMPTS),
                    error_log=state.test_log[-4000:], allowed_packages=", ".join(config.ALLOWED_PACKAGES))
    update = {"attempts": attempt, "debug_attempts": state.debug_attempts + 1}
    try:
        fix = get_client().complete_json("debugger", prompt, DebugReply, temperature=0.2)
    except LLMError as e:
        emit("error", "debug", f"debugger failed: {e}")
        return update
    if fix.code.strip() and (fix.fix_target == "code" or fix.code.strip() != state.code.strip()):
        update["code"] = strip_fences(fix.code)
    if fix.fix_target == "test" and fix.tests.strip():
        update["tests"] = strip_fences(fix.tests)
    emit("debug", "debug", f"attempt {attempt}/{config.MAX_DEBUG_ATTEMPTS}: fixing the {fix.fix_target} - "
                           f"{fix.diagnosis}", {"fix_target": fix.fix_target, "diagnosis": fix.diagnosis})
    return update


def give_up(state: AgentState) -> dict:
    """After MAX_DEBUG_ATTEMPTS the task continues without this tool and reports the failure."""
    spec = state.current_spec or {}
    if state.test_summary == "no code":
        reason = f"code generation failed ({state.test_log[:200]})"
    else:
        reason = f"tests still failing after {state.attempts} fix attempt(s): {state.test_summary}"
    emit("tool_failed", "debug", f"giving up on '{spec.get('name')}': {reason}", {"log": state.test_log[-1500:]})
    return {"failed_tools": state.failed_tools + [{"name": spec.get("name"), "reason": reason}],
            "current_spec": None}
