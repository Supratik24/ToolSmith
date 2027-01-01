"""Debugger: reads the pytest error, decides whether the code or the test is wrong, sends a fix."""
from __future__ import annotations

import ast

import config
from agent.events import emit
from agent.nodes.common import render, spec_text, strip_fences
from agent.state import AgentState, DebugReply
from llm.client import LLMError, get_client


def _count_real_tests(src: str) -> int:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return 0
    count = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assert) and not (
                        isinstance(sub.test, ast.Constant) and bool(sub.test.value)):
                    count += 1
                    break
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr in {"raises", "warns", "fail", "approx"}):
                    count += 1
                    break
    return count


def run(state: AgentState) -> dict:
    attempt = state.attempts + 1
    spec = state.current_spec or {}
    prompt = render("debugger", spec=spec_text(spec), code=state.code, tests=state.tests,
                    attempt=str(attempt), max_attempts=str(config.MAX_DEBUG_ATTEMPTS),
                    error_log=state.test_log[-4000:], allowed_packages=", ".join(config.ALLOWED_PACKAGES))
    update: dict = {"attempts": attempt, "debug_attempts": state.debug_attempts + 1, "debug_error": False}
    try:
        fix = get_client().complete_json("debugger", prompt, DebugReply, temperature=0.2)
    except LLMError as e:
        emit("error", "debug", f"debugger failed: {e}")
        update["debug_error"] = True
        return update
    if fix.fix_target == "code" and fix.code.strip():
        update["code"] = strip_fences(fix.code)
    elif fix.fix_target == "test" and fix.tests.strip():
        candidate = strip_fences(fix.tests)
        old_n = _count_real_tests(state.tests)
        new_n = _count_real_tests(candidate)
        if new_n == 0 or (old_n > 0 and new_n < old_n):
            emit("error", "debug", "rejected debugger test edit that removed or weakened assertions")
        else:
            update["tests"] = candidate
    emit("debug", "debug", f"attempt {attempt}/{config.MAX_DEBUG_ATTEMPTS}: fixing the {fix.fix_target} - "
                           f"{fix.diagnosis}", {"fix_target": fix.fix_target, "diagnosis": fix.diagnosis})
    return update


def give_up(state: AgentState) -> dict:
    """After MAX_DEBUG_ATTEMPTS the task continues without this tool and reports the failure."""
    spec = state.current_spec or {}
    if state.test_summary == "no code":
        reason = f"code generation failed ({state.test_log[:200]})"
    elif state.debug_error:
        reason = f"debugger LLM unavailable after {state.attempts} attempt(s): {state.test_summary}"
    else:
        reason = f"tests still failing after {state.attempts} fix attempt(s): {state.test_summary}"
    emit("tool_failed", "debug", f"giving up on '{spec.get('name')}': {reason}", {"log": state.test_log[-1500:]})
    return {"failed_tools": state.failed_tools + [{"name": spec.get("name"), "reason": reason}],
            "current_spec": None, "debug_error": False}
