"""Tester: static safety check, then pytest in the sandbox."""
from __future__ import annotations

from agent.events import emit
from agent.state import AgentState
from library.store import get_library
from sandbox.runner import run_tests
from sandbox.safety import check_code


def run(state: AgentState) -> dict:
    spec = state.current_spec or {}
    name = spec.get("name", "tool")
    if not state.code.strip():
        return {"tests_passed": False, "test_summary": "no code", "test_log": state.test_log or "no code generated"}

    uses = set(spec.get("uses_tools", []))
    expected_params = set((spec.get("inputs") or {}).keys()) if spec.get("inputs") else None
    code_check = check_code(state.code, function_name=name, extra_modules=uses, expected_params=expected_params)
    test_check = check_code(state.tests, for_tests=True, extra_modules=uses, run_linters=False, require_tests=True)
    if not code_check.ok or not test_check.ok:
        report = "\n".join(filter(None, [
            "CODE:\n" + code_check.report() if not code_check.ok else "",
            "TESTS:\n" + test_check.report() if not test_check.ok else ""]))
        all_issues = code_check.issues + test_check.issues
        only_syntax = all("SyntaxError" in i for i in all_issues)
        msg = (f"static check rejected '{name}': syntax error, nothing was run" if only_syntax
               else f"static safety check blocked '{name}' before execution")
        emit("safety_block" if not only_syntax else "tests_failed", "test", msg,
             {"report": report})
        return {"tests_passed": False, "test_log": report, "test_summary": "blocked by safety check",
                "safety_blocks": state.safety_blocks + int(any("SyntaxError" not in i for i in all_issues))}

    modules = get_library().modules_for(sorted(uses))
    result = run_tests(state.code, state.tests, modules=modules)
    log = result.log
    if code_check.warnings:
        log += "\n\nLint warnings:\n" + "\n".join(code_check.warnings)
    update = {"tests_passed": result.passed, "test_log": log, "test_summary": result.summary}
    if result.passed:
        emit("tests_passed", "test", f"'{name}' passed its tests ({result.summary}) in the {result.backend} "
                                     f"sandbox, {result.seconds}s", {"log": log[-1500:]})
        if state.attempts == 0:
            update["first_try_passes"] = state.first_try_passes + 1
    else:
        emit("tests_failed", "test", f"'{name}' failed: {result.summary} (attempt {state.attempts + 1})",
             {"log": log[-2500:]})
    return update
