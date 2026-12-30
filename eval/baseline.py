"""Baseline setup: the LLM writes and runs one-off code for each task, with no tool library."""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import config
from agent.nodes.common import render, strip_fences
from agent.state import ScriptReply
from llm.client import LLMError, get_client, python_blocks, start_stats
from sandbox.runner import execute
from sandbox.safety import check_code


def run_baseline(task: str, files: list[Path], runs_dir: Path, attempts: int = 3) -> dict:
    stats = start_stats()
    t0 = time.time()
    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    file_map = {Path(f).name: Path(f) for f in files}
    previous, answer, outputs, ok, blocks = "", "", [], False, 0
    for attempt in range(1, attempts + 1):
        prompt = render("baseline", task=task, files=", ".join(file_map) or "(none)",
                        allowed_packages=", ".join(config.ALLOWED_PACKAGES), previous_error=previous)
        try:
            reply = get_client().complete_json(
                "baseline", prompt, ScriptReply, temperature=0.2,
                salvage=lambda t: {"code": python_blocks(t)[0]} if python_blocks(t) else None)
        except LLMError as e:
            answer = f"LLM error: {e}"
            break
        code = strip_fences(reply.code)
        safety = check_code(code, run_linters=False)
        if not safety.ok:
            blocks += 1
            previous = f"\nYour previous script was rejected:\n{safety.report()}\nFix it."
            continue
        res = execute({"script.py": code, **file_map}, ["python", "script.py"], collect="outputs",
                      collect_to=runs_dir / run_id / "outputs")
        outputs = [str(p) for p in res.outputs]
        if res.passed:
            ok, answer = True, res.log.strip()[-3000:]
            break
        previous = f"\nYour previous script failed (attempt {attempt}):\n{res.log[-2000:]}\nFix it."
        answer = res.log[-1500:]
    return {"id": run_id, "task": task, "setup": "baseline", "duration": round(time.time() - t0, 2),
            "success": int(ok), "answer": answer, "step_results": [], "outputs": outputs, "tools_built": [],
            "tools_reused": [], "tools_failed": [], "llm_calls": stats.calls, "debug_attempts": max(0, attempt - 1),
            "safety_blocks": blocks, "first_try_passes": int(ok and attempt == 1), "tools_attempted": 1,
            "steps": 1, "reused_steps": 0}
