"""Executor: runs the plan's tools in the sandbox and writes the final answer from their real outputs."""
from __future__ import annotations

import json
from pathlib import Path

import config
from agent.events import emit
from agent.nodes.common import render
from agent.state import AgentState
from library.store import get_library
from llm.client import LLMError, get_client
from sandbox.runner import execute

MARKER = "__TOOLSMITH_RESULTS__"

# Trusted driver (written by us, not the LLM): imports each tool and calls it with the plan's inputs,
# passing earlier outputs via "$stepN" / "$stepN.key" references. Everything runs in one sandbox process
# so tools can hand DataFrames and other rich objects to each other.
DRIVER = r'''
import json, os, sys, traceback, importlib
sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
os.makedirs("outputs", exist_ok=True)
plan = json.load(open("plan.json", encoding="utf-8"))
values, records = {}, []

def preview(v):
    try:
        import pandas as pd
        if isinstance(v, (pd.DataFrame, pd.Series)):
            return v.to_string(max_rows=25, max_cols=12)[:3000]
    except ImportError:
        pass
    if isinstance(v, float):
        return repr(v)
    try:
        s = json.dumps(v, default=str)
    except Exception:
        s = repr(v)
    return s[:3000]

class Missing(Exception):
    pass

def resolve(v):
    if isinstance(v, str) and v.startswith("$step"):
        ref, _, key = v[5:].partition(".")
        sid = int(ref)
        if sid not in values:
            raise Missing(f"step {sid} has no result")
        out = values[sid]
        if key:
            out = out[key] if isinstance(out, dict) else getattr(out, key)
        return out
    if isinstance(v, list):
        return [resolve(x) for x in v]
    if isinstance(v, dict):
        return {k: resolve(x) for k, x in v.items()}
    return v

for step in plan:
    rec = {"id": step["id"], "tool": step["tool"], "ok": False}
    if step.get("unavailable"):
        rec["error"] = step["unavailable"]
        records.append(rec)
        continue
    try:
        kwargs = resolve(step.get("inputs") or {})
        fn = getattr(importlib.import_module(step["tool"]), step["tool"])
        out = fn(**kwargs)
        values[step["id"]] = out
        rec.update(ok=True, type=type(out).__name__, output=preview(out))
    except Missing as e:
        rec["error"] = f"skipped: {e}"
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1200:]
    records.append(rec)

print("''' + MARKER + r'''" + json.dumps(records))
'''


def run_plan(steps: list[dict], unavailable: dict[str, str], file_paths: dict[str, str],
             outputs_dir: Path) -> tuple[list[dict], list[Path], str]:
    lib = get_library()
    names = sorted({s["tool"] for s in steps if s["tool"] not in unavailable})
    modules = lib.modules_for(names)
    plan = []
    for s in steps:
        reason = unavailable.get(s["tool"]) or (None if s["tool"] in modules else "tool not in library")
        plan.append({"id": s["id"], "tool": s["tool"], "inputs": s.get("inputs", {}),
                     **({"unavailable": f"tool '{s['tool']}' unavailable: {reason}"} if reason else {})})
    files: dict = {"driver.py": DRIVER, "plan.json": json.dumps(plan)}
    files.update({f"tools/{n}.py": src for n, src in modules.items()})
    files.update({name: Path(p) for name, p in file_paths.items()})
    result = execute(files, ["python", "driver.py"], collect="outputs", collect_to=outputs_dir)
    records = []
    for line in result.log.splitlines():
        if line.startswith(MARKER):
            records = json.loads(line[len(MARKER):])
    if not records:
        err = "sandbox run crashed: " + result.log[-800:]
        records = [{"id": s["id"], "tool": s["tool"], "ok": False, "error": err} for s in plan]
    return records, result.outputs, result.backend


def run(state: AgentState) -> dict:
    lib = get_library()
    unavailable = {f["name"]: f["reason"] for f in state.failed_tools}
    outputs_dir = config.RUNS_DIR / state.run_id / "outputs"
    records, outputs = [], []
    if state.plan:
        records, out_paths, backend = run_plan(state.plan, unavailable, state.file_paths, outputs_dir)
        outputs = [str(p) for p in out_paths]
        for r in records:
            if not r.get("error", "").startswith(("skipped", "tool '")):
                lib.record_usage(r["tool"], r["ok"], run_id=state.run_id, error=r.get("error", ""))
            reused = r["tool"] not in state.built_tools
            emit("step", "execute", f"step {r['id']} {r['tool']}{' (reused)' if reused and r['ok'] else ''}: "
                                    f"{'ok' if r['ok'] else r.get('error', 'failed')}",
                 {**r, "reused": reused, "backend": backend})

    results_text = "\n".join(
        f"step {r['id']} {r['tool']} -> " + (r.get("output", "") if r["ok"] else f"FAILED: {r.get('error')}")
        for r in records) or "(no tools were needed)"
    prompt = render("executor", task=state.task,
                    plan=json.dumps([{k: s[k] for k in ("id", "action", "tool", "inputs")} for s in state.plan]),
                    results=results_text, outputs=", ".join(Path(o).name for o in outputs) or "(none)")
    errors = list(state.errors)
    if not state.plan and errors:
        answer = "I could not plan this task: " + "; ".join(errors)
    else:
        try:
            answer = get_client().complete("executor", [{"role": "user", "content": prompt}],
                                           temperature=0.3).strip()
        except LLMError as e:
            errors.append(f"answer writer: {e}")
            answer = f"(answer writer unavailable: {e})\n\nRaw tool results:\n{results_text}"
    emit("answer", "execute", answer, {"outputs": outputs})
    return {"step_results": records, "answer": answer, "outputs": outputs, "errors": errors}
