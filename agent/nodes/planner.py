"""Planner: searches the tool library, then splits the task into use_tool / build_tool steps."""
from __future__ import annotations

import re

from agent.events import emit
from agent.nodes.common import describe_tools, render
from agent.state import AgentState, Plan, ToolSpec
from library.store import get_library
from llm.client import LLMError, get_client

_STEP_REF = re.compile(r"^\$step(\d+)(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")


def _bad_step_refs(val, current_id: int) -> list[str]:
    bad: list[str] = []
    if isinstance(val, str):
        m = _STEP_REF.match(val)
        if m:
            sid = int(m.group(1))
            if sid < 1 or sid >= current_id:
                bad.append(f"step {current_id} references invalid/future step {val!r}")
    elif isinstance(val, list):
        for item in val:
            bad.extend(_bad_step_refs(item, current_id))
    elif isinstance(val, dict):
        for item in val.values():
            bad.extend(_bad_step_refs(item, current_id))
    return bad


def run(state: AgentState) -> dict:
    lib = get_library()
    retrieved = lib.search(state.task)
    emit("node", "plan", f"library search found {len(retrieved)} candidate tool(s)",
         {"tools": [{"name": t["name"], "distance": t.get("distance")} for t in retrieved]})

    prompt = render("planner", task=state.task, files=", ".join(state.files) or "(none)",
                    retrieved_tools=describe_tools(retrieved))
    try:
        plan = get_client().complete_json("planner", prompt, Plan, temperature=0)
    except LLMError as e:
        emit("error", "plan", f"planner failed: {e}")
        return {"retrieved_tools": retrieved, "plan": [], "reasoning": f"Planner failed: {e}", "pending_specs": [],
                "errors": state.errors + [f"planner: {e}"]}

    steps, specs, seen_specs = [], [], set()
    known = {t["name"] for t in retrieved}
    errors = list(state.errors)
    for i, step in enumerate(plan.steps, start=1):
        s = step.model_dump()
        s["id"] = i
        errors.extend(_bad_step_refs(s.get("inputs", {}), i))
        name = s["tool"]
        if s["action"] == "build_tool":
            if lib.has_active(name):
                # Already in the library (maybe not in the top-k): reuse instead of rebuilding.
                s["action"], s["reused_instead_of_build"] = "use_tool", True
            elif name not in seen_specs:
                seen_specs.add(name)
                spec = dict(s["spec"])
                spec["uses_tools"] = [t for t in spec.get("uses_tools", []) if lib.has_active(t)]
                specs.append(spec)
        elif name not in known and not lib.has_active(name) and name not in seen_specs:
            # Planner referenced a tool that does not exist: order it built from what we know.
            seen_specs.add(name)
            # Keep it generic: the task text must not leak into a reusable tool's spec.
            args = ", ".join(f"{k}={v!r}" for k, v in s["inputs"].items() if not str(v).startswith("$step"))
            spec = ToolSpec(name=name, purpose=f"A reusable '{name.replace('_', ' ')}' function. Do only this one "
                                               f"job.", inputs={k: "any (see example)" for k in s["inputs"]},
                            example=f"{name}({args})").model_dump()
            s["action"], s["spec"] = "build_tool", spec
            specs.append(spec)
        steps.append(s)

    emit("plan", "plan", plan.reasoning or f"{len(steps)} step(s)",
         {"steps": [{"id": s["id"], "action": s["action"], "tool": s["tool"], "inputs": s["inputs"]} for s in steps],
          "new_tools": [sp["name"] for sp in specs]})
    return {"retrieved_tools": retrieved, "plan": steps, "reasoning": plan.reasoning, "pending_specs": specs,
            "errors": errors}
