"""LangGraph state machine: plan -> (build -> test -> debug* -> review)* -> execute."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Callable

from langgraph.graph import END, StateGraph

import config
from agent import events
from agent.nodes import builder, critic, debugger, executor, planner, tester
from agent.state import AgentState
from library.store import get_library
from llm.client import start_stats


def _after_test(s: AgentState) -> str:
    if s.tests_passed:
        return "review"
    return "debug" if s.attempts < config.MAX_DEBUG_ATTEMPTS else "give_up"


def _after_debug(s: AgentState) -> str:
    return "give_up" if s.debug_error else "test"


def _next_tool_or_execute(s: AgentState) -> str:
    return "build" if s.pending_specs else "execute"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", planner.run)        # retrieves tools, makes plan
    g.add_node("build", builder.run)       # writes code + tests
    g.add_node("test", tester.run)         # safety check + pytest in sandbox
    g.add_node("debug", debugger.run)      # fixes code or test
    g.add_node("give_up", debugger.give_up)  # 3 failed fixes: continue without this tool
    g.add_node("review", critic.run)       # save or reject
    g.add_node("execute", executor.run)    # runs plan, writes answer

    g.set_entry_point("plan")
    g.add_conditional_edges("plan", _next_tool_or_execute, {"build": "build", "execute": "execute"})
    g.add_edge("build", "test")
    g.add_conditional_edges("test", _after_test, {"review": "review", "debug": "debug", "give_up": "give_up"})
    g.add_conditional_edges("debug", _after_debug, {"test": "test", "give_up": "give_up"})
    g.add_conditional_edges("give_up", _next_tool_or_execute, {"build": "build", "execute": "execute"})
    g.add_conditional_edges("review", _next_tool_or_execute, {"build": "build", "execute": "execute"})
    g.add_edge("execute", END)
    return g.compile()


app = build_graph()


def run_task(task: str, files: list[str | Path] | None = None, *, use_critic: bool | None = None,
             listener: Callable[[dict], None] | None = None, setup: str = "full") -> dict:
    """Run one task end to end and return a summary (answer, steps, tools built/reused, metrics)."""
    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    run_dir = config.RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    file_paths = {}
    for f in files or []:
        p = Path(f).resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        file_paths[p.name] = str(p)

    events.reset()
    events.set_trace_file(run_dir / "trace.jsonl")
    if listener:
        events.subscribe(listener)
    stats = start_stats()
    started = time.time()
    events.emit("run_start", "run", task, {"run_id": run_id, "files": list(file_paths)})

    state = AgentState(task=task, run_id=run_id, setup=setup, files=list(file_paths), file_paths=file_paths,
                       use_critic=config.ENABLE_CRITIC if use_critic is None else use_critic)
    final = AgentState(**app.invoke(state, {"recursion_limit": 250}))
    duration = round(time.time() - started, 2)

    steps = final.step_results
    # Success = at least one planned step ran, all succeeded, no tools failed, and an answer was written.
    success = (bool(steps) and not final.failed_tools and not final.errors
               and all(r.get("ok") for r in steps) and bool(final.answer))
    reused = sorted({r["tool"] for r in steps if r.get("ok") and r["tool"] not in final.built_tools})
    summary = {
        "id": run_id, "task": task, "setup": setup, "started": started, "duration": duration, "success": int(success),
        "answer": final.answer, "plan": final.plan, "reasoning": final.reasoning, "step_results": steps,
        "outputs": final.outputs, "tools_built": final.built_tools, "tools_reused": reused,
        "tools_failed": final.failed_tools, "errors": final.errors, "llm_calls": stats.calls, "llm_by_role": stats.by_role,
        "tokens": stats.prompt_tokens + stats.completion_tokens, "debug_attempts": final.debug_attempts,
        "safety_blocks": final.safety_blocks, "first_try_passes": final.first_try_passes,
        "tools_attempted": final.tools_attempted, "steps": len(steps),
        "reused_steps": sum(1 for r in steps if r.get("ok") and r["tool"] not in final.built_tools),
    }
    get_library().record_run(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    events.emit("run_end", "run", f"done in {duration}s - built {len(final.built_tools)}, reused {len(reused)}, "
                                  f"{stats.calls} LLM calls", {k: summary[k] for k in ("duration", "success")})
    events.reset()
    return summary
