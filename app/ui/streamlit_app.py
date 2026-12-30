"""Streamlit UI: chat with live agent trace, tool library browser, and metrics dashboard.

    streamlit run app/ui/streamlit_app.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from agent.graph import run_task  # noqa: E402
from library.store import get_library  # noqa: E402
from llm.client import get_client  # noqa: E402

st.set_page_config(page_title="ToolSmith", page_icon="🛠️", layout="wide")
UPLOADS = config.RUNS_DIR / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
ICONS = {"plan": "🧭", "node": "•", "code": "📝", "tests_passed": "✅", "tests_failed": "❌", "debug": "🔧",
         "safety_block": "🛡️", "tool_saved": "💾", "tool_failed": "⚠️", "critic": "🧐", "step": "▶️",
         "llm_failover": "🔀", "sandbox": "📦", "error": "⛔", "parse_retry": "↩️", "run_start": "🚀", "run_end": "🏁"}
EXAMPLES = [
    "Convert the prices in prices_inr.csv from INR to USD (1 USD = 83 INR) and plot a bar chart of the USD prices.",
    "Plot a bar chart of the EUR prices for prices_inr_2.csv (1 EUR = 90 INR).",
    "What is the EMI for a loan of 500000 at 9% annual interest for 60 months?",
    "How many days are there between 2026-01-15 and 2026-12-25?",
]


@st.cache_resource
def lib():
    return get_library()


def available_files() -> dict[str, Path]:
    out = {}
    for base in (config.DATA_DIR, UPLOADS):
        if base.exists():
            out.update({p.name: p for p in sorted(base.iterdir()) if p.is_file()})
    return out


st.title("🛠️ ToolSmith")
st.caption("An AI agent that writes, tests and saves its own Python tools, then reuses them.")
chat_tab, lib_tab, dash_tab = st.tabs(["Agent", "Tool library", "Dashboard"])

# ------------------------------------------------------------------ agent
with chat_tab:
    left, right = st.columns([3, 2])
    with left:
        example = st.selectbox("Example tasks", ["(write your own)"] + EXAMPLES)
        task = st.text_area("Task", value="" if example.startswith("(") else example, height=90)
        up = st.file_uploader("Upload an input file (CSV, TXT, JSON)", type=["csv", "txt", "json", "tsv"])
        if up is not None:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", up.name)
            (UPLOADS / safe).write_bytes(up.getvalue())
        files = available_files()
        default = [n for n in files if n in task]
        chosen = st.multiselect("Files the agent may use", list(files), default=default)
        use_critic = st.toggle("Critic review before saving", value=config.ENABLE_CRITIC)
        go = st.button("Run", type="primary", disabled=not task.strip())
    with right:
        st.markdown("**LLM failover order**")
        st.code("\n".join(f"{r:<11} {' → '.join(c) or '(none)'}" for r, c in get_client().describe().items()),
                language=None)

    if go:
        t0 = time.time()
        status = st.status("Planning…", expanded=True)

        def on_event(e: dict) -> None:
            if e["type"] in {"llm_call", "answer"}:
                return
            if e["type"] == "code":
                with status.expander(f"📝 code for {e['data'].get('name')}"):
                    st.code(e["data"].get("code", ""), language="python")
                    st.code(e["data"].get("tests", ""), language="python")
                return
            status.write(f"`{time.time() - t0:5.1f}s` {ICONS.get(e['type'], '•')} **{e['node']}** {e['message']}")
            status.update(label=f"{e['node']}: {e['message'][:90]}")

        try:
            result = run_task(task, [files[n] for n in chosen], use_critic=use_critic, listener=on_event)
        except Exception as ex:  # surface errors in the UI rather than a blank page
            status.update(label="Failed", state="error")
            st.exception(ex)
            st.stop()
        status.update(label=f"Done in {result['duration']}s", state="complete" if result["success"] else "error",
                      expanded=False)
        st.session_state["last"] = result

    result = st.session_state.get("last")
    if result:
        st.subheader("Answer")
        st.markdown(result["answer"])
        for o in result["outputs"]:
            if o.lower().endswith((".png", ".jpg", ".jpeg")):
                st.image(o, caption=Path(o).name)
        c = st.columns(5)
        c[0].metric("Time", f"{result['duration']}s")
        c[1].metric("Tools built", len(result["tools_built"]))
        c[2].metric("Tools reused", len(result["tools_reused"]))
        c[3].metric("Debug attempts", result["debug_attempts"])
        c[4].metric("LLM calls", result["llm_calls"])
        if result["tools_failed"]:
            st.warning("Not built: " + "; ".join(f"{f['name']} ({f['reason']})" for f in result["tools_failed"]))
        with st.expander("Plan and step results"):
            st.write(result["reasoning"])
            st.json({"plan": result["plan"], "results": result["step_results"]})

# ------------------------------------------------------------------ library
with lib_tab:
    tools = lib().list_tools(include_old=st.toggle("Show superseded versions", value=False))
    if not tools:
        st.info("The library is empty. Run a task and ToolSmith will build its first tools.")
    else:
        df = pd.DataFrame([{"tool": t["name"], "version": t["version"], "status": t["status"],
                            "used": t["usage_count"], "success": t["success_rate"], "debug fixes": t["build_attempts"],
                            "build s": t["build_seconds"], "description": t["description"]} for t in tools])
        st.dataframe(df, hide_index=True, use_container_width=True)
        names = sorted({t["name"] for t in tools})
        pick = st.selectbox("Inspect tool", names)
        info = lib().get(pick)
        st.markdown(f"`{info['signature']}` · v{info['version']} · tags: {', '.join(info['tags']) or '-'} · "
                    f"critic: {info['scores'] or '-'} · tests: {info['test_summary']}")
        a, b = st.columns(2)
        a.code(lib().code(pick), language="python")
        b.code(lib().tests(pick), language="python")

# ------------------------------------------------------------------ dashboard
with dash_tab:
    s = lib().stats()
    c = st.columns(4)
    c[0].metric("Tools created", s["tools_created"])
    c[1].metric("Tests passed (saved versions)", s["tests_passed"])
    c[2].metric("Reuse count", s["reuse_count"])
    c[3].metric("Time saved by reuse", f"{s['time_saved_seconds']}s")
    c = st.columns(4)
    c[0].metric("Runs", s["runs"])
    c[1].metric("Run success rate", "-" if s["run_success_rate"] is None else f"{s['run_success_rate']:.0%}")
    c[2].metric("First-try tool pass rate", "-" if s["first_try_pass_rate"] is None else f"{s['first_try_pass_rate']:.0%}")
    c[3].metric("Safety blocks", s["safety_blocks"])

    runs = lib().runs(500)
    if runs:
        rdf = pd.DataFrame(runs).sort_values("started")
        rdf["run"] = range(1, len(rdf) + 1)
        rdf["library size"] = rdf["tools_built"].apply(len).cumsum()
        st.markdown("**Time per task and library growth across runs**")
        st.line_chart(rdf.set_index("run")[["duration", "library size"]])
        st.dataframe(rdf[["run", "task", "duration", "success", "llm_calls", "debug_attempts"]].iloc[::-1],
                     hide_index=True, use_container_width=True)

    summary = ROOT / "eval" / "results" / "summary.json"
    chart = ROOT / "eval" / "results" / "learning_curve.png"
    if summary.exists():
        st.markdown("**Benchmark (eval/run_eval.py)**")
        if chart.exists():
            st.image(str(chart))
        st.dataframe(pd.DataFrame(json.loads(summary.read_text())["rows"]), hide_index=True)
