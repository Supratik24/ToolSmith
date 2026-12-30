# ToolSmith — a self-tool-building AI agent

ToolSmith writes, tests and saves its own Python tools when it meets a task it cannot do, then finds and
reuses them later, so it gets more capable every time it is used. Inspired by Voyager's skill library.

**No tool is saved without passing its own tests** in a sandbox, and a Critic must approve it.

```mermaid
flowchart LR
  UI[User + UI<br>Streamlit / FastAPI] --> P[Planner<br>splits task into steps]
  P <-- search --> L[(Tool library<br>ChromaDB + SQLite)]
  P -- all tools exist --> X[Executor<br>runs saved tools, answers]
  P -- new tool needed --> B[Builder + Test Writer<br>code and pytest, from the same spec]
  B --> S[Sandbox<br>AST check, then pytest<br>no network, 256 MB]
  S -- fail --> D[Debugger<br>fixes code or test, 3 tries]
  D -- fix --> S
  S -- tests pass --> C[Critic<br>scores, then saves]
  C -- save --> L
  C --> X
  X -- answer --> UI
```

All agents call one OpenAI-compatible client with failover: Gemini → Groq → OpenRouter → Ollama
(optionally Claude first as the paid upgrade).

## Quick start (Windows, 8 GB RAM)

```powershell
python -m pip install -r requirements.txt
```

```powershell
copy .env.example .env
```

Put at least one key in `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`) or keep Ollama running
locally (`ollama pull qwen2.5-coder:3b`). Then:

```powershell
python cli.py demo
```

The demo runs the blueprint scenario: task 1 converts `data/prices_inr.csv` to USD and plots a bar chart
(builds `csv_reader`, `currency_convert`, `bar_chart_plotter`), task 2 plots the EUR version of another
CSV by reusing those tools.

| Command | What it does |
|---|---|
| `python cli.py run "task" -f data/file.csv` | run one task (`--no-critic`, `-v` for LLM calls/code) |
| `python cli.py tools` / `show <name>` / `stats` | browse the library and metrics |
| `python cli.py providers` | LLM failover order per agent |
| `streamlit run app/ui/streamlit_app.py` | UI: live trace, tool library, dashboard |
| `uvicorn app.main:api --port 8000` | REST + WebSocket API, plus a small web UI at `/` |
| `python -m pytest tests` | offline test suite (scripted fake LLM, no keys needed) |
| `python eval/make_tasks.py` then `python eval/run_eval.py` | benchmark: 60 tasks × 3 setups |
| `python mcp_server.py` | export the library as an MCP server (`pip install mcp`) |

## Sandbox

`SANDBOX_MODE=auto` uses Docker when the daemon is running, otherwise a local subprocess.

* **Docker** (`sandbox/Dockerfile`, built automatically on first use): no network, 256 MB RAM (no swap),
  0.5 CPU, 64 PIDs, read-only root filesystem, all capabilities dropped, non-root user, timeout.
* **Local fallback**: separate Python process in a temp folder with a timeout (memory and CPU rlimits on
  Linux). Weaker isolation — fine for development, use Docker for anything else.
* Before anything runs, `sandbox/safety.py` uses `ast` to block `subprocess`, `socket`, `os.system`,
  `eval`/`exec`, `__import__`, dunder tricks, file deletion and network modules; `bandit` blocks
  high-severity findings and `ruff` lint warnings are passed to the Debugger.

On Windows, cap Docker's memory: copy `sandbox/wslconfig.example` to `%UserProfile%\.wslconfig` and run
`wsl --shutdown`. Don't run Ollama and Docker at full load together on 8 GB.

## Project layout

```
agent/        graph.py (LangGraph), state.py (state + Pydantic reply schemas), events.py (live trace)
  nodes/      planner, builder (+test writer), tester, debugger, critic, executor
  prompts/    one .txt per agent prompt
llm/client.py OpenAI-compatible client, per-role provider chains, 429 failover, JSON validation + 1 retry
sandbox/      Dockerfile, runner.py (Docker / local backends), safety.py (AST + bandit + ruff)
library/      store.py (ChromaDB + SQLite), tools/<name>/v<k>/{tool.py,test_tool.py,meta.json}
app/          main.py (FastAPI), ui/streamlit_app.py, ui/web/index.html
eval/         make_tasks.py, tasks.jsonl, data/, checkers.py, baseline.py, run_eval.py
tests/        offline tests for safety, sandbox, library, and the full graph
```

## How it works

1. **Planner** retrieves the top-5 tools by embedding distance (cut-off `SEARCH_MAX_DISTANCE=0.6`) and
   returns JSON steps: `use_tool` or `build_tool` with a spec (name, purpose, inputs, output, example).
   Each step also gets its call arguments; `"$step1"` passes an earlier step's output.
2. **Builder** and **Test Writer** run in parallel from the same spec; the Test Writer never sees the code.
3. **Tester** runs the safety check, then pytest in the sandbox.
4. **Debugger** reads the pytest output, decides whether the code or the test is wrong, and fixes it —
   at most 3 times, then the task continues without that tool and reports the failure.
5. **Critic** scores correctness, generality, safety and clarity (1–5); saved only if all ≥ 3.
6. Saved as `library/tools/<name>/v1/`; the description is embedded in ChromaDB, metadata in SQLite.
7. **Executor** runs all steps in one sandbox process (so tools can pass DataFrames), records usage, and
   writes the answer from the real outputs. A saved tool that keeps failing is flagged `needs_rebuild`;
   the next task builds `v2` and the old version is kept.

Tools can compose other tools: a spec's `uses_tools` lets the new tool `from csv_reader import csv_reader`,
and the sandbox ships those modules with it.

Temperatures follow the blueprint: 0 for Planner and Critic, 0.2 for Builder and Debugger. Every JSON
reply is validated with Pydantic and retried once on failure.

## Evaluation

`eval/run_eval.py` runs 60 tasks (3 rounds × 20; themes: CSV, text, finance, dates, plots) for three setups
— **baseline** (one-off script per task, no library), **no_critic** and **full** — each from an empty
library. It writes `eval/results/summary.json`, `summary.md` and `learning_curve.png` (success rate and time
per task by round), which the dashboard also shows. Metrics: task success, tool reuse rate, time per task,
LLM calls per task, first-try tool pass rate, debug iterations, library size, safety blocks.

Expected answers are computed by `make_tasks.py`, never by hand. Use `--limit 5` for a quick smoke run and
`--resume` to continue after a rate-limit stop.

## Deployment

* **Docker Compose**: `docker compose --profile build build sandbox`, then `docker compose up`
  (API on :8000, UI on :8501; the app starts sandbox containers through the Docker socket).
* **Hugging Face Spaces**: create a Docker Space and push this repo; the root `Dockerfile` serves Streamlit
  on port 7860. Add your API keys as Space secrets. Spaces have no Docker, so the local sandbox is used.

## Observability

Every agent step is an event: shown live in the UI, streamed on `ws://…/trace`, and written to
`runs/<run_id>/trace.jsonl` with a `summary.json`. For Langfuse, `pip install langfuse` and set
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`; the client then traces every LLM call.
