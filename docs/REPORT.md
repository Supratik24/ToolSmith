# ToolSmith: a self-tool-building LLM agent — project report (draft)

> Fill the bracketed numbers from `eval/results/summary.md` after running `python eval/run_eval.py`.

## Abstract
Tool-using LLM agents normally depend on a fixed, hand-written tool list and fail when a task needs a tool
that is not on it. ToolSmith writes the missing tool itself, writes unit tests for it from the same spec
(without seeing the code), runs both in a locked-down sandbox, repairs failures, and saves only tools that
pass their tests and a Critic review. Saved tools are retrieved by embedding search and reused. On a
60-task benchmark, tool reuse raised task success from [X]% (round 1) to [Y]% (round 3) and cut average
time per task by [Z]%, compared with a no-library baseline at [B]%.

## 1. Problem and motivation
* Fixed tool lists → failures or hallucinated answers on uncovered tasks.
* One-off code generation (the baseline) re-solves the same sub-problems every time and is never tested.
* Inspiration: Voyager's ever-growing skill library.

## 2. System design
* Architecture diagram: see the Mermaid chart in `README.md` (export it with draw.io/Excalidraw for print).
* LangGraph state machine: `plan → (build → test → debug ≤3 → review)* → execute`.
* Agents and JSON contracts: `agent/prompts/*.txt`, schemas in `agent/state.py` (Pydantic, one retry).
* Model routing and failover: `llm/client.py` (Gemini → Groq → OpenRouter → Ollama).
* Tool library: ChromaDB (cosine distance, cut-off 0.6) + SQLite (usage, success rate, versions).
* Tool lifecycle and versioning: a tool failing ≥2 of its last 4 calls is flagged and rebuilt as v2.

## 3. Safety
Three layers: (1) AST check — banned modules, calls and dunder access, plus bandit HIGH findings;
(2) Docker sandbox — no network, 256 MB, 0.5 CPU, read-only root, no capabilities, non-root, timeout;
(3) Critic — rejects tools scoring < 3 on safety. Report the number of blocks from the benchmark: [N].

## 4. Evaluation
Setups: baseline (one-off script), ToolSmith without Critic, full ToolSmith. 3 rounds × 20 tasks;
themes CSV, text, finance, dates, plotting; automatic checkers (`eval/checkers.py`).

| Metric | Baseline | No Critic | Full |
|---|---|---|---|
| Success, round 1 → 3 | [ ] | [ ] | [ ] |
| Avg seconds per task, round 1 → 3 | [ ] | [ ] | [ ] |
| LLM calls per task | [ ] | [ ] | [ ] |
| Tool reuse rate (round 3) | – | [ ] | [ ] |
| First-try tool pass rate | – | [ ] | [ ] |
| Avg debug iterations | – | [ ] | [ ] |
| Library size after round 3 | – | [ ] | [ ] |
| Safety blocks | [ ] | [ ] | [ ] |

Main figure: `eval/results/learning_curve.png`.

## 5. Discussion
* Where reuse helped most (themes with stable sub-tasks: CSV, dates).
* Failure analysis: retrieval misses (distance threshold), wrong tests, planner wiring errors.
* Effect of the Critic: fewer but more general tools vs. extra LLM calls.
* Small local models (3B): lower first-try pass rate, more debug iterations — quantify if measured.

## 6. Limitations and future scope
Local fallback sandbox is weaker than Docker; exchange rates etc. must be given as inputs (no network);
future: composition of higher-level tools, shared multi-user library with ratings, MCP export
(`mcp_server.py`), fine-tuning a small coder model on the agent's own successful tools.

## Resume line
"Built ToolSmith, a self-improving LLM agent that writes, tests and reuses its own Python tools in a Docker
sandbox; tool reuse raised task success from [X]% to [Y]% and cut average time per task by [Z]% over 60
benchmark tasks."
