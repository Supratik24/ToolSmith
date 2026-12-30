"""Run the benchmark for the three setups and draw the learning-curve chart.

    python eval/make_tasks.py                       # once: data + 60 tasks
    python eval/run_eval.py --setups all            # baseline, no_critic, full (fresh library each)
    python eval/run_eval.py --setups full --limit 5 # quick smoke run: 5 tasks per round
    python eval/run_eval.py --report-only           # re-draw charts from saved results

Each setup starts from an empty library in eval/results/<setup>/ and keeps it across rounds 1-3,
so later rounds can reuse tools built earlier.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from eval.checkers import check  # noqa: E402

RESULTS = HERE / "results"
SETUPS = ["baseline", "no_critic", "full"]


def load_tasks(rounds: list[int], limit: int | None) -> list[dict]:
    tasks = [json.loads(line) for line in (HERE / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    out = []
    for r in rounds:
        rt = [t for t in tasks if t["round"] == r]
        out += rt[:limit] if limit else rt
    return out


def run_setup(setup: str, tasks: list[dict], fresh: bool) -> None:
    from library import store
    from sandbox import runner

    base = RESULTS / setup
    if fresh and base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    config.RUNS_DIR = base / "runs"
    store.set_library(store.ToolLibrary(base / "library"))
    runner.set_backend(None)
    out_file = base / "results.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(line)["task_id"] for line in out_file.read_text(encoding="utf-8").splitlines() if line}

    for i, t in enumerate(tasks, start=1):
        if t["id"] in done:
            continue
        files = [HERE / "data" / f for f in t["files"]]
        t0 = time.time()
        try:
            if setup == "baseline":
                from eval.baseline import run_baseline

                res = run_baseline(t["task"], files, config.RUNS_DIR)
            else:
                from agent.graph import run_task

                res = run_task(t["task"], files, use_critic=(setup == "full"), setup=setup)
            passed = check(t["check"], res)
        except Exception as e:
            res = {"duration": round(time.time() - t0, 2), "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-2000:]}
            passed = False
        row = {"task_id": t["id"], "round": t["round"], "theme": t["theme"], "setup": setup, "passed": passed,
               "duration": res.get("duration"), "llm_calls": res.get("llm_calls", 0),
               "tools_built": res.get("tools_built", []), "tools_reused": res.get("tools_reused", []),
               "tools_failed": [f["name"] for f in res.get("tools_failed", [])],
               "steps": res.get("steps", 0), "reused_steps": res.get("reused_steps", 0),
               "debug_attempts": res.get("debug_attempts", 0), "safety_blocks": res.get("safety_blocks", 0),
               "first_try_passes": res.get("first_try_passes", 0), "tools_attempted": res.get("tools_attempted", 0),
               "answer": (res.get("answer") or res.get("error", ""))[:600]}
        with out_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{setup}] {i}/{len(tasks)} {t['id']} {'PASS' if passed else 'FAIL'} {row['duration']}s "
              f"built={row['tools_built']} reused={row['tools_reused']}", flush=True)


def report() -> dict:
    rows = []
    for setup in SETUPS:
        f = RESULTS / setup / "results.jsonl"
        if not f.exists():
            continue
        data = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line]
        library_size = 0
        for r in sorted({d["round"] for d in data}):
            d = [x for x in data if x["round"] == r]
            n = len(d)
            library_size += sum(len(x["tools_built"]) for x in d)
            steps = sum(x["steps"] for x in d)
            attempted = sum(x["tools_attempted"] for x in d)
            built = [x for x in d if x["tools_built"]]
            rows.append({
                "setup": setup, "round": r, "tasks": n,
                "success_rate": round(sum(x["passed"] for x in d) / n, 3),
                "avg_seconds": round(sum(x["duration"] or 0 for x in d) / n, 1),
                "llm_calls_per_task": round(sum(x["llm_calls"] for x in d) / n, 2),
                "tool_reuse_rate": round(sum(x["reused_steps"] for x in d) / steps, 3) if steps else 0.0,
                "first_try_pass_rate": round(sum(x["first_try_passes"] for x in d) / attempted, 3) if attempted else None,
                "avg_debug_iterations": round(sum(x["debug_attempts"] for x in built) / max(1, sum(
                    len(x["tools_built"]) for x in built)), 2),
                "library_size": library_size if setup != "baseline" else 0,
                "safety_blocks": sum(x["safety_blocks"] for x in d),
            })
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if rows:
        _plot(rows)
        _markdown(rows)
    return summary


def _plot(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"baseline": "#8a8a85", "no_critic": "#d08c2b", "full": "#2f6fde"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for setup in SETUPS:
        d = [r for r in rows if r["setup"] == setup]
        if not d:
            continue
        x = [r["round"] for r in d]
        axes[0].plot(x, [100 * r["success_rate"] for r in d], marker="o", color=colors[setup], label=setup)
        axes[1].plot(x, [r["avg_seconds"] for r in d], marker="o", color=colors[setup], label=setup)
    axes[0].set(title="Task success rate", xlabel="Round", ylabel="% of tasks passed", ylim=(0, 105))
    axes[1].set(title="Average time per task", xlabel="Round", ylabel="seconds")
    for ax in axes:
        ax.set_xticks([1, 2, 3])
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curve.png", dpi=150)
    plt.close(fig)


def _markdown(rows: list[dict]) -> None:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in rows]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--setups", default="all", help="comma list of baseline,no_critic,full or 'all'")
    p.add_argument("--rounds", default="1,2,3")
    p.add_argument("--limit", type=int, help="only the first N tasks of each round (smoke test)")
    p.add_argument("--resume", action="store_true", help="keep existing results and library, skip finished tasks")
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if not a.report_only:
        if not (HERE / "tasks.jsonl").exists():
            sys.exit("eval/tasks.jsonl missing: run python eval/make_tasks.py first")
        setups = SETUPS if a.setups == "all" else [s.strip() for s in a.setups.split(",")]
        tasks = load_tasks([int(r) for r in a.rounds.split(",")], a.limit)
        for s in setups:
            run_setup(s, tasks, fresh=not a.resume)
    s = report()
    for r in s["rows"]:
        print(r)
    print(f"\nwrote {RESULTS / 'summary.json'}, summary.md and learning_curve.png")


if __name__ == "__main__":
    main()
