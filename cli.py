"""ToolSmith command line.

    python cli.py run "Convert prices_inr.csv to USD at 83 INR/USD and plot a bar chart" -f data/prices_inr.csv
    python cli.py demo          # the blueprint's build -> save -> reuse scenario
    python cli.py tools         # list the tool library
    python cli.py show csv_reader
    python cli.py stats
    python cli.py providers     # which LLM providers each agent will try, in order
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import config

COLORS = {"plan": "36", "tests_passed": "32", "tool_saved": "32;1", "tests_failed": "33", "debug": "33",
          "safety_block": "31;1", "tool_failed": "31", "error": "31", "answer": "1", "step": "35", "llm_call": "90",
          "llm_failover": "33", "sandbox": "90", "node": "34", "critic": "36", "code": "90", "parse_retry": "33"}


def printer(verbose: bool):
    t0 = time.time()

    def show(e: dict) -> None:
        if e["type"] in {"llm_call", "code"} and not verbose:
            return
        if e["type"] == "answer":
            return
        color = COLORS.get(e["type"], "0")
        msg = e["message"].replace("\n", " ")
        print(f"\033[90m{time.time() - t0:6.1f}s\033[0m \033[{color}m[{e['node']:>7}] {msg[:220]}\033[0m", flush=True)

    return show


def cmd_run(args) -> dict:
    from agent.graph import run_task

    print(f"\n\033[1m> {args.task}\033[0m")
    out = run_task(args.task, args.file, use_critic=not args.no_critic, listener=printer(args.verbose))
    print("\n\033[1mAnswer:\033[0m\n" + out["answer"])
    if out["outputs"]:
        print("\nOutput files:\n  " + "\n  ".join(out["outputs"]))
    print(f"\n\033[90m{out['duration']}s | built {out['tools_built'] or '-'} | reused {out['tools_reused'] or '-'} | "
          f"failed {[f['name'] for f in out['tools_failed']] or '-'} | {out['llm_calls']} LLM calls | "
          f"run id {out['id']}\033[0m")
    return out


def cmd_demo(args) -> None:
    data = config.DATA_DIR
    tasks = [
        ("Convert the prices in prices_inr.csv from INR to USD (1 USD = 83 INR) and plot a bar chart of the "
         "USD prices.", [data / "prices_inr.csv"]),
        ("Plot a bar chart of the EUR prices for prices_inr_2.csv (1 EUR = 90 INR).", [data / "prices_inr_2.csv"]),
    ]
    runs = []
    for task, files in tasks:
        args.task, args.file = task, files
        runs.append(cmd_run(args))
    a, b = runs
    print(f"\n\033[1mDemo:\033[0m task 1: {a['duration']}s, built {len(a['tools_built'])} tool(s), "
          f"{'ok' if a['success'] else 'FAILED'}  ->  task 2: {b['duration']}s, reused {len(b['tools_reused'])}, "
          f"built {len(b['tools_built'])}, {'ok' if b['success'] else 'FAILED'}")
    cmd_stats(args)


def cmd_tools(args) -> None:
    from library.store import get_library

    tools = get_library().list_tools(include_old=args.all)
    if not tools:
        print("The library is empty. Run a task first.")
    for t in tools:
        rate = "-" if t["success_rate"] is None else f"{t['success_rate']:.0%}"
        print(f"{t['name']:<28} v{t['version']}  {t['status']:<13} used {t['usage_count']:>3}x  ok {rate:>4}  "
              f"{t['signature']}\n{'':<30}{t['description']}")


def cmd_show(args) -> None:
    from library.store import get_library

    lib = get_library()
    info = lib.get(args.name, args.version)
    if not info:
        sys.exit(f"no tool named {args.name}")
    print(json.dumps({k: v for k, v in info.items() if k != "path"}, indent=2, default=str))
    print("\n# tool.py\n" + lib.code(args.name, args.version))
    print("# test_tool.py\n" + lib.tests(args.name, args.version))


def cmd_stats(args) -> None:
    from library.store import get_library

    print(json.dumps(get_library().stats(), indent=2))


def cmd_providers(args) -> None:
    from llm.client import get_client

    for role, chain in get_client().describe().items():
        print(f"{role:<12} {' -> '.join(chain) or '(none configured)'}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="toolsmith", description="Self-tool-building AI agent")
    p.add_argument("-v", "--verbose", action="store_true", help="also show LLM calls and generated code events")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one task")
    r.add_argument("task")
    r.add_argument("-f", "--file", action="append", default=[], type=Path, help="input file (repeatable)")
    r.add_argument("--no-critic", action="store_true")
    d = sub.add_parser("demo", help="build -> save -> reuse demo")
    d.add_argument("--no-critic", action="store_true")
    t = sub.add_parser("tools", help="list saved tools")
    t.add_argument("--all", action="store_true", help="include superseded versions")
    s = sub.add_parser("show", help="show a tool's code and tests")
    s.add_argument("name")
    s.add_argument("--version", type=int)
    sub.add_parser("stats", help="library and run metrics")
    sub.add_parser("providers", help="LLM failover order per agent")
    args = p.parse_args(argv)
    {"run": cmd_run, "demo": cmd_demo, "tools": cmd_tools, "show": cmd_show, "stats": cmd_stats,
     "providers": cmd_providers}[args.cmd](args)


if __name__ == "__main__":
    if sys.platform == "win32":
        import os

        os.system("")  # enable ANSI colours in the Windows console
        sys.stdout.reconfigure(encoding="utf-8")
    main()
