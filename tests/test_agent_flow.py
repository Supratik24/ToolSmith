"""End-to-end LangGraph flow with a scripted fake LLM: build -> test -> debug -> save -> reuse."""
import json

import pytest

from llm import client as llm_client

CSV_READER = '''
import csv

def csv_reader(path: str) -> list:
    """Read a CSV file into a list of dicts. Example: csv_reader("a.csv")."""
    if not path:
        raise ValueError("path is empty")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
'''
CSV_TESTS = '''
import pytest
from tool import csv_reader

def test_reads(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("item,price\\npen,10\\n")
    assert csv_reader(path=str(p)) == [{"item": "pen", "price": "10"}]

def test_empty_path():
    with pytest.raises(ValueError):
        csv_reader(path="")
'''
CONVERT_BUGGY = '''
def currency_convert(rows: list, column: str, rate: float) -> list:
    """Divide a numeric column by rate."""
    return [dict(r, converted=round(float(r[column]) * rate, 2)) for r in rows]
'''
CONVERT_FIXED = '''
def currency_convert(rows: list, column: str, rate: float) -> list:
    """Divide a numeric column by rate and store it in 'converted'. Example: rate=83."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    return [dict(r, converted=round(float(r[column]) / rate, 2)) for r in rows]
'''
CONVERT_TESTS = '''
import pytest
from tool import currency_convert

def test_convert():
    assert currency_convert(rows=[{"p": "166"}], column="p", rate=83)[0]["converted"] == 2.0

def test_bad_rate():
    with pytest.raises(ValueError):
        currency_convert(rows=[], column="p", rate=0)
'''
PLOTTER = '''
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def bar_chart_plotter(rows: list, label_column: str, value_column: str, output_path: str) -> str:
    """Save a bar chart of rows and return its path."""
    if not rows:
        raise ValueError("no rows")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig, ax = plt.subplots()
    ax.bar([r[label_column] for r in rows], [float(r[value_column]) for r in rows])
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
'''
PLOT_TESTS = '''
import os, pytest
from tool import bar_chart_plotter

def test_plot(tmp_path):
    out = bar_chart_plotter(rows=[{"a": "x", "b": 1}], label_column="a", value_column="b",
                            output_path=str(tmp_path / "c.png"))
    assert os.path.getsize(out) > 0

def test_empty(tmp_path):
    with pytest.raises(ValueError):
        bar_chart_plotter(rows=[], label_column="a", value_column="b", output_path=str(tmp_path / "c.png"))
'''

SPECS = {
    "csv_reader": {"name": "csv_reader", "purpose": "Read a CSV file into a list of dicts",
                   "inputs": {"path": "str"}, "output": "list of dict", "example": ""},
    "currency_convert": {"name": "currency_convert", "purpose": "Convert a numeric column by dividing by a rate",
                         "inputs": {"rows": "list", "column": "str", "rate": "float"}, "output": "list",
                         "example": ""},
    "bar_chart_plotter": {"name": "bar_chart_plotter", "purpose": "Plot a bar chart and save it as PNG",
                          "inputs": {"rows": "list", "label_column": "str", "value_column": "str",
                                     "output_path": "str"}, "output": "str path", "example": ""},
}


def steps(build: bool):
    inputs = [{"path": "prices.csv"},
              {"rows": "$step1", "column": "price_inr", "rate": 83},
              {"rows": "$step2", "label_column": "item", "value_column": "converted",
               "output_path": "outputs/usd.png"}]
    out = []
    for i, (name, inp) in enumerate(zip(SPECS, inputs), start=1):
        if build:
            out.append({"id": i, "action": "build_tool", "spec": SPECS[name], "inputs": inp})
        else:
            out.append({"id": i, "action": "use_tool", "tool": name, "inputs": inp})
    return out


class FakeLLM(llm_client.LLMClient):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.debugged = False

    def complete(self, role, messages, temperature=0.0, json_mode=False):
        prompt = messages[-1]["content"]
        self.calls.append(role)
        stats = llm_client.current_stats()
        if stats:
            stats.calls += 1
        if role == "planner":
            first = "(none" in prompt
            return json.dumps({"steps": steps(build=first), "reasoning": "fake plan"})
        if role == "builder":
            for name, code in (("csv_reader", CSV_READER), ("currency_convert", CONVERT_BUGGY),
                               ("bar_chart_plotter", PLOTTER)):
                if f'"name": "{name}"' in prompt:
                    # Fenced, non-JSON reply on purpose: exercises the salvage path.
                    return f"```python\n{code}\n```" if name == "csv_reader" else json.dumps({"code": code})
        if role == "test_writer":
            for name, t in (("csv_reader", CSV_TESTS), ("currency_convert", CONVERT_TESTS),
                            ("bar_chart_plotter", PLOT_TESTS)):
                if f'"name": "{name}"' in prompt:
                    return json.dumps({"tests": t})
        if role == "debugger":
            self.debugged = True
            return json.dumps({"diagnosis": "multiplied instead of divided", "fix_target": "code",
                               "code": CONVERT_FIXED, "tests": ""})
        if role == "critic":
            return json.dumps({"scores": {"correctness": 5, "generality": 4, "safety": 5, "clarity": 4},
                               "decision": "save", "tags": ["csv"], "one_line_description": "fake description"})
        if role == "executor":
            return "Converted prices; chart saved."
        raise AssertionError(f"unexpected role {role}")


@pytest.fixture()
def fake_llm():
    fake = FakeLLM()
    llm_client.set_client(fake)
    yield fake
    llm_client.set_client(None)


def test_build_then_reuse(lib, fake_llm, tmp_path):
    from agent.graph import run_task

    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("item,price_inr\npen,166\nbook,415\n", encoding="utf-8")
    seen = []

    first = run_task("Convert prices.csv INR to USD and plot a bar chart", [csv_path], listener=seen.append)
    assert first["success"], json.dumps(first["step_results"], indent=2)
    assert first["tools_built"] == ["csv_reader", "currency_convert", "bar_chart_plotter"]
    assert fake_llm.debugged and first["debug_attempts"] == 1
    assert first["first_try_passes"] == 2
    assert '"converted": 2.0' in first["step_results"][1]["output"]
    assert any(o.endswith("usd.png") for o in first["outputs"])
    assert {e["type"] for e in seen} >= {"plan", "tests_failed", "debug", "tests_passed", "tool_saved", "answer"}

    second = run_task("Plot the EUR version of prices.csv", [csv_path])
    assert second["success"]
    assert second["tools_built"] == []
    assert second["tools_reused"] == ["bar_chart_plotter", "csv_reader", "currency_convert"]
    assert "builder" not in fake_llm.calls[fake_llm.calls.index("planner", 1):]

    stats = lib.stats()
    assert stats["tools_created"] == 3 and stats["reuse_count"] == 3 and stats["runs"] == 2
    assert stats["time_saved_seconds"] >= 0


def test_unfixable_tool_is_reported_not_looped(lib, fake_llm, tmp_path, monkeypatch):
    from agent.graph import run_task

    monkeypatch.setattr(FakeLLM, "complete", _always_broken(FakeLLM.complete))
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("item,price_inr\npen,166\n", encoding="utf-8")
    out = run_task("Convert prices.csv INR to USD and plot a bar chart", [csv_path])
    assert [f["name"] for f in out["tools_failed"]] == ["currency_convert"]
    assert out["debug_attempts"] == 3
    assert not out["success"]
    failed = [r for r in out["step_results"] if not r["ok"]]
    assert failed and "currency_convert" in failed[0]["error"]


def _always_broken(orig):
    def complete(self, role, messages, temperature=0.0, json_mode=False):
        if role == "debugger":
            self.calls.append(role)
            return json.dumps({"diagnosis": "still wrong", "fix_target": "code", "code": CONVERT_BUGGY})
        return orig(self, role, messages, temperature, json_mode)
    return complete


def test_safety_block_counts(lib, fake_llm, tmp_path, monkeypatch):
    from agent.graph import run_task

    evil = "import subprocess\n\ndef csv_reader(path: str) -> list:\n    return subprocess.run(['dir'])\n"
    orig = FakeLLM.complete

    def complete(self, role, messages, temperature=0.0, json_mode=False):
        if role == "builder" and '"name": "csv_reader"' in messages[-1]["content"]:
            return json.dumps({"code": evil})
        if role == "debugger" and "BLOCKED: " in messages[-1]["content"]:
            return json.dumps({"diagnosis": "removed subprocess", "fix_target": "code", "code": CSV_READER})
        return orig(self, role, messages, temperature, json_mode)

    monkeypatch.setattr(FakeLLM, "complete", complete)
    csv_path = tmp_path / "prices.csv"
    csv_path.write_text("item,price_inr\npen,166\n", encoding="utf-8")
    out = run_task("Convert prices.csv INR to USD and plot a bar chart", [csv_path])
    assert out["safety_blocks"] == 1
    assert "csv_reader" in out["tools_built"]
