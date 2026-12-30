import json
from pathlib import Path

from eval.checkers import check, numbers_in
from eval.make_tasks import emi

ROOT = Path(__file__).resolve().parents[1]


def test_numbers_in_handles_commas_and_decimals():
    assert numbers_in("EMI is 10,379.18 per month for 60 months") == [10379.18, 60.0]


def test_number_check_uses_answer_and_tool_outputs():
    res = {"answer": "The total is shown above.", "step_results": [{"ok": True, "output": "649.0"}]}
    assert check({"type": "number", "value": 649, "tol": 0.01}, res)
    assert not check({"type": "number", "value": 650, "tol": 0.01}, res)


def test_contains_and_file_checks(tmp_path):
    png = tmp_path / "c.png"
    png.write_bytes(b"x")
    res = {"answer": "It was a Thursday.", "outputs": [str(png)]}
    assert check({"type": "contains_any", "texts": ["thursday"]}, res)
    assert check({"type": "file", "ext": [".png"]}, res)
    assert not check({"type": "file", "ext": [".svg"]}, res)


def test_emi_formula():
    assert emi(500000, 9, 60) == 10379.18


def test_benchmark_has_60_tasks_in_3_rounds():
    tasks = [json.loads(x) for x in (ROOT / "eval" / "tasks.jsonl").read_text().splitlines() if x]
    assert len(tasks) == 60
    assert sorted({t["round"] for t in tasks}) == [1, 2, 3]
    for t in tasks:
        for f in t["files"]:
            assert (ROOT / "eval" / "data" / f).exists(), f
