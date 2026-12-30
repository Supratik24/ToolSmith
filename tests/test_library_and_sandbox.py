from llm.client import extract_json
from sandbox.runner import run_tests

CODE = "def add(a: float, b: float) -> float:\n    '''Add.'''\n    return a + b\n"
TESTS = "from tool import add\n\ndef test_add():\n    assert add(a=2, b=3) == 5\n"


def test_sandbox_pass_and_fail(lib):
    ok = run_tests(CODE, TESTS)
    assert ok.passed, ok.log
    assert "1 passed" in ok.summary
    bad = run_tests(CODE.replace("a + b", "a - b"), TESTS)
    assert not bad.passed and "failed" in bad.summary


def test_sandbox_timeout(lib):
    code = "def spin(x: int) -> int:\n    while True:\n        x += 1\n"
    tests = "from tool import spin\n\ndef test_spin():\n    spin(x=1)\n"
    r = run_tests(code, tests, timeout=8)
    assert not r.passed


def test_save_search_and_versioning(lib):
    lib.save(name="add", description="Add two numbers together", signature="add(a, b)", code=CODE, tests=TESTS)
    lib.save(name="csv_reader", description="Read a CSV file into a list of row dicts",
             signature="csv_reader(path)", code="def csv_reader(path):\n    return []\n", tests=TESTS)
    hits = lib.search("read rows from a csv file", max_distance=0.95)
    assert hits and hits[0]["name"] == "csv_reader"
    v2 = lib.save(name="add", description="Add two numbers", signature="add(a, b)", code=CODE, tests=TESTS)
    assert v2["version"] == 2
    assert len(lib.list_tools(include_old=True)) == 3
    assert {t["name"] for t in lib.list_tools()} == {"add", "csv_reader"}


def test_failing_tool_is_flagged_for_rebuild(lib):
    lib.save(name="add", description="Add two numbers", signature="add(a, b)", code=CODE, tests=TESTS)
    lib.record_usage("add", True)
    lib.record_usage("add", False)
    assert lib.get("add")["status"] == "active"
    lib.record_usage("add", False)
    assert lib.get("add")["status"] == "needs_rebuild"
    assert not lib.has_active("add")


def test_extract_json_tolerates_fences_and_raw_newlines():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"code": "def f():\n    return 1"} done')["code"].startswith("def f")
