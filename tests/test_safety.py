import pytest

from sandbox.safety import check_code

BAD = [
    "import subprocess\ndef f():\n    subprocess.run(['ls'])",
    "import os\ndef f():\n    os.system('ls')",
    "from os import system\ndef f():\n    system('ls')",
    "def f(x):\n    return eval(x)",
    "def f():\n    exec('1')",
    "import socket\ndef f():\n    pass",
    "import requests\ndef f():\n    pass",
    "def f():\n    return ().__class__.__bases__[0].__subclasses__()",
    "def f():\n    return __import__('os')",
    "import shutil\ndef f():\n    shutil.rmtree('/')",
    "import os as o\ndef f():\n    o.remove('x')",
    "def f(:\n    pass",
]


@pytest.mark.parametrize("code", BAD)
def test_blocks_dangerous_code(code):
    assert not check_code(code, run_linters=False).ok


def test_allows_normal_tool():
    code = (
        "import csv, os, math\nimport pandas as pd\n\n"
        "def avg(values: list) -> float:\n"
        "    if not values:\n        raise ValueError('empty')\n"
        "    os.makedirs('outputs', exist_ok=True)\n"
        "    return sum(values) / len(values)\n"
    )
    r = check_code(code, function_name="avg", run_linters=False)
    assert r.ok, r.issues


def test_requires_named_function():
    r = check_code("def other():\n    return 1\n", function_name="wanted", run_linters=False)
    assert not r.ok and "wanted" in r.issues[0]


def test_tests_may_import_pytest_and_tool():
    r = check_code("import pytest\nfrom tool import f\n\ndef test_a():\n    assert f() == 1\n", for_tests=True,
                   run_linters=False)
    assert r.ok, r.issues


def test_composition_import_allowed_only_when_listed():
    code = "from csv_reader import csv_reader\ndef g(p: str):\n    return csv_reader(p)\n"
    assert not check_code(code, function_name="g", run_linters=False).ok
    assert check_code(code, function_name="g", extra_modules={"csv_reader"}, run_linters=False).ok
