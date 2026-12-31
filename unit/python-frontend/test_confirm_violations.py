"""The CPython replay behind --confirm-violations (replay/confirm.py).

Each case runs the script as ESBMC does: a program, the counterexample's values
and the comment of the violated property. The end-to-end tests are
regression/python/confirm-violations*.
"""
import pathlib
import subprocess
import sys

import pytest

CONFIRM = (pathlib.Path(__file__).resolve().parents[2] / "src/python-frontend/replay/confirm.py")


def confirm(tmp_path, claim, values, program):
    """Whether the replay confirms the claim, and the line it prints."""
    (tmp_path / "main.py").write_text(program, encoding="utf-8")
    (tmp_path / "values.py").write_text(f"witness = [\n    {values},\n]\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    process = subprocess.run(
        [sys.executable, CONFIRM, claim, tmp_path / "main.py", tmp_path / "values.py", work_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.stderr == ""
    return process.returncode == 0, process.stdout.strip()


@pytest.mark.parametrize(
    "claim, values, program, report",
    [
        (
            "assertion x != 7",
            {
                "x": 7
            },
            "x = nondet_int()\nassert x != 7",
            "with x = 7: AssertionError (line 2)",
        ),
        # A bool that is only tested is not recorded.
        (
            "assertion 0",
            {},
            "if nondet_bool() and not nondet_bool() and nondet_bool():\n    assert False",
            "with nondet_bool() = True, nondet_bool() = False, nondet_bool() = True: "
            "AssertionError (line 2)",
        ),
        # Here the recorded bool belongs to the second call.
        (
            "assertion 0",
            {
                "_cond": True
            },
            "if not nondet_bool():\n    assert not nondet_bool()",
            "with nondet_bool() = False, nondet_bool() = True: AssertionError (line 2)",
        ),
        # The element type is not an input, and the list is shown as drawn.
        (
            "assertion k != 9",
            {
                "k": 9,
                "list0": [5, 6]
            },
            "xs = nondet_list(4, nondet_int())\nk = nondet_int()\nxs.append(1)\nassert k != 9",
            "with nondet_list() = [5, 6], k = 9: AssertionError (line 4)",
        ),
        (
            "uncaught exception: LookupError",
            {
                "dict0": {
                    0: True
                }
            },
            "from esbmc import nondet_dict, nondet_int, nondet_bool\n"
            "nondet_dict(nondet_int, nondet_bool)[1]",
            "with nondet_dict() = {0: True}: KeyError: 1 (line 2)",
        ),
        (
            "assertion n == m: RuntimeError: dictionary changed size during iteration",
            {},
            "d = {0: 0}\nfor k in d:\n    d[k + 1] = 0",
            "without inputs: RuntimeError: dictionary changed size during iteration (line 2)",
        ),
        ("division by zero", {}, "1 // 0", "without inputs: ZeroDivisionError"),
        ("array bounds violated: array `a'", {}, "[][0]", "without inputs: IndexError"),
    ],
)
def test_confirmed(tmp_path, claim, values, program, report):
    confirmed, message = confirm(tmp_path, claim, values, program)
    assert message.startswith("happens in Python " + report)
    assert confirmed


@pytest.mark.parametrize(
    "claim, values, program, report",
    [
        ("assertion x", {
            "x": 1
        }, "x = nondet_int()", "does not happen in Python with x = 1: the"),
        ("assertion x", {}, "[][0]", "does not happen in Python without inputs: the program ends"),
        ("arithmetic overflow on add", {}, "assert False", "cannot be replayed in Python: \"arith"),
        # Nothing the replay itself causes may count.
        ("uncaught exception: NameError", {}, "nondet_complex()", "cannot be replayed in Python"),
        ("assertion x", {}, "import no_such_module", "cannot be replayed in Python"),
        ("assertion x", {}, "input()\nassert False", "cannot be replayed in Python"),
        ("assertion x", {}, "__ESBMC_assume(False)\nassert False", "cannot be replayed in Python"),
        (
            "uncaught exception: TypeError",
            {
                "list0": [0]
            },
            "nondet_list(3, nondet_str())[0] + ''",
            "cannot be replayed in Python",
        ),
        (
            "assertion x",
            {},
            "try:\n    __ESBMC_assume(False)\nexcept BaseException:\n    assert False",
            "cannot be replayed in Python",
        ),
        ("assertion x", {}, "import os\nos._exit(0)", "cannot be replayed in Python"),
    ],
)
def test_not_confirmed(tmp_path, claim, values, program, report):
    confirmed, message = confirm(tmp_path, claim, values, program)
    assert message.startswith(report)
    assert not confirmed


def test_program_runs_in_the_work_directory(tmp_path):
    confirm(tmp_path, "assertion x", {}, "open('written', 'w').close()")
    assert (tmp_path / "work" / "written").exists()
    assert not (tmp_path / "written").exists()
