"""Tell whether a violation ESBMC found in a Python program happens in CPython.

Usage: confirm.py CLAIM PROGRAM VALUES WORK_DIR

Runs PROGRAM on the counterexample's VALUES (see launch.py) with WORK_DIR as
its current directory, prints one line for the user and exits with 0 when the
program ends with the exception that CLAIM, the violated property, stands for.
"""

import builtins
import json
import os
import re
import subprocess
import sys
import time

try:
    import resource
except ImportError:  # Windows
    resource = None

TIME_LIMIT = 20
MAX_BOOLS = 5
MEMORY_LIMIT = 2 * 1024**3
FILE_LIMIT = 200 * 1024**2

# These depend on where the program runs, so they say nothing about the claim.
ENVIRONMENT_ERRORS = {"ImportError", "OSError", "EOFError", "MemoryError"}


class NotReplayed(Exception):
    """Why the program could not be replayed."""


def is_exception(name):
    """Whether `name` is one of Python's own exception classes."""
    cls = getattr(builtins, name, None)
    return isinstance(cls, type) and issubclass(cls, BaseException)


def exceptions_of(claim):
    """The exceptions that a violated property can stand for in Python."""
    if claim.startswith("division by zero"):
        return {"ZeroDivisionError"}
    if claim.startswith("array bounds violated"):
        return {"IndexError"}
    uncaught = re.match(r"uncaught exception: (\w+)", claim)
    if uncaught:
        return {uncaught[1]}
    # An operational model raises an exception as an assertion that names it:
    # "IndexError: pop from empty list", "assertion n == m: RuntimeError: ...".
    names = {name for name in re.findall(r"(?:^|: )(\w+)(?:: |$)", claim) if is_exception(name)}
    if claim.startswith("assertion "):
        names.add("AssertionError")
    if not names:
        raise NotReplayed(f'"{claim}" does not stand for a Python exception')
    return names


def limit_resources():
    """Cap memory and file size where the system lets us."""
    for kind, size in ((resource.RLIMIT_AS, MEMORY_LIMIT), (resource.RLIMIT_FSIZE, FILE_LIMIT)):
        try:
            resource.setrlimit(kind, (size, size))
        except (ValueError, OSError):
            pass


def replay_environment(work_dir):
    """A small environment: the program needs none of the user's variables."""
    paths = [os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    environment = {
        "PATH": os.defpath,
        "HOME": work_dir,
        "TMPDIR": work_dir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": os.pathsep.join(paths),
    }
    if "SYSTEMROOT" in os.environ:  # Windows cannot start Python without it.
        environment["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return environment


def run(program, values, work_dir, seconds, *bools):
    """Run the program and return launch.py's account of its end."""
    result = os.path.join(work_dir, "result.json")
    launcher = os.path.join(os.path.dirname(os.path.abspath(__file__)), "launch.py")
    try:
        subprocess.run([sys.executable, launcher, result, values,
                        os.path.abspath(program), *bools],
                       env=replay_environment(work_dir),
                       cwd=work_dir,
                       stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,
                       preexec_fn=limit_resources if resource else None,
                       timeout=seconds,
                       check=False)
        with open(result, encoding="utf-8") as file:
            ending = json.load(file)
        os.remove(result)
        return ending
    except subprocess.TimeoutExpired as error:
        raise NotReplayed(f"it does not end within {TIME_LIMIT} s") from error
    except (OSError, ValueError) as error:
        raise NotReplayed("Python stopped before the program ended") from error


def judge(expected, ending):
    """Whether the run confirms the violation, and the line to print."""
    inputs = ", ".join(ending["inputs"])
    with_inputs = f"with {inputs}" if inputs else "without inputs"
    if ending["stopped"]:
        return False, f"cannot be replayed in Python: {ending['stopped']}"
    if "exceptions" not in ending:
        return False, f"does not happen in Python {with_inputs}: the program ends normally"
    where = f"{ending['text']} (line {ending['line']})"
    if expected.intersection(ending["exceptions"]):
        return True, f"happens in Python {with_inputs}: {where}"
    if ENVIRONMENT_ERRORS.intersection(ending["exceptions"]):
        return False, f"cannot be replayed in Python: the program ends with {where}"
    return False, f"does not happen in Python {with_inputs}: the program ends with {where}"


def replay(claim, program, values, work_dir):
    """Run the program on the recorded values, then on other bools.

    ESBMC does not record a bool that the program only tests, so the recorded
    ones may be too few or belong to other calls. A run takes False past the end
    of `bools`, so "" and each string that ends in 1 is one choice to try.
    """
    expected = exceptions_of(claim)
    deadline = time.monotonic() + TIME_LIMIT
    ending = run(program, values, work_dir, TIME_LIMIT)
    confirmed, message = judge(expected, ending)
    queue = [""] if ending["bool_calls"] else []
    while queue and not confirmed:
        bools = queue.pop(0)
        try:
            ending = run(program, values, work_dir, deadline - time.monotonic(), bools)
        except NotReplayed:
            break
        confirmed, other_message = judge(expected, ending)
        if confirmed:
            message = other_message
        calls = min(ending["bool_calls"], MAX_BOOLS)
        queue += [bools + "0" * i + "1" for i in range(calls - len(bools))]
    return confirmed, message


def main():
    """Replay, print the outcome and exit with it."""
    claim, program, values, work_dir = sys.argv[1:]
    try:
        confirmed, message = replay(claim, program, values, work_dir)
    except NotReplayed as reason:
        confirmed, message = False, f"cannot be replayed in Python: {reason}"
    print(message)
    sys.exit(0 if confirmed else 1)


main()
