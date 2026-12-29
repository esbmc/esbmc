#!/usr/bin/env python3
"""Timing evidence for one CTest run of the regression suite.

Reads the run's JUnit file (ctest --output-junit) against the inventory of
the same selection (ctest --show-only=json-v1) and reports, per test, its
duration, what the harness concluded and what test.desc expects, plus the
run's totals: tests eligible, executed and skipped, the sum, median, p90,
p95 and maximum of the durations and the largest contributors.

  ctest -L '^numpy/$' --show-only=json-v1 > inventory.json
  ctest -L '^numpy/$' --output-junit junit.xml
  regression_timing_report.py --inventory inventory.json \\
      --junit junit.xml --json report.json --markdown summary.md

The harness result and the expected verdict are separate fields: a test that
expects VERIFICATION FAILED passes when ESBMC finds the bug. Evidence that
does not add up (a result missing, repeated or not in the inventory, or a
duration that is not a finite non-negative number) is listed under "errors"
rather than counted as zero, and makes the command exit 1 after writing the
report.
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
from xml.etree import ElementTree

# What regression/testing_tool.py prints when a test runs out of time.
HARNESS_TIMEOUT = "TIMEOUT TEST:"
ACCEPTED_TIMEOUT = "-- accepted under"

VERDICTS = (
    ("SUCCESSFUL", re.compile(r"VERIFICATION SUCCESSFUL")),
    ("FAILED", re.compile(r"VERIFICATION FAILED")),
    ("ERROR", re.compile(r"^\^?ERROR")),
)


def _argument(command, name):
    prefix = "--" + name + "="
    for arg in command:
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return None


def _expectation(command):
    """(mode, expected verdict) from the test.desc the command runs."""
    suite, test = _argument(command, "regression"), _argument(command, "file")
    if suite is None or test is None:
        return None, None
    try:
        with open(os.path.join(suite, test, "test.desc"),
                  encoding="utf-8") as f:
            lines = [line.strip() for line in f]
    except OSError:
        return None, "no test.desc"
    for verdict, pattern in VERDICTS:
        if any(pattern.search(line) for line in lines[3:]):
            return lines[0], verdict
    return lines[0], "other"


def _failed_result(case, out):
    failure = case.find("failure")
    timed_out = failure is not None and failure.get("message") == "Timeout"
    return "timeout" if timed_out or HARNESS_TIMEOUT in out else "failed"


def _not_run_result(case):
    skipped = case.find("skipped")
    message = skipped.get("message", "") if skipped is not None else ""
    return "skipped" if message.startswith("SKIP_RETURN_CODE") else "not-run"


def _result(case):
    status = case.get("status")
    out = case.findtext("system-out") or ""
    if status == "run":
        return "accepted-timeout" if ACCEPTED_TIMEOUT in out else "passed"
    if status == "fail":
        return _failed_result(case, out)
    if status == "notrun":
        return _not_run_result(case)
    return status or "unknown"


def _duration(raw):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _percentile(ordered, fraction):
    """Nearest-rank percentile of a sorted, non-empty list."""
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def _load_inventory(path, errors):
    with open(path, encoding="utf-8") as f:
        inventory = {}
        for test in json.load(f)["tests"]:
            if test["name"] in inventory:
                errors.append("duplicate inventory name: " + test["name"])
            inventory[test["name"]] = test
    return inventory


def _read_results(suite, inventory, errors):
    """The tests of a JUnit suite, each checked against the inventory."""
    tests, seen = [], set()
    for case in suite.iter("testcase"):
        name = case.get("name")
        problem = ("duplicate result: " if name in seen else
                   "unexpected result: " if name not in inventory else None)
        seen.add(name)
        duration = _duration(case.get("time"))
        if problem is None and duration is None:
            problem = f"invalid duration {case.get('time')!r}: "
        if problem is not None:
            errors.append(problem + name)
            continue
        mode, expected = _expectation(inventory[name].get("command", []))
        tests.append({"name": name, "time": duration, "result": _result(case),
                      "mode": mode, "expected": expected})
    errors.extend("no result: " + name for name in inventory if name not in seen)
    return tests


def _distribution(times):
    if not times:
        return {"median": None, "p90": None, "p95": None, "max": None}
    return {"median": statistics.median(times), "p90": _percentile(times, 0.90),
            "p95": _percentile(times, 0.95), "max": times[-1]}


def _summary(tests, inventory, suite, top):
    results = [t["result"] for t in tests]
    times = sorted(t["time"] for t in tests)
    total = sum(times)
    summary = {
        "eligible": len(inventory),
        "reported": len(tests),
        "executed": sum(r not in ("skipped", "not-run", "disabled")
                        for r in results),
        "skipped": results.count("skipped"),
        "not_run": results.count("not-run"),
        "disabled": results.count("disabled"),
        "failed": results.count("failed"),
        "timeouts": results.count("timeout"),
        "accepted_timeouts": results.count("accepted-timeout"),
        "junit_wall": _duration(suite.get("time")),
        "sum": total,
        "top": [{"name": t["name"], "time": t["time"],
                 "share": t["time"] / total if total else None}
                for t in sorted(tests, key=lambda t: (-t["time"],
                                                      t["name"]))[:top]],
    }
    summary.update(_distribution(times))
    return summary


def build_report(inventory_path, junit_path, top=20):
    errors = []
    inventory = _load_inventory(inventory_path, errors)
    suite = ElementTree.parse(junit_path).getroot()
    tests = _read_results(suite, inventory, errors)
    return {"summary": _summary(tests, inventory, suite, top),
            "tests": tests, "errors": errors}


def _seconds(value):
    return "n/a" if value is None else f"{value:.1f}"


def markdown(result, title):
    s = result["summary"]
    lines = [
        "## " + title, "",
        "| eligible | executed | skipped | not run | failed | timeouts "
        "| accepted timeouts |",
        "|---|---|---|---|---|---|---|",
        "| " + " | ".join(str(s[k]) for k in
                         ("eligible", "executed", "skipped", "not_run",
                          "failed", "timeouts", "accepted_timeouts"))
        + " |", "",
        "| wall (JUnit) | sum | median | p90 | p95 | max |",
        "|---|---|---|---|---|---|",
        "| " + " | ".join(_seconds(s[k]) for k in
                         ("junit_wall", "sum", "median", "p90", "p95", "max"))
        + " |", "",
        "| largest contributors | s | share of sum |", "|---|---|---|",
    ]
    lines += [f"| {t['name']} | {t['time']:.1f} | {t['share'] or 0:.1%} |"
              for t in s["top"]]
    if result["errors"]:
        lines += ["", "**Evidence errors:**", ""]
        lines += ["- " + e for e in result["errors"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--inventory", required=True,
                        help="ctest --show-only=json-v1 of the selection")
    parser.add_argument("--junit", required=True,
                        help="ctest --output-junit of the run")
    parser.add_argument("--json", help="write the full report here")
    parser.add_argument("--markdown", help="append a summary here")
    parser.add_argument("--title", default="Regression timing")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args(argv)
    result = build_report(args.inventory, args.junit, args.top)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
    text = markdown(result, args.title)
    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    for error in result["errors"]:
        print("error: " + error, file=sys.stderr)
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
