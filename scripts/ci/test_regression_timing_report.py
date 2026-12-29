#!/usr/bin/env python3
"""Self-test for regression_timing_report.py.

Run: python3 scripts/ci/test_regression_timing_report.py

The report is read from what CTest and regression/testing_tool.py really
write, so every case runs the real harness under a real CTest project in a
temporary directory. Only the tool under test is a stub: a script that prints
a verdict or sleeps, standing in for ESBMC.
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

import regression_timing_report as report

HARNESS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "regression",
    "testing_tool.py")

# The stub tool: the program file (the last argument) says what to print.
TOOL = """#!/usr/bin/env python3
import sys, time
body = open(sys.argv[-1]).read()
if "SLEEP" in body:
    time.sleep(30)
print("VERIFICATION FAILED" if "BUG" in body else "VERIFICATION SUCCESSFUL")
"""

# name: (mode, program, expected regex, extra test.desc lines)
CASES = {
    "proved": ("CORE", "", "^VERIFICATION SUCCESSFUL$", []),
    "refuted": ("CORE", "BUG", "^VERIFICATION FAILED$", []),
    "wrong": ("CORE", "BUG", "^VERIFICATION SUCCESSFUL$", []),
    "rejected": ("CORE", "", "^ERROR: TypeError: unsupported$", []),
    "skipped": ("CORE", "", "^VERIFICATION SUCCESSFUL$",
                ["REQUIRES arch32"]),
    "harness_timeout": ("CORE", "SLEEP", "^VERIFICATION SUCCESSFUL$", []),
    "knownbug_timeout": ("KNOWNBUG", "SLEEP", "^VERIFICATION SUCCESSFUL$", []),
    "ctest_timeout": ("CORE", "SLEEP", "^VERIFICATION SUCCESSFUL$", []),
}

CMAKE = """cmake_minimum_required(VERSION 3.18)
project(timing NONE)
enable_testing()
foreach(test {tests})
  add_test(NAME regression/suite/${{test}}
           COMMAND {python} {harness} --tool={tool}
                   --regression={suite} --modes CORE KNOWNBUG
                   --file=${{test}} --capabilities=posix_host)
  set_tests_properties(regression/suite/${{test}} PROPERTIES
    SKIP_RETURN_CODE 10 LABELS "regression;suite/"
    ENVIRONMENT "ESBMC_REGRESS_TIMEOUT=1")
endforeach()
# ctest's own timeout fires before the harness's.
set_tests_properties(regression/suite/ctest_timeout PROPERTIES
  TIMEOUT 1 ENVIRONMENT "ESBMC_REGRESS_TIMEOUT=60")
add_test(NAME regression/suite/missing COMMAND {root}/no-such-binary)
set_tests_properties(regression/suite/missing PROPERTIES LABELS "suite/")
"""


class RealCTestRun(unittest.TestCase):
    """One CTest run of every case, shared by the tests below."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="timing-report-")
        suite = os.path.join(cls.root, "regression", "suite")
        for name, (mode, program, regex, extra) in CASES.items():
            os.makedirs(os.path.join(suite, name))
            with open(os.path.join(suite, name, "main.c"), "w",
                      encoding="utf-8") as f:
                f.write(program + "\n")
            with open(os.path.join(suite, name, "test.desc"), "w",
                      encoding="utf-8") as f:
                f.write("\n".join([mode, "main.c", "", regex] + extra) + "\n")
        tool = os.path.join(cls.root, "tool")
        with open(tool, "w", encoding="utf-8") as f:
            f.write(TOOL)
        os.chmod(tool, 0o755)
        source = os.path.join(cls.root, "src")
        os.makedirs(source)
        with open(os.path.join(source, "CMakeLists.txt"), "w",
                  encoding="utf-8") as f:
            f.write(CMAKE.format(
                tests=" ".join(n for n in CASES),
                python=sys.executable, harness=os.path.abspath(HARNESS),
                tool=tool, suite=suite, root=cls.root))
        cls.build = os.path.join(cls.root, "build")
        subprocess.run(["cmake", "-S", source, "-B", cls.build],
                       check=True, capture_output=True)
        cls.inventory = os.path.join(cls.build, "inventory.json")
        with open(cls.inventory, "w", encoding="utf-8") as f:
            subprocess.run(["ctest", "--show-only=json-v1"], cwd=cls.build,
                           check=True, stdout=f)
        cls.junit = os.path.join(cls.build, "junit.xml")
        run = subprocess.run(["ctest", "-j4", "--output-junit", cls.junit],
                             cwd=cls.build, check=False,
                             capture_output=True)
        assert run.returncode != 0, "the failing cases must fail the run"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def _report(self, junit=None, inventory=None):
        return report.build_report(inventory or self.inventory,
                                   junit or self.junit)

    def _edited(self, edit):
        """A copy of the real JUnit file after `edit` mutates its tree."""
        tree = ElementTree.parse(self.junit)
        edit(tree.getroot())
        path = os.path.join(self.build, "edited.xml")
        tree.write(path)
        return path

    def _case(self, root, name):
        for case in root.iter("testcase"):
            if case.get("name") == "regression/suite/" + name:
                return case
        raise AssertionError(name)


class Classification(RealCTestRun):
    def test_harness_result_and_expected_verdict_are_separate(self):
        tests = {t["name"].split("/")[-1]: t
                 for t in self._report()["tests"]}
        expected = {
            "proved": ("passed", "CORE", "SUCCESSFUL"),
            "refuted": ("passed", "CORE", "FAILED"),
            "wrong": ("failed", "CORE", "SUCCESSFUL"),
            "rejected": ("failed", "CORE", "ERROR"),
            "skipped": ("skipped", "CORE", "SUCCESSFUL"),
            "harness_timeout": ("timeout", "CORE", "SUCCESSFUL"),
            "knownbug_timeout": ("accepted-timeout", "KNOWNBUG", "SUCCESSFUL"),
            "ctest_timeout": ("timeout", "CORE", "SUCCESSFUL"),
            "missing": ("not-run", None, None),
        }
        self.assertEqual(
            {name: (t["result"], t["mode"], t["expected"])
             for name, t in tests.items()},
            expected)

    def test_summary_counts_and_durations(self):
        result = self._report()
        self.assertEqual(result["errors"], [])
        summary = result["summary"]
        self.assertEqual(summary["eligible"], 9)
        self.assertEqual(summary["executed"], 7)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(summary["not_run"], 1)
        self.assertEqual(summary["timeouts"], 2)
        self.assertEqual(summary["accepted_timeouts"], 1)
        times = sorted(t["time"] for t in result["tests"])
        self.assertAlmostEqual(summary["sum"], sum(times))
        self.assertEqual(summary["max"], times[-1])
        # The three sleeping cases are the largest contributors.
        self.assertEqual(
            {t["name"].split("/")[-1] for t in summary["top"][:3]},
            {"harness_timeout", "knownbug_timeout", "ctest_timeout"})


class Integrity(RealCTestRun):
    def test_duplicate_result_is_an_error(self):
        def duplicate(root):
            root.append(self._case(root, "proved"))
        errors = self._report(self._edited(duplicate))["errors"]
        self.assertIn("duplicate result: regression/suite/proved", errors)

    def test_missing_result_is_an_error_not_a_zero(self):
        def drop(root):
            root.remove(self._case(root, "refuted"))
        result = self._report(self._edited(drop))
        self.assertIn("no result: regression/suite/refuted", result["errors"])
        self.assertNotIn("regression/suite/refuted",
                         [t["name"] for t in result["tests"]])

    def test_unexpected_result_is_an_error(self):
        def rename(root):
            self._case(root, "proved").set("name", "regression/suite/ghost")
        errors = self._report(self._edited(rename))["errors"]
        self.assertIn("unexpected result: regression/suite/ghost", errors)

    def test_invalid_durations_are_errors(self):
        for bad in ["-1", "abc", "nan", "inf", None]:
            def corrupt(root, bad=bad):
                case = self._case(root, "proved")
                if bad is None:
                    del case.attrib["time"]
                else:
                    case.set("time", bad)
            with self.subTest(time=bad):
                errors = self._report(self._edited(corrupt))["errors"]
                self.assertIn(
                    f"invalid duration {bad!r}: regression/suite/proved",
                    errors)

    def test_duplicate_inventory_name_is_an_error(self):
        with open(self.inventory, encoding="utf-8") as f:
            data = json.load(f)
        data["tests"].append(data["tests"][0])
        path = os.path.join(self.build, "duplicated.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        errors = self._report(inventory=path)["errors"]
        self.assertIn(
            "duplicate inventory name: " + data["tests"][0]["name"], errors)

    def test_errors_fail_the_command_after_writing_the_report(self):
        def drop(root):
            root.remove(self._case(root, "refuted"))
        out = os.path.join(self.build, "report.json")
        summary = os.path.join(self.build, "summary.md")

        def run(junit):
            with contextlib.redirect_stderr(io.StringIO()):
                return report.main(["--inventory", self.inventory, "--junit",
                                    junit, "--json", out, "--markdown",
                                    summary])
        self.assertEqual(run(self._edited(drop)), 1)
        with open(out, encoding="utf-8") as f:
            self.assertTrue(json.load(f)["errors"])
        with open(summary, encoding="utf-8") as f:
            self.assertIn("no result: regression/suite/refuted", f.read())
        self.assertEqual(run(self.junit), 0)


if __name__ == "__main__":
    unittest.main()
