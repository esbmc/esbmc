# ci_fixture puts scripts/ci on sys.path, so it comes first.
import ci_fixture  # pylint: disable=wrong-import-order
import os
import subprocess
import sys
import tempfile
import unittest

import ci_results
import ci_selection
from ci_results import FAILED, INVALID, PASSED, SKIPPED

HARNESS = ci_results.load_testing_tool()
NO_CONTEXT = ci_results.RunContext({}, {}, HARNESS)


def run_ctest(build, junit):
    return subprocess.run(["ctest", "--test-dir", build, "--output-junit", junit],
                          capture_output=True,
                          check=False).returncode


class JunitContractTest(unittest.TestCase):
    """The four cases of decision R2, produced by a real CTest run."""

    def test_each_case_maps_to_one_outcome(self):
        tmp, build = ci_fixture.project([
            {
                "name": "passed",
                "command": ["/bin/true"]
            },
            {
                "name": "skipped",
                "command": ["/bin/sh", "-c", "exit 10"],
                "props": {
                    "SKIP_RETURN_CODE": "10"
                }
            },
            {
                "name": "timed_out",
                "command": ["/bin/sleep", "5"],
                "props": {
                    "TIMEOUT": "0.2"
                }
            },
            {
                "name": "not_run",
                "command": [os.path.join(tempfile.gettempdir(), "no-such-tool")]
            },
        ])
        self.addCleanup(tmp.cleanup)
        junit = os.path.join(tmp.name, "junit.xml")
        self.assertNotEqual(run_ctest(build, junit), 0)
        results = ci_results.read_junit(junit)
        self.assertEqual(results["passed"][0], PASSED)
        self.assertEqual(results["skipped"], (SKIPPED, ci_results.SKIP_MESSAGE))
        self.assertEqual(results["timed_out"], (FAILED, "Timeout"))
        self.assertEqual(results["not_run"][0], INVALID)

    def test_a_repeated_name_is_invalid(self):
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as fp:
            fp.write('<testsuite><testcase name="a" status="run"/>'
                     '<testcase name="a" status="run"/></testsuite>')
        self.addCleanup(os.unlink, fp.name)
        self.assertEqual(ci_results.read_junit(fp.name)["a"][0], INVALID)


class SkipAndRunTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.suite = os.path.join(self.tmp.name, "suite")
        self.write_case("thorough", "THOROUGH")
        self.write_case("needs_z3", "CORE", requires=["z3_binary"])
        self.write_case("needs_headers", "CORE", requires=["host_cxx_headers"])
        self.write_case("plain", "CORE")
        self.write_case("fails", "CORE", program="assert False\n")
        self.write_case("needs_long", "CORE", requires=["long_timeout"])

    def write_case(self, name, mode, requires=(), program="print(6 * 7)\n"):
        path = os.path.join(self.suite, name)
        os.makedirs(path)
        with open(os.path.join(path, "main.py"), "w", encoding="utf-8") as fp:
            fp.write(program)
        lines = [mode, "main.py", "", *[f"REQUIRES {c}" for c in requires], "^42$"]
        with open(os.path.join(path, "test.desc"), "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def case(self, name, capabilities="lp64_host", tool=sys.executable, modes=("CORE", )):
        return ci_fixture.regression(
            f"regression/suite/{name}", "suite/",
            ci_fixture.harness_command(self.suite,
                                       name,
                                       capabilities=capabilities,
                                       tool=tool,
                                       modes=modes))

    def run_cases(self, tests, expected=SKIPPED):
        project = os.path.join(self.tmp.name, "project")
        os.makedirs(project, exist_ok=True)
        ci_fixture.write_project(project, tests)
        build = ci_fixture.configure(project)
        junit = os.path.join(project, "junit.xml")
        exit_code = run_ctest(build, junit)
        plan = {
            "digest": "d",
            "tests": {
                t["name"]: ci_selection.test_record(t)
                for t in ci_selection.show_only(build, [])
            },
        }
        results = ci_results.read_junit(junit)
        self.assertEqual(set(results), {t["name"] for t in tests})
        for result in results.values():
            self.assertEqual(result[0], expected)
        context = ci_results.RunContext(plan, {}, HARNESS)
        return results, exit_code, context

    def evaluate(self, tests, expected=SKIPPED):
        results, exit_code, context = self.run_cases(tests, expected)
        return ci_results.evaluate_run(list(results), results, exit_code, context)

    def test_skips_the_harness_explains_pass(self):
        self.assertEqual(self.evaluate([self.case("thorough"), self.case("needs_z3")]), [])

    def test_granted_mode_and_capability_execute_the_program(self):
        tests = [
            self.case("thorough", modes=("CORE", "THOROUGH")),
            self.case("needs_z3", capabilities="z3_binary")
        ]
        self.assertEqual(self.evaluate(tests, expected=PASSED), [])

    def test_capabilities_match_harness_whitespace_parsing(self):
        test = self.case("needs_z3", capabilities="lp64_host, z3_binary;arch32\tuchar_h")
        self.assertEqual(self.evaluate([test], expected=PASSED), [])
        args = ci_results.harness_arguments(test["command"])
        self.assertEqual(ci_results._static_capabilities(args, [], HARNESS),
                         {"lp64_host", "z3_binary", "arch32", "uchar_h"})

    def long_timeout_case(self, environment):
        test = self.case("needs_long", capabilities="lp64_host,long_timeout")
        test["props"]["ENVIRONMENT"] = environment
        return test

    def test_a_timeout_cap_explains_a_long_timeout_skip(self):
        # The harness drops long_timeout once ESBMC_REGRESS_TIMEOUT_MAX narrows
        # the 1200s budget below 600s, from the test's environment or the run's.
        long_budget = "ESBMC_REGRESS_TIMEOUT=1200"
        self.assertEqual(self.evaluate([self.long_timeout_case(long_budget)], expected=PASSED), [])
        capped = long_budget + ";ESBMC_REGRESS_TIMEOUT_MAX=45"
        self.assertEqual(self.evaluate([self.long_timeout_case(capped)]), [])
        saved = os.environ.get("ESBMC_REGRESS_TIMEOUT_MAX")
        os.environ["ESBMC_REGRESS_TIMEOUT_MAX"] = "45"
        try:
            self.assertEqual(self.evaluate([self.long_timeout_case(long_budget)]), [])
        finally:
            if saved is None:
                del os.environ["ESBMC_REGRESS_TIMEOUT_MAX"]
            else:
                os.environ["ESBMC_REGRESS_TIMEOUT_MAX"] = saved

    def test_a_real_skip_cannot_justify_an_incompatible_inventory(self):
        test = self.case("needs_z3")
        results, exit_code, context = self.run_cases([test])
        for other in (self.case("plain"), self.case("needs_z3", capabilities="z3_binary")):
            with self.subTest(command=other["command"]):
                context.plan["tests"][test["name"]]["command"] = other["command"]
                problems = ci_results.evaluate_run(list(results), results, exit_code, context)
                self.assertTrue(any("no reason" in p for p in problems), problems)

    def test_dynamic_capabilities_come_from_the_producer_probes(self):
        missing_tool = os.path.join(self.tmp.name, "missing-esbmc")
        test = self.case("needs_headers", tool=missing_tool)
        results, exit_code, context = self.run_cases([test])
        probes = ci_results.probe_capabilities(context.plan, HARNESS)
        self.assertFalse(probes[missing_tool]["host_cxx_headers"])
        context = context._replace(probes=probes)
        self.assertEqual(ci_results.evaluate_run(list(results), results, exit_code, context), [])
        probes[missing_tool]["host_cxx_headers"] = True
        problems = ci_results.evaluate_run(list(results), results, exit_code, context)
        self.assertTrue(any("no reason" in p for p in problems), problems)

    def test_failure_and_exit_code_are_reported(self):
        problems = self.evaluate([self.case("fails")], expected=FAILED)
        self.assertTrue(any("exited" in p for p in problems), problems)
        self.assertTrue(any("failed" in p for p in problems), problems)

    def test_a_missing_result_fails(self):
        problems = ci_results.evaluate_run(["a", "b"], {"a": (PASSED, "")}, 0, NO_CONTEXT)
        self.assertEqual(problems, ["1 selected tests have no JUnit result: ['b']"])

    def test_an_unselected_result_fails(self):
        results = {"a": (PASSED, ""), "z": (PASSED, "")}
        problems = ci_results.evaluate_run(["a"], results, 0, NO_CONTEXT)
        self.assertEqual(problems, ["1 JUnit results were not selected: ['z']"])


class ReportTest(unittest.TestCase):

    def test_missing_and_truncated_junit_fail(self):
        plan = {"digest": "d", "tests": {}}
        with tempfile.TemporaryDirectory() as tmp:
            context = ci_results.RunContext(plan, {}, HARNESS)
            absent = ci_results.run_report("cpp", ["a"], os.path.join(tmp, "x.xml"), 0, context)
            self.assertEqual(absent["problems"], ["no JUnit file"])
            truncated = os.path.join(tmp, "t.xml")
            with open(truncated, "w", encoding="utf-8") as fp:
                fp.write('<testsuite><testcase name="a" status="run">')
            report = ci_results.run_report("cpp", ["a"], truncated, 0, context)
            self.assertTrue(report["problems"][0].startswith("incomplete JUnit"))
            self.assertIsNotNone(report["junit_digest"])


if __name__ == "__main__":
    unittest.main()
