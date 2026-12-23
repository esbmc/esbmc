# ci_fixture puts scripts/ci on sys.path, so it comes first.
import ci_fixture  # pylint: disable=wrong-import-order
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

import ci_gate
import ci_results
import ci_selection
import linux_tests
from test_bundle import tool_project
from test_selection import pr_suite

SHARDS = ci_selection.shard_executors()


def needs(**overrides):
    jobs = {job: {"result": "success"} for job in ci_gate.REQUIRED_JOBS}
    jobs.update({job: {"result": result} for job, result in overrides.items()})
    return json.dumps(jobs)


class SummaryTest(unittest.TestCase):
    """Reports produced by real CTest runs, laid out as downloaded artifacts."""

    def setUp(self):
        self.tmp, self.build = tool_project()
        self.tool = os.path.join(self.build, "tools", "fake-esbmc")
        self.results = os.path.join(self.tmp.name, "results")
        self.plan_path = os.path.join(self.tmp.name, "plan.json")
        self.probes = os.path.join(self.tmp.name, "probes.json")
        linux_tests.main(["plan", "--build-dir", self.build, "--out", self.plan_path])
        with open(self.plan_path, encoding="utf-8") as fp:
            self.digest = json.load(fp)["digest"]
        with open(self.probes, "w", encoding="utf-8") as fp:
            json.dump({}, fp)
        for executor in ["producer"] + SHARDS:
            self.run_executor(executor)

    def tearDown(self):
        self.tmp.cleanup()

    def run_executor(self, executor, attempt=1, bundle="b" * 64):
        out = os.path.join(self.results, f"linux-result-{executor}-{attempt}", executor)
        args = [
            "run", "--build-dir", self.build, "--plan", self.plan_path, "--probes", self.probes,
            "--executor", executor, "--out-dir", out
        ]
        args += ["--bundle-sha256", bundle]
        linux_tests.main(args)

    def set_tool_exit(self, code):
        with open(self.tool, "w", encoding="utf-8") as fp:
            fp.write(f"#!/bin/sh\nexit {code}\n")
        os.chmod(self.tool, stat.S_IRWXU)

    def summary(self, needs_json=None, bundle="b" * 64, scope="all"):
        out = os.path.join(self.tmp.name, "summary.md")
        code = linux_tests.main([
            "summary", "--needs", needs_json or needs(), "--results-dir", self.results,
            "--plan-digest", self.digest, "--bundle-sha256", bundle, "--summary", out, "--scope",
            scope
        ])
        with open(out, encoding="utf-8") as fp:
            return code, fp.read()

    def test_passing_modules_of_the_same_bundle_pass(self):
        code, text = self.summary()
        self.assertEqual(code, 0, text)
        self.assertIn("| native-1 |", text)
        self.assertIn("Native critical path", text)
        self.assertIn("Observed test sum", text)
        self.assertIn("fallback", text)

    def test_a_python_scope_run_only_passes_as_one(self):
        shutil.rmtree(self.results)
        linux_tests.main(
            ["plan", "--build-dir", self.build, "--out", self.plan_path, "--scope", "python"])
        with open(self.plan_path, encoding="utf-8") as fp:
            plan = json.load(fp)
        self.digest = plan["digest"]
        self.assertEqual(plan["scope"], "python")
        output = os.path.join(self.tmp.name, "output")
        with mock.patch.object(linux_tests.ci_bundle, "create", return_value="b" * 64):
            code = linux_tests.main([
                "bundle", "--workspace", self.tmp.name, "--build-dir", self.build, "--plan",
                self.plan_path, "--out", "unused", "--github-output", output
            ])
        self.assertEqual(code, 0)
        with open(output, encoding="utf-8") as fp:
            self.assertNotIn("native-2", fp.read())
        for executor in ["producer"] + ci_selection.shard_executors("python"):
            self.run_executor(executor)
        code, text = self.summary(scope="python")
        self.assertEqual(code, 0, text)
        code, text = self.summary()
        self.assertEqual(code, 1)
        self.assertIn("native-2 published no report", text)

    def test_a_rust_scope_run_requires_the_rust_job(self):
        skipped = {job: "skipped" for job in ("linux-build", "linux-regression", "cpython-check")}
        shutil.rmtree(self.results)
        code, text = self.summary(needs(**skipped, **{"rust-frontend": "success"}), scope="rust")
        self.assertEqual(code, 0, text)
        for job in ("rust-frontend", "changes", "ci-helpers"):
            for state in ("failure", "cancelled", "skipped"):
                jobs = {"rust-frontend": "success", **skipped, job: state}
                code, text = self.summary(needs(**jobs), scope="rust")
                self.assertEqual(code, 1)
                self.assertIn(f"job {job} is {state}", text)

    def test_every_module_and_the_cpython_check_are_required(self):
        for job, result in (("cpython-check", "failure"), ("linux-build", "cancelled"),
                            ("linux-regression", "skipped")):
            code, text = self.summary(needs(**{job: result}))
            self.assertEqual(code, 1)
            self.assertIn(f"job {job} is {result}", text)

    def test_ci_helpers_must_succeed(self):
        for state in ("failure", "cancelled", "skipped", "missing"):
            with self.subTest(state=state):
                jobs = json.loads(needs(**{"ci-helpers": state}))
                if state == "missing":
                    del jobs["ci-helpers"]
                code, text = self.summary(json.dumps(jobs))
                self.assertEqual(code, 1, text)
                self.assertIn(f"job ci-helpers is {state}", text)

    def test_a_missing_module_report_fails(self):
        result_dir = next(
            os.path.join(self.results, name) for name in os.listdir(self.results)
            if name.startswith("linux-result-native-1-"))
        shutil.rmtree(result_dir)
        code, text = self.summary()
        self.assertEqual(code, 1)
        self.assertIn("native-1 published no report", text)

    def test_missing_producer_digests_fail(self):
        self.assertEqual(self.summary(bundle="")[0], 1)

    def test_oom_event_fails_even_with_a_successful_process_exit(self):
        report = {
            "plan_digest": "p",
            "bundle_sha256": "b",
            "problems": [],
            "metrics": {
                "oom_kills": 1
            }
        }
        problems = ci_gate.report_problems({"native-1": report}, ["native-1"], "p", "b")
        self.assertIn("native-1: cgroup recorded OOM kills", problems)

    def test_native_timing_handles_missing_metrics(self):
        text = ci_gate.timing_table({"native-1": {"expected": 1}})
        self.assertIn("Native critical path (CTest only): n/a", text)
        self.assertIn("| native-1 | n/a | n/a | n/a | n/a | n/a | n/a |", text)

    def test_a_report_of_another_bundle_fails(self):
        self.run_executor("python-2", attempt=2, bundle="c" * 64)
        code, text = self.summary()
        self.assertEqual(code, 1)
        self.assertIn("python-2 ran bundle", text)

    def test_a_producer_report_of_another_bundle_fails(self):
        self.run_executor("producer", attempt=2, bundle="c" * 64)
        code, text = self.summary()
        self.assertEqual(code, 1, text)
        self.assertIn("producer ran bundle", text)

    def test_a_report_of_another_plan_fails(self):
        with open(self.plan_path, encoding="utf-8") as fp:
            plan = json.load(fp)
        plan["digest"] = "f" * 64
        with open(self.plan_path, "w", encoding="utf-8") as fp:
            json.dump(plan, fp)
        self.run_executor("numpy", attempt=2)
        code, text = self.summary()
        self.assertEqual(code, 1)
        self.assertIn("numpy ran plan " + "f" * 64, text)

    def test_the_latest_attempt_wins_even_when_it_fails(self):
        self.set_tool_exit(1)
        self.run_executor("native-1", attempt=2)
        code, text = self.summary()
        self.assertEqual(code, 1)
        self.assertIn("native-1: ctest exited", text)


class ProducerReportTest(unittest.TestCase):

    def test_producer_report_is_required_even_when_the_job_succeeds(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                tests = pr_suite()
                for test in tests:
                    test["command"] = [sys.executable, "-c", "assert 6 * 7 == 42"]
                tests[0]["command"] = [sys.executable, "-c", f"assert {not fail}"]
                tmp, build = ci_fixture.project(tests)
                self.addCleanup(tmp.cleanup)
                plan = ci_selection.make_plan(build)
                plan_path = os.path.join(tmp.name, "plan.json")
                probes = os.path.join(tmp.name, "probes.json")
                for path, data in ((plan_path, plan), (probes, {})):
                    with open(path, "w", encoding="utf-8") as stream:
                        json.dump(data, stream)
                results = os.path.join(tmp.name, "results")
                for executor in plan["executors"]:
                    code = linux_tests.main([
                        "run", "--build-dir", build, "--plan", plan_path, "--probes", probes,
                        "--executor", executor, "--bundle-sha256", "b" * 64, "--out-dir",
                        os.path.join(results, f"linux-result-{executor}-1")
                    ])
                    self.assertEqual(code, int(fail and executor == "producer"))
                args = [
                    "summary", "--needs",
                    needs(), "--results-dir", results, "--plan-digest", plan["digest"],
                    "--bundle-sha256", "b" * 64
                ]
                self.assertEqual(linux_tests.main(args), int(fail))
                latest = os.path.join(results, "linux-result-producer-2")
                with self.assertRaises(FileNotFoundError):
                    linux_tests.main([
                        "run", "--build-dir", build, "--plan", plan_path, "--probes",
                        os.path.join(tmp.name, "missing-probes.json"), "--executor", "producer",
                        "--bundle-sha256", "b" * 64, "--out-dir", latest
                    ])
                self.assertFalse(os.path.exists(os.path.join(latest, "report.json")))
                self.assertEqual(linux_tests.main(args), 1)
                shutil.rmtree(os.path.join(results, "linux-result-producer-1"))
                self.assertEqual(linux_tests.main(args), 1)


class ExpectedFailureVerdictTest(unittest.TestCase):
    """A .desc expecting VERIFICATION FAILED is a passing test, through the real harness."""

    def test_the_harness_verdict_is_what_counts(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        suite = os.path.join(tmp.name, "suite")
        ci_fixture.write_case(suite, "fails", "CORE")
        with open(os.path.join(suite, "fails", "test.desc"), "w", encoding="utf-8") as fp:
            fp.write("CORE\nmain.c\n\n^VERIFICATION FAILED$\n")
        tool = os.path.join(tmp.name, "fake-esbmc")
        with open(tool, "w", encoding="utf-8") as fp:
            fp.write("#!/bin/sh\necho 'VERIFICATION FAILED'\nexit 1\n")
        os.chmod(tool, stat.S_IRWXU)
        harness = os.path.join(os.path.dirname(ci_results.__file__), "..", "..", "regression",
                               "testing_tool.py")
        test = ci_fixture.regression("regression/suite/fails", "suite/", [
            sys.executable,
            os.path.abspath(harness), f"--tool={tool}", f"--regression={suite}", "--modes", "CORE",
            "--file=fails"
        ])
        ci_fixture.write_project(tmp.name, [test])
        build = ci_fixture.configure(tmp.name)
        junit = os.path.join(tmp.name, "junit.xml")
        code = ci_fixture.subprocess.run(["ctest", "--test-dir", build, "--output-junit", junit],
                                         capture_output=True,
                                         check=False).returncode
        plan = {"tests": {test["name"]: ci_selection.test_record(test)}}
        self.assertEqual(code, 0)
        self.assertEqual(
            ci_results.evaluate_run([test["name"]], ci_results.read_junit(junit), code,
                                    ci_results.RunContext(plan, {},
                                                          ci_results.load_testing_tool())), [])


if __name__ == "__main__":
    unittest.main()
