# ci_fixture puts scripts/ci on sys.path, so it comes first.
import ci_fixture  # pylint: disable=wrong-import-order
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

import ci_selection
import linux_tests


class ResourcesTest(unittest.TestCase):

    def test_incomplete_junit_does_not_abort_timing(self):
        tmp, _ = ci_fixture.project([])
        self.addCleanup(tmp.cleanup)
        inventory = Path(tmp.name) / "inventory.json"
        inventory.write_text('{"tests": []}', encoding="utf-8")
        junit = Path(tmp.name) / "junit.xml"
        args = SimpleNamespace(out_dir=tmp.name, executor="numpy")
        self.assertEqual(linux_tests._timing_report(args, inventory, junit), [])
        junit.write_text("<testsuite>", encoding="utf-8")
        self.assertEqual(linux_tests._timing_report(args, inventory, junit), [])

    def test_run_allocates_memory_and_keeps_timing_for_failed_tests(self):
        helper = Path(__file__).resolve().parents[1] / "linux_tests.py"
        for fail in (False, True):
            with self.subTest(fail=fail):
                script = ("import os; "
                          "assert os.environ['CTEST_RESOURCE_GROUP_COUNT'] == '1'; "
                          "assert os.environ['CTEST_RESOURCE_GROUP_0_MEM'] == 'id:0,slots:8'; "
                          f"assert {not fail}")
                test = ci_fixture.regression("regression/numpy/resource", "numpy/",
                                             [sys.executable, "-c", script])
                test["props"]["RESOURCE_GROUPS"] = "mem:8"
                tmp, build = ci_fixture.project([test])
                self.addCleanup(tmp.cleanup)
                inventory = ci_selection.show_only(build, [])
                record = ci_selection.test_record(inventory[0])
                plan = {
                    "digest": "test",
                    "executors": {
                        "numpy": [test["name"]]
                    },
                    "tests": {
                        test["name"]: record
                    }
                }
                plan_path = Path(tmp.name) / "plan.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                probes = Path(tmp.name) / "probes.json"
                probes.write_text("{}", encoding="utf-8")
                out = Path(tmp.name) / "results"
                result = subprocess.run([
                    sys.executable,
                    str(helper), "run", "--build-dir", build, "--plan",
                    str(plan_path), "--probes",
                    str(probes), "--executor", "numpy", "--out-dir",
                    str(out), "--jobs", "2"
                ],
                                        capture_output=True,
                                        text=True,
                                        check=False)
                self.assertEqual(result.returncode, int(fail), result.stdout + result.stderr)
                timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))
                self.assertEqual(timing["errors"], [])
                self.assertEqual(timing["summary"]["executed"], 1)
                self.assertEqual(timing["summary"]["failed"], int(fail))
                report = json.loads((out / "report.json").read_text(encoding="utf-8"))
                self.assertGreaterEqual(report["metrics"]["memory_budget_gb"], 8)

    def test_per_suite_memory_limits_keep_timeout_tiers(self):
        module = Path(__file__).resolve().parents[3] / "scripts/cmake/RegressionMemory.cmake"
        cases = [("python", 120, 6144), ("numpy", 240, 4096), ("humaneval", 360, 4096),
                 ("esbmc", 120, 8192)]
        tests = [
            ci_fixture.regression(f"regression/{suite}/test", f"{suite}/") for suite, _, _ in cases
        ]
        tmp, build = ci_fixture.project(tests)
        self.addCleanup(tmp.cleanup)
        with open(os.path.join(tmp.name, "CMakeLists.txt"), "a", encoding="utf-8") as cmake:
            cmake.write(f'list(APPEND CMAKE_MODULE_PATH "{module.parent}")\n')
            cmake.write('include(RegressionMemory)\n')
            cmake.write('set(ESBMC_REGRESS_MEMORY_LIMIT 8192)\n')
            cmake.write('set(ESBMC_REGRESS_MEMORY_LIMIT_python 6144)\n')
            cmake.write('set(ESBMC_REGRESS_MEMORY_LIMIT_numpy 4096)\n')
            cmake.write('set(ESBMC_REGRESS_MEMORY_LIMIT_humaneval 4096)\n')
            for suite, timeout, _ in cases:
                cmake.write(
                    f'esbmc_set_regression_environment(regression/{suite}/test {timeout})\n')
        ci_fixture.configure(tmp.name)
        records = {
            test["name"]: ci_selection.test_record(test)
            for test in ci_selection.show_only(build, [])
        }
        for suite, timeout, memory in cases:
            self.assertEqual(
                records[f"regression/{suite}/test"]["environment"],
                [f"ESBMC_REGRESS_TIMEOUT={timeout}", f"ESBMC_REGRESS_MEMORY_LIMIT={memory}"])


if __name__ == "__main__":
    unittest.main()
