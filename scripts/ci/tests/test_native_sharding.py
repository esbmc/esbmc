import os
from pathlib import Path
import subprocess
import sys
import unittest

import ci_fixture  # pylint: disable=wrong-import-order
import ci_selection


class NativeShardTest(unittest.TestCase):

    def test_lpt_is_deterministic_and_keeps_expensive_tests_apart(self):
        weights = {"slow-a": 10.0, "slow-b": 9.0, "fast": 1.0, "tiny": 1.0}
        expected = {
            "native-1": ["slow-a"],
            "native-2": ["slow-b"],
            "native-3": ["fast", "tiny"],
        }
        self.assertEqual(ci_selection.balance_tests(weights, 3), expected)
        self.assertEqual(ci_selection.balance_tests(weights, 3), expected)

    def test_new_tests_use_conservative_fallback_and_are_not_dropped(self):
        parts = ci_selection.balance_tests({"known": 4.0, "new": 0.0}, 2)
        self.assertEqual(set().union(*map(set, parts.values())), {"known", "new"})
        self.assertTrue(parts["native-1"] or parts["native-2"])

    def test_subsecond_measurements_are_not_rounded_to_unit_weights(self):
        parts = ci_selection.balance_tests({"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}, 2)
        self.assertEqual(parts, {"native-1": ["a", "d"], "native-2": ["b", "c"]})

    def test_missing_configured_profile_fails_unless_bootstrap_is_explicit(self):
        from test_selection import pr_suite  # pylint: disable=import-outside-toplevel
        tmp, build = ci_fixture.project(pr_suite())
        self.addCleanup(tmp.cleanup)
        command = [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "linux_tests.py"), "plan", "--build-dir",
            build, "--out",
            os.path.join(tmp.name, "plan.json")
        ]
        env = dict(os.environ, NATIVE_TIMING_PROFILE=os.path.join(tmp.name, "absent.json"))
        failed = subprocess.run(command, env=env, check=False, capture_output=True, text=True)
        self.assertEqual(failed.returncode, 1)
        self.assertNotIn("Traceback", failed.stderr)
        passed = subprocess.run(command + ["--bootstrap"],
                                env=env,
                                check=False,
                                capture_output=True,
                                text=True)
        self.assertEqual(passed.returncode, 0, passed.stderr)

    def test_negative_and_nonfinite_weights_are_rejected(self):
        for weight in (-1, float("nan"), float("inf"), True):
            with self.subTest(weight=weight), self.assertRaises(ci_selection.SelectionError):
                ci_selection.balance_tests({"test": weight})

    def test_list_corruption_is_rejected_before_ctest_selection(self):
        from test_selection import pr_suite  # pylint: disable=import-outside-toplevel
        tmp, build = ci_fixture.project(pr_suite())
        self.addCleanup(tmp.cleanup)
        plan = ci_selection.make_plan(build)
        executor = "native-1"
        path = os.path.join(build, plan["shard_files"][executor])
        names = plan["executors"][executor]
        variants = [names + names[:1], names + ["regression/absent"], names + [""], []]
        for variant in variants:
            with self.subTest(variant=variant):
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write("\n".join(variant) + "\n")
                with self.assertRaises(ci_selection.SelectionError):
                    ci_selection.selection_args(executor, plan, build)
        os.unlink(path)
        with self.assertRaises(ci_selection.SelectionError):
            ci_selection.selection_args(executor, plan, build)

    def test_plan_writes_exact_native_lists(self):
        tests = [
            {
                "name": "producer",
                "command": ["/bin/true"]
            },
            ci_fixture.regression("regression/numpy/t", "numpy/"),
            ci_fixture.regression("regression/python/t", "python/"),
            ci_fixture.regression("regression/python/u", "python/"),
            ci_fixture.regression("regression/python/v", "python/"),
            ci_fixture.regression("regression/quixbugs/t", "quixbugs/"),
            ci_fixture.regression("regression/esbmc/a", "esbmc/"),
            ci_fixture.regression("regression/other/x1", "other/"),
            ci_fixture.regression("regression/other/x2", "other/"),
            ci_fixture.regression("regression/esbmc/b", "esbmc/"),
            ci_fixture.regression("regression/esbmc-cpp/cpp/c", "esbmc-cpp/cpp/"),
            ci_fixture.regression("regression/esbmc-cpp11/lambda/d", "esbmc-cpp11/lambda/"),
        ]
        tmp, build = ci_fixture.project(tests)
        self.addCleanup(tmp.cleanup)
        plan = ci_selection.make_plan(build)
        for executor in ci_selection.native_executors():
            path = os.path.join(build, plan["shard_files"][executor])
            self.assertTrue(os.path.isfile(path))
            with open(path, encoding="utf-8") as stream:
                self.assertEqual(set(stream.read().splitlines()), set(plan["executors"][executor]))


if __name__ == "__main__":
    unittest.main()
