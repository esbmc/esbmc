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

    def test_plan_writes_exact_native_lists(self):
        tests = [
            {"name": "producer", "command": ["/bin/true"]},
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
