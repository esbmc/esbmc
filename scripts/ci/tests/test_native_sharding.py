import json
import os
import tempfile
import unittest

import ci_fixture  # pylint: disable=wrong-import-order
import ci_selection
import native_timing_profile


class TimingProfileTest(unittest.TestCase):

    def test_merges_complete_reports_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as root:
            first = os.path.join(root, "cpp.json")
            second = os.path.join(root, "tools.json")
            payload = {"errors": [], "tests": [{"name": "a", "time": 4.0}]}
            with open(first, "w", encoding="utf-8") as stream:
                json.dump(payload, stream)
            with open(second, "w", encoding="utf-8") as stream:
                json.dump({"errors": [], "tests": [{"name": "b", "time": 2.0}]}, stream)
            profile = native_timing_profile.merge_reports([first, second])
            self.assertEqual(profile["times"], {"a": 4.0, "b": 2.0})

            with open(second, "w", encoding="utf-8") as stream:
                json.dump(payload, stream)
            with self.assertRaisesRegex(native_timing_profile.ProfileError, "duplicate"):
                native_timing_profile.merge_reports([first, second])

    def test_profile_command_writes_merged_profile(self):
        with tempfile.TemporaryDirectory() as root:
            report = os.path.join(root, "native.json")
            output = os.path.join(root, "profile.json")
            with open(report, "w", encoding="utf-8") as stream:
                json.dump({"tests": [{"name": "a", "time": 2.5}]}, stream)
            self.assertEqual(native_timing_profile.main(["--out", output, report]), 0)
            self.assertEqual(native_timing_profile.load(output), {"a": 2.5})

    def test_rejects_incomplete_or_invalid_duration(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as stream:
            json.dump({"errors": ["no result: a"], "tests": []}, stream)
            path = stream.name
        self.addCleanup(lambda: os.unlink(path))
        with self.assertRaisesRegex(native_timing_profile.ProfileError, "evidence"):
            native_timing_profile.merge_reports([path])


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
