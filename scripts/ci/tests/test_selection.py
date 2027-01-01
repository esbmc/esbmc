# ci_fixture puts scripts/ci on sys.path, so it comes first.
import ci_fixture  # pylint: disable=wrong-import-order
import os
import subprocess
import tempfile
import unittest

import ci_selection
from ci_selection import SelectionError


def pr_suite():
    tests = [
        {
            "name": "unit: parses [x]",
            "command": ["/bin/true"]
        },
        {
            "name": "csmith-kind",
            "command": ["/bin/true"]
        },
        ci_fixture.regression("regression/python/intensive_a", "python-intensive/"),
        ci_fixture.regression("regression/esbmc/a[z3]", "esbmc/", extra_labels=["cov-regression"]),
        ci_fixture.regression("regression/floats-regression/b", "floats-regression/"),
        ci_fixture.regression("regression/esbmc-cpp/cpp/c", "esbmc-cpp/cpp/"),
        ci_fixture.regression("regression/esbmc-cpp11/lambda/d", "esbmc-cpp11/lambda/"),
    ]
    for label in ("numpy/", "python/"):
        for test in ("t", "u", "v"):
            tests.append(ci_fixture.regression(f"regression/{label}{test}", label))
    for label in ci_selection.PYTHON_BENCHMARK_LABELS:
        tests.append(ci_fixture.regression(f"regression/{label}t", label))
    return tests


class PlanTest(unittest.TestCase):

    def setUp(self):
        self.tmp, self.build = ci_fixture.project(pr_suite())

    def tearDown(self):
        self.tmp.cleanup()

    def test_executors_partition_the_pr_baseline(self):
        plan = ci_selection.make_plan(self.build)
        names = [n for e in plan["executors"].values() for n in e]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(plan["tests"]))
        self.assertNotIn("regression/python/intensive_a", names)
        self.assertEqual(plan["executors"]["producer"], ["unit: parses [x]", "csmith-kind"])
        executors = plan["executors"]
        native_names = set().union(*(set(executors[name]) for name in ci_selection.native_executors()))
        self.assertEqual(native_names, {
            "regression/esbmc/a[z3]", "regression/floats-regression/b",
            "regression/esbmc-cpp/cpp/c", "regression/esbmc-cpp11/lambda/d"
        })
        self.assertEqual(
            set(executors), {
                "producer", "numpy", "python-1", "python-2", "python-3", "python-benchmarks",
                *ci_selection.native_executors()
            })
        self.assertEqual(sorted(executors["numpy"]),
                         ["regression/numpy/t", "regression/numpy/u", "regression/numpy/v"])
        for shard, case in enumerate(("t", "u", "v"), 1):
            self.assertEqual(executors[f"python-{shard}"], [f"regression/python/{case}"])
        self.assertEqual(len(executors["python-benchmarks"]),
                         len(ci_selection.PYTHON_BENCHMARK_LABELS))

    def test_a_missing_shard_breaks_the_partition(self):
        plan = ci_selection.make_plan(self.build)
        parts = dict(plan["executors"])
        del parts["native-1"]
        with self.assertRaisesRegex(SelectionError, "miss"):
            ci_selection.check_partition(plan["tests"], list(parts), parts)

    def test_a_duplicate_hiding_an_omission_is_caught(self):
        plan = ci_selection.make_plan(self.build)
        parts = {e: list(n) for e, n in plan["executors"].items()}
        # Same count, but one test twice and another not at all.
        parts["native-1"] = parts["native-1"][1:] + [parts["native-2"][0]]
        with self.assertRaisesRegex(SelectionError, "selected by"):
            ci_selection.check_partition(plan["tests"], list(parts), parts)

    def test_two_exclusion_options_are_anded(self):
        # Why the native selection needs one union regex: two -LE exclude nothing.
        anded = ci_selection.show_only(self.build, ["-LE", "^numpy/$", "-LE", "^python/$"])
        union = ci_selection.show_only(self.build, ["-LE", "^(numpy/|python/)$"])
        self.assertEqual(len(anded), len(pr_suite()))
        self.assertEqual(len(union), len(pr_suite()) - 6)

    def test_a_build_without_the_pr_budget_is_refused(self):
        subprocess.run(["cmake", "-DESBMC_REGRESS_TIMEOUT=1200", self.build],
                       check=True,
                       capture_output=True)
        with self.assertRaisesRegex(SelectionError, "ESBMC_REGRESS_TIMEOUT=1200"):
            ci_selection.make_plan(self.build)

    def test_restored_build_must_match_the_plan(self):
        plan = ci_selection.make_plan(self.build)
        ci_selection.check_restored(plan, self.build, "native-1")
        changed = pr_suite()
        changed_name = plan["executors"]["native-1"][0]
        next(test for test in changed if test["name"] == changed_name)["command"] = [
            "cmake", "-E", "false"
        ]
        ci_fixture.write_project(self.tmp.name, changed)
        ci_fixture.configure(self.tmp.name)
        with self.assertRaisesRegex(SelectionError, "differs"):
            ci_selection.check_restored(plan, self.build, "native-1")

    def test_memory_resources_are_preserved_in_the_plan(self):
        tests = pr_suite()
        plan_name = ci_selection.make_plan(self.build)["executors"]["native-1"][0]
        next(test for test in tests if test["name"] == plan_name)["props"]["RESOURCE_GROUPS"] = "mem:8"
        ci_fixture.write_project(self.tmp.name, tests)
        ci_fixture.configure(self.tmp.name)
        plan = ci_selection.make_plan(self.build)
        record = plan["tests"][plan_name]
        self.assertEqual(record["resource_groups"][0]["requirements"], [{
            ".type": "mem",
            "slots": 8
        }])
        ci_selection.check_restored(plan, self.build, "native-1")
        next(test for test in tests if test["name"] == plan_name)["props"]["RESOURCE_GROUPS"] = "mem:4"
        ci_fixture.write_project(self.tmp.name, tests)
        ci_fixture.configure(self.tmp.name)
        with self.assertRaisesRegex(SelectionError, "differs"):
            ci_selection.check_restored(plan, self.build, "native-1")


class PythonScopeTest(unittest.TestCase):

    def test_native_tests_without_a_python_file_are_left_out(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        suite = os.path.join(tmp.name, "witnesses")
        tests = pr_suite()
        tests.append(ci_fixture.regression("regression/libcxx/cxx17/example.pass.cpp", "libcxx"))
        for name in ("from_c", "from_python"):
            ci_fixture.write_case(suite, name, "CORE")
            tests.append(
                ci_fixture.regression(f"regression/witnesses/{name}", "witnesses/",
                                      ci_fixture.harness_command(suite, name)))
        ci_fixture.write_case(suite, "sampled", "CORE")
        tests.append(
            ci_fixture.regression("regression/cstd/sampled", "cstd/",
                                  ci_fixture.harness_command(suite, "sampled")))
        tests.append(
            ci_fixture.regression("regression/witnesses/moved", "witnesses/",
                                  ci_fixture.harness_command(suite, "no-such-directory")))
        with open(os.path.join(suite, "from_python", "main.py"), "w", encoding="utf-8") as fp:
            fp.write("assert True\n")
        ci_fixture.write_project(tmp.name, tests)
        build = ci_fixture.configure(tmp.name)
        full = ci_selection.make_plan(build)
        plan = ci_selection.make_plan(build, scope="python")
        self.assertEqual(set(full["tests"]) - set(plan["tests"]), {
            "regression/witnesses/from_c", "regression/libcxx/cxx17/example.pass.cpp"
        })
        # The last two name no existing test directory, so they are kept.
        for name in ("regression/witnesses/from_python", "regression/cstd/sampled",
                     "regression/witnesses/moved", "regression/esbmc/a[z3]"):
            self.assertIn(name, plan["executors"]["native-1"])
        self.assertEqual(set(plan["executors"]),
                         {"producer", *ci_selection.shard_executors("python")})
        self.assertNotIn("native-2", plan["executors"])
        ci_selection.check_restored(plan, build, "native-1")


class InventoryTest(unittest.TestCase):

    def plan_of(self, tests):
        tmp, build = ci_fixture.project(tests)
        self.addCleanup(tmp.cleanup)
        return ci_selection.make_plan(build)

    def test_intensive_without_regression_label_is_rejected(self):
        tests = pr_suite()
        tests.append({"name": "stray", "command": ["/bin/true"], "labels": ["python-intensive/"]})
        with self.assertRaisesRegex(SelectionError, "without the regression"):
            self.plan_of(tests)

    def test_scheduling_properties_are_rejected(self):
        tests = pr_suite()
        tests[3]["props"]["RUN_SERIAL"] = "ON"
        with self.assertRaisesRegex(SelectionError, "RUN_SERIAL"):
            self.plan_of(tests)

    def test_unknown_or_oversized_resources_are_rejected(self):
        for resource in ("gpu:1", "mem:9", "2,mem:8"):
            with self.subTest(resource=resource):
                tests = pr_suite()
                tests[3]["props"]["RESOURCE_GROUPS"] = resource
                with self.assertRaisesRegex(SelectionError, "RESOURCE_GROUPS"):
                    self.plan_of(tests)

    def test_a_module_smaller_than_its_shard_count_is_rejected(self):
        # With one Python test, CTest's `-I 2,,3` does not select nothing: it
        # repeats the test the first shard already has.
        tests = [
            t for t in pr_suite() if t["name"] not in ("regression/python/u", "regression/python/v")
        ]
        with self.assertRaisesRegex(SelectionError, "selected by python-"):
            self.plan_of(tests)

    def test_an_empty_executor_is_rejected(self):
        parts = {"producer": ["a"], "native-1": []}
        with self.assertRaisesRegex(SelectionError, "native-1 selects no test"):
            ci_selection.check_partition(["a"], list(parts), parts)

    def test_fewer_native_tests_than_shards_is_rejected(self):
        tests = [t for t in pr_suite() if t["name"] != "regression/esbmc/a[z3]"]
        with self.assertRaisesRegex(SelectionError, "native-.* selects no test"):
            self.plan_of(tests)

    def test_retired_executors_are_rejected(self):
        for executor in ("cpp", "c-and-tools"):
            with self.subTest(executor=executor):
                with self.assertRaisesRegex(SelectionError, "unknown executor"):
                    ci_selection.selection_args(executor)

    def test_a_new_suite_lands_in_c_and_tools(self):
        tests = pr_suite() + [ci_fixture.regression("regression/brand-new/x", "brand-new/")]
        plan = self.plan_of(tests)
        native = set().union(*(set(plan["executors"][name])
                               for name in ci_selection.native_executors()))
        self.assertIn("regression/brand-new/x", native)

    def test_a_new_cpp_standard_lands_in_cpp(self):
        tests = pr_suite() + [
            ci_fixture.regression("regression/esbmc-cpp26/cpp/x", "esbmc-cpp26/cpp/")
        ]
        plan = self.plan_of(tests)
        native = set().union(*(set(plan["executors"][name])
                               for name in ci_selection.native_executors()))
        self.assertIn("regression/esbmc-cpp26/cpp/x", native)

    def test_labels_with_regex_characters_are_refused(self):
        with self.assertRaises(SelectionError):
            ci_selection.anchored(["python(/"])


if __name__ == "__main__":
    unittest.main()
