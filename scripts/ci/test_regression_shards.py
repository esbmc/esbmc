#!/usr/bin/env python3
"""Self-test for regression_shards.py.

Run: python3 scripts/ci/test_regression_shards.py

Inventories come from a real CTest project in a temporary directory, and the
planned lists are run by a real ctest with --tests-from-file, which must be
3.29 or newer: the shard jobs need it too, so an older one fails here first.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import regression_shards as shards

CMAKE = """cmake_minimum_required(VERSION 3.18)
project(shards NONE)
enable_testing()
foreach(test {tests})
  add_test(NAME regression/suite/${{test}} COMMAND sh -c "exit 0")
  set_tests_properties(regression/suite/${{test}} PROPERTIES
    LABELS "regression;suite/")
endforeach()
add_test(NAME regression/other/outside COMMAND sh -c "exit 0")
set_tests_properties(regression/other/outside PROPERTIES
  LABELS "regression;other/")
{extra}
"""

WEIGHTS = {"regression/suite/" + n: w for n, w in
           [("a", 50), ("b", 40), ("c", 30), ("d", 20), ("e", 10)]}


def ctest_version():
    out = subprocess.run(["ctest", "--version"], capture_output=True,
                         text=True, check=True).stdout
    return tuple(int(x) for x in re.search(r"(\d+)\.(\d+)", out).groups())


class Project(unittest.TestCase):
    """A real CTest project per test, with the tests `names`."""

    def project(self, names, extra=""):
        root = tempfile.mkdtemp(prefix="shards-")
        self.addCleanup(shutil.rmtree, root, True)
        source = os.path.join(root, "src")
        os.makedirs(source)
        with open(os.path.join(source, "CMakeLists.txt"), "w",
                  encoding="utf-8") as f:
            f.write(CMAKE.format(tests=" ".join(names), extra=extra))
        build = os.path.join(root, "build")
        subprocess.run(["cmake", "-S", source, "-B", build], check=True,
                       capture_output=True)
        inventory = os.path.join(build, "inventory.json")
        with open(inventory, "w", encoding="utf-8") as f:
            subprocess.run(["ctest", "-L", "^suite/$", "--show-only=json-v1"],
                           cwd=build, check=True, stdout=f)
        self.build = build
        return inventory

    def plan(self, inventory, count=2, weights=WEIGHTS):
        return shards.plan(shards.load_inventory(inventory), weights, count)


class Planning(Project):
    def test_largest_first_on_the_least_loaded_shard(self):
        plan = self.plan(self.project("abcde"))
        # 50 -> 1, 40 -> 2, 30 -> 2 (40 < 50), 20 -> 1 (50 < 70),
        # 10 -> 1 (70 = 70, the lower index wins)
        self.assertEqual(plan["shards"], [
            ["regression/suite/a", "regression/suite/d", "regression/suite/e"],
            ["regression/suite/b", "regression/suite/c"],
        ])
        self.assertEqual(plan["loads"], [80, 70])

    def test_shards_are_disjoint_and_cover_the_selection(self):
        inventory = self.project("abcdefg")
        plan = self.plan(inventory, 3)
        names = [n for shard in plan["shards"] for n in shard]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names),
                         set(shards.load_inventory(inventory)["tests"]))
        self.assertNotIn("regression/other/outside", names)

    def test_plan_is_deterministic_and_hashed(self):
        inventory = self.project("abcdefg")
        first, second = self.plan(inventory), self.plan(inventory)
        self.assertEqual(first, second)
        changed = dict(WEIGHTS, **{"regression/suite/e": 11})
        self.assertNotEqual(first["plan_hash"],
                            self.plan(inventory, weights=changed)["plan_hash"])

    def test_unweighted_test_gets_the_median_and_is_reported(self):
        plan = self.plan(self.project("abcdef"))
        self.assertEqual(plan["unweighted"], ["regression/suite/f"])
        self.assertEqual(plan["weights"]["regression/suite/f"], 30)

    def test_more_shards_than_tests_is_an_error(self):
        with self.assertRaisesRegex(shards.PlanError, "shard 3 is empty"):
            self.plan(self.project("ab"), 3)

    def test_dependencies_stay_in_one_shard(self):
        # Without the tie, LPT parts a and b: a 1, b 2, c 2.
        weights = {"regression/suite/" + n: w for n, w in
                   zip("abc", [50, 49, 48])}
        ties = {
            "fixture": "set_tests_properties(regression/suite/a PROPERTIES "
                       "FIXTURES_CLEANUP db)\n"
                       "set_tests_properties(regression/suite/b PROPERTIES "
                       "FIXTURES_CLEANUP db)",
            "depends": "set_tests_properties(regression/suite/b PROPERTIES "
                       "DEPENDS regression/suite/a)",
            "lock": "set_tests_properties(regression/suite/a "
                    "regression/suite/b PROPERTIES RESOURCE_LOCK file)",
        }
        for kind, extra in ties.items():
            with self.subTest(kind):
                plan = self.plan(self.project("abc", extra), weights=weights)
                self.assertIn(["regression/suite/a", "regression/suite/b"],
                              plan["shards"])

    def test_dependency_outside_the_selection_is_an_error(self):
        extra = """
set_tests_properties(regression/suite/a PROPERTIES
  DEPENDS regression/other/outside)
"""
        with self.assertRaisesRegex(shards.PlanError,
                                    "regression/other/outside"):
            self.plan(self.project("abc", extra))


class Running(Project):
    def setUp(self):
        if ctest_version() < (3, 29):
            major, minor = ctest_version()
            self.fail(f"ctest {major}.{minor} has no --tests-from-file; the "
                      "shard jobs need 3.29 or newer")

    def test_ctest_runs_exactly_each_planned_list(self):
        inventory = self.project("abcde")
        plan = self.plan(inventory)
        directory = os.path.join(self.build, "plan")
        shards.write_plan(plan, directory)
        for index, expected in enumerate(plan["shards"], 1):
            listing = os.path.join(directory, f"shard-{index}.txt")
            shards.check_list(shards.load_inventory(inventory), listing)
            out = subprocess.run(
                ["ctest", "-N", "-L", "^suite/$", "--tests-from-file",
                 listing], cwd=self.build, capture_output=True, text=True,
                check=True).stdout
            self.assertEqual(re.findall(r"Test +#\d+: (\S+)", out), expected)

    def test_unknown_name_in_a_list_is_an_error(self):
        # ctest itself skips a name it does not know without a word.
        inventory = self.project("abc")
        listing = os.path.join(self.build, "list.txt")
        with open(listing, "w", encoding="utf-8") as f:
            f.write("regression/suite/a\nregression/suite/zz\n")
        with self.assertRaisesRegex(shards.PlanError, "regression/suite/zz"):
            shards.check_list(shards.load_inventory(inventory), listing)


class Aggregation(Project):
    """Shard evidence as the shard jobs publish it: the plan and the run's
    JUnit file, one directory per shard."""

    def evidence(self, names="abcde"):
        inventory = self.project(names)
        plan = self.plan(inventory)
        directory = os.path.join(self.build, "plan")
        shards.write_plan(plan, directory)
        root = os.path.join(self.build, "evidence")
        for index in range(1, len(plan["shards"]) + 1):
            shard = os.path.join(root, f"shard-{index}")
            os.makedirs(shard)
            shutil.copy(os.path.join(directory, "plan.json"), shard)
            subprocess.run(
                ["ctest", "-L", "^suite/$", "--tests-from-file",
                 os.path.join(directory, f"shard-{index}.txt"),
                 "--output-junit", os.path.join(shard, "junit.xml")],
                cwd=self.build, check=True, capture_output=True)
        return root, [os.path.join(root, d) for d in sorted(os.listdir(root))]

    def setUp(self):
        if ctest_version() < (3, 29):
            self.fail("ctest 3.29 or newer is needed")

    def test_complete_evidence_passes(self):
        _, dirs = self.evidence()
        self.assertEqual(shards.aggregate(dirs), [])

    def test_missing_shard_fails(self):
        _, dirs = self.evidence()
        self.assertIn("missing shard 2", shards.aggregate(dirs[:1]))

    def test_missing_junit_fails(self):
        _, dirs = self.evidence()
        os.remove(os.path.join(dirs[1], "junit.xml"))
        self.assertIn("shard 2 has no junit.xml", shards.aggregate(dirs))

    def test_test_left_out_of_a_run_fails(self):
        _, dirs = self.evidence()
        path = os.path.join(dirs[0], "junit.xml")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write(re.sub(r'<testcase name="regression/suite/a".*?</testcase>',
                           "", text, flags=re.S))
        self.assertIn("shard 1 did not run regression/suite/a",
                      shards.aggregate(dirs))

    def test_plans_that_differ_fail(self):
        _, dirs = self.evidence()
        path = os.path.join(dirs[1], "plan.json")
        with open(path, encoding="utf-8") as f:
            plan = json.load(f)
        plan["plan_hash"] = "0" * 64
        with open(path, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        self.assertIn("shard 2 ran another plan", shards.aggregate(dirs))

    def test_skipped_test_fails_the_aggregate(self):
        # A test that skips where the single job ran it (a capability lost
        # on one runner) must not pass unnoticed.
        _, dirs = self.evidence()
        path = os.path.join(dirs[0], "junit.xml")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        skipped = re.sub(
            r'(<testcase name="regression/suite/a"[^>]*)status="run">',
            r'\1status="notrun">', text)
        self.assertNotEqual(skipped, text)
        with open(path, "w", encoding="utf-8") as f:
            f.write(skipped)
        self.assertIn("shard 1 did not run regression/suite/a",
                      shards.aggregate(dirs))



class Weights(unittest.TestCase):
    """Weights are the median duration of each test over timing reports
    (regression_timing_report.py --json)."""

    def reports(self, runs):
        root = tempfile.mkdtemp(prefix="weights-")
        self.addCleanup(shutil.rmtree, root, True)
        paths = []
        for index, times in enumerate(runs):
            path = os.path.join(root, f"report-{index}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"tests": [{"name": n, "time": t}
                                     for n, t in times.items()],
                           "errors": []}, f)
            paths.append(path)
        return paths

    def test_median_over_runs(self):
        paths = self.reports([{"a": 1.0, "b": 9.0}, {"a": 3.0, "b": 7.0},
                              {"a": 2.0, "b": 8.0}])
        self.assertEqual(shards.weights(paths), {"a": 2.0, "b": 8.0})

    def test_test_missing_from_a_run_uses_the_others(self):
        paths = self.reports([{"a": 1.0, "b": 2.0}, {"a": 3.0}])
        self.assertEqual(shards.weights(paths), {"a": 2.0, "b": 2.0})

    def test_command_writes_the_snapshot_plan_reads(self):
        paths = self.reports([{"a": 1.0}, {"a": 3.0}])
        out = os.path.join(os.path.dirname(paths[0]), "weights.json")
        self.assertEqual(shards.main(["weights", "--out", out] + paths), 0)
        with open(out, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"a": 2.0})

    def test_report_with_errors_is_refused(self):
        paths = self.reports([{"a": 1.0}])
        with open(paths[0], encoding="utf-8") as f:
            data = json.load(f)
        data["errors"] = ["no result: b"]
        with open(paths[0], "w", encoding="utf-8") as f:
            json.dump(data, f)
        with self.assertRaisesRegex(shards.PlanError, "no result: b"):
            shards.weights(paths)


if __name__ == "__main__":
    unittest.main()
