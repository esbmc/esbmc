#!/usr/bin/env python3
"""Self-test. Run: python3 scripts/competitions/svcomp/test_stats_table.py"""

import re
import unittest
from xml.etree import ElementTree

import stats_table


def result(block, *runs):
    """A BenchExec result file for one task set, one (expected, status, category) per run."""
    body = "".join(f'<run name="t.yml" expectedVerdict="{expected}">'
                   f'<column title="status" value="{status}"/>'
                   f'<column title="category" value="{category}"/>'
                   '<column title="cputime" value="1800s"/></run>'
                   for expected, status, category in runs)
    return ElementTree.fromstring(f'<result block="{block}">{body}</result>')


SAFE = ("true", "true", "correct")
BUGGY = ("false", "false(unreach-call)", "correct")
TIMEOUT = ("true", "TIMEOUT", "error")


class TestCategoryOf(unittest.TestCase):

    def test_sets_count_where_svcomp_counts_them(self):
        cases = {
            "C.unreach-call.Arrays": "ReachSafety",
            "C.valid-memcleanup.Main": "MemSafety",
            "C.no-overflow.Concurrency": "Concurrency",
            "C.no-data-race.Concurrency": "Concurrency",
            "C.no-overflow.Juliet": "NoOverflows",
            "C.termination.SoftwareSystems-uthash": "SoftwareSystems",
            "C.no-data-race.Huawei-Concurrency-Challenges": "Demo",
            "Python.arithmetic.Type": "Type",
            "Python.data-lookup.SoftwareSystems-Boto3": "SoftwareSystems",
        }
        for block, category in cases.items():
            self.assertEqual(stats_table.category_of(block), category, block)


class TestKindOf(unittest.TestCase):

    def test_every_outcome_has_a_column(self):
        cases = [
            ("true", "correct", "Correct true"),
            ("false(valid-deref)", "correct", "Correct false"),
            ("true", "wrong", "Wrong true"),
            ("false(unreach-call)", "wrong", "Wrong false"),
            ("unknown", "unknown", "Unknown"),
            ("TIMEOUT (true)", "error", "Timeout"),
            ("OUT OF MEMORY", "error", "Out of memory"),
            ("SEGMENTATION FAULT", "error", "Error"),
        ]
        for status, outcome, kind in cases:
            self.assertEqual(stats_table.kind_of(status, outcome), kind)


class TestReport(unittest.TestCase):

    def setUp(self):
        self.lines = stats_table.report([
            result("C.unreach-call.Arrays", SAFE, TIMEOUT, TIMEOUT, TIMEOUT),
            result("C.unreach-call.Loops", BUGGY, BUGGY),
            result("C.no-overflow.Main", ("false", "true", "wrong"), SAFE),
            result("C.unreach-call.Huawei-Concurrency-Challenges", SAFE),
        ]).splitlines()

    def cells(self, label):
        line, = [l for l in self.lines if re.match(rf"\s*{re.escape(label)}\s", l)]
        return line.split(label)[1].split()

    def test_totals_keep_the_raw_score(self):
        # sv_comp_history.py plots the first line of this shape.
        score = next(line for line in self.lines if "Score:" in line)
        self.assertEqual(score.split(), ["Score:", "-24", "(max:", "15)"])
        self.assertEqual(self.lines[0].split(), ["Statistics:", "9", "Files"])

    def test_set_row(self):
        self.assertEqual(self.cells("unreach-call.Arrays"),
                         ["4", "4/0", "1", "0", "0", "0", "0", "3", "0", "0", "2", "2.0"])

    def test_category_weighs_its_sets_the_same(self):
        # (2/4 + 2/2) / 2 * 6
        self.assertEqual(self.cells("C ReachSafety")[-2], "4")

    def test_overall_weighs_its_categories_the_same_and_leaves_out_demo(self):
        # (4.5/6 - 30/2) / 2 * 8
        overall = self.cells("C Overall")
        self.assertEqual((overall[0], overall[-2]), ("8", "-57"))

    def test_false_overall_ignores_true_answers(self):
        # ((0/4 + 2/2) / 2 + 0/2) / 2 * 8
        row = self.cells("C FalseOverall")
        self.assertEqual((row[2], row[4], row[-2]), ("-", "-", "2"))


class TestInput(unittest.TestCase):

    def test_a_set_without_runs_is_an_error(self):
        # A restarted benchexec leaves these; the totals would silently be short.
        with self.assertRaisesRegex(ValueError, "C.valid-memsafety.Heap"):
            stats_table.report([result("C.valid-memsafety.Heap")])

    def test_the_file_of_a_whole_run_set_is_skipped(self):
        whole = result("", SAFE)
        self.assertEqual(stats_table.runs([whole, result("C.unreach-call.Heap", SAFE)])[1:], [])


if __name__ == "__main__":
    unittest.main()
