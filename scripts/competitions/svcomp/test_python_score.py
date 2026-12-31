#!/usr/bin/env python3
"""Self-test. Run: python3 scripts/competitions/svcomp/test_python_score.py"""

import unittest
from xml.etree import ElementTree

import python_score


def result(block, runs):
    """A BenchExec 3.x result file for one task set, one <run> per task."""
    body = "".join(
        f'<run name="{name}.yml" expectedVerdict="{expected}">'
        f'<column title="status" value="{status}"/>'
        f'<column title="category" value="{category}"/></run>'
        for name, expected, status, category in runs
    )
    return ElementTree.fromstring(f'<result block="{block}">{body}</result>')


class TestRawScore(unittest.TestCase):
    def test_points_follow_the_competition_rules(self):
        cases = [
            ("true", "true", "correct", 2),
            ("false", "false(ZeroDivisionError)", "correct", 1),
            ("false", "true", "wrong", -32),
            ("true", "false(AssertionError)", "wrong", -16),
            ("false", "false(IndexError)", "correct-unconfirmed", 0),
            ("true", "TIMEOUT", "error", 0),
            ("true", "unknown", "unknown", 0),
        ]
        for expected, status, category, points in cases:
            self.assertEqual(python_score.raw_score(expected, status, category), points)


class TestNormalised(unittest.TestCase):
    def setUp(self):
        self.files = [
            result("Python.arithmetic.Type", [
                ("a", "true", "true", "correct"),
                ("b", "false", "unknown", "unknown"),
            ]),
            result("Python.arithmetic.Semantics", [
                ("c", "false", "false(ZeroDivisionError)", "correct"),
            ]),
            result("Python.arithmetic.SoftwareSystems-Boto3", [
                ("d", "true", "true", "correct"),
            ]),
            result("Python.arithmetic.SoftwareSystems-Vllm", [
                ("e", "true", "TIMEOUT", "error"),
                ("f", "true", "TIMEOUT", "error"),
                ("g", "true", "true", "correct"),
            ]),
        ]

    def test_each_category_weighs_its_subsets_equally(self):
        scores = python_score.score(self.files)
        self.assertEqual(scores["Type"], 1.0 * 2)
        self.assertEqual(scores["Semantics"], 1.0 * 1)
        # Boto3 mean 2, Vllm mean 2/3: their mean times the four cells.
        self.assertAlmostEqual(scores["SoftwareSystems"], (2 + 2 / 3) / 2 * 4)

    def test_overall_weighs_the_three_categories_equally(self):
        scores = python_score.score(self.files)
        per_cell = (1.0 + 1.0 + (2 + 2 / 3) / 2) / 3
        self.assertAlmostEqual(scores["Overall"], per_cell * 7)

    def test_a_file_without_a_python_block_is_ignored(self):
        combined = result("", [("a", "true", "true", "correct")])
        self.assertEqual(
            python_score.score(self.files + [combined]),
            python_score.score(self.files),
        )

    def test_counts_split_correct_and_wrong_by_verdict(self):
        counts = python_score.counts(self.files)
        self.assertEqual(counts["correct true"], 3)
        self.assertEqual(counts["correct false"], 1)
        self.assertEqual(counts["incorrect"], 0)
        self.assertEqual(counts["unknown"], 3)


if __name__ == "__main__":
    unittest.main()
