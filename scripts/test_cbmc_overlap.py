#!/usr/bin/env python3
"""Self-test for cbmc_overlap.py.

Run: python3 scripts/test_cbmc_overlap.py
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cbmc_overlap import overlap  # pylint: disable=wrong-import-position

BASE = """\
int add(int a, int b)
{
  int result = a + b;
  return result;
}
"""


def measure(base, target, k=5):
    with tempfile.TemporaryDirectory() as b, \
         tempfile.TemporaryDirectory() as t:
        for root, text in ((b, base), (t, target)):
            with open(os.path.join(root, "f.cpp"), "w",
                      encoding="utf-8") as f:
                f.write(text)
        return overlap(b, t, k)


class OverlapTest(unittest.TestCase):

    def test_identical_code_is_shared(self):
        self.assertEqual(measure(BASE, BASE), (5, 5))

    def test_comments_and_layout_are_ignored(self):
        target = ("// moved here\nint add(int a,\n        int b) {\n"
                  "  /* sum */ int result = a + b; return result;\n}\n")
        self.assertEqual(measure(BASE, target), (4, 4))

    def test_comment_opener_in_string_keeps_later_lines(self):
        target = 'const char *o = "/*";\n' + BASE + "// */\n"
        self.assertEqual(measure(BASE, target), (5, 6))

    def test_stray_quote_keeps_later_lines(self):
        target = '#error don"t\n' + BASE + 'const char *s = "x";\n'
        self.assertEqual(measure(BASE, target), (5, 7))

    def test_unrelated_code_is_not_shared(self):
        target = "double scale(double x)\n{\n  return 2.0 * x;\n}\n"
        self.assertEqual(measure(BASE, target), (0, 4))

    def test_line_needs_most_tokens_shared(self):
        target = "int result = a + b; double d = f(x, y, z, w, v);\n"
        self.assertEqual(measure(BASE, target), (0, 1))

    def test_run_shorter_than_window_is_not_shared(self):
        self.assertEqual(measure("int a;\n", "int a;\n", k=5), (0, 1))

    def test_other_extensions_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "f.py"), "w", encoding="utf-8") as f:
                f.write(BASE)
            self.assertEqual(overlap(d, d, 5), (0, 0))


if __name__ == "__main__":
    unittest.main()
