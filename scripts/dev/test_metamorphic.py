#!/usr/bin/env python3
"""Checks that metamorphic.py's rewrites keep a program's meaning: each variant
of the program below, compiled by clang, must exit with the original's status."""
import os
import shutil
import subprocess
import tempfile
import unittest

import metamorphic

CLANG = shutil.which("clang")

SOURCE = b"""#include <stddef.h>
#define NEXT(f) (f + 1)
typedef int number;
struct point { int x; };
int counter = 3;
number table[] = {1, 2, 3};
struct point origin = {.x = 4};
int twice(int counter) { return 2 * counter; }
int bump(void)
{
  counter = NEXT(counter);
  return twice(counter);
}
int (*chosen)(void) = bump;
int main(void) { return chosen() + table[2] + origin.x + twice(1); }
"""


@unittest.skipUnless(CLANG, "needs clang")
class Rewrites(unittest.TestCase):

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = work.name

    def write(self, name, text):
        path = os.path.join(self.work, name)
        with open(path, "wb") as f:
            f.write(text)
        return path

    def parse(self, text):
        return metamorphic.parse(CLANG, [self.write("main.c", text)])

    def status(self, texts):
        paths = [self.write(f"part{i}.c", text) for i, text in enumerate(texts)]
        program = os.path.join(self.work, "program")
        subprocess.run([CLANG, "-w", "-o", program] + paths, check=True)
        return subprocess.run([program], check=False).returncode

    def test_variants_keep_the_exit_status(self):
        program = self.parse(SOURCE)
        self.assertEqual(self.status([SOURCE]), 17)
        for name, rewrite in metamorphic.REWRITES.items():
            with self.subTest(name):
                texts = rewrite(program)
                self.assertNotEqual(texts, [SOURCE])
                self.assertEqual(self.status(texts), 17)

    def test_rename_leaves_the_shadowing_parameter(self):
        renamed = metamorphic.rewrite_rename(self.parse(SOURCE))[0]
        self.assertIn(b"esbmc_mm_twice(int counter) { return 2 * counter; }", renamed)
        self.assertIn(b"NEXT(esbmc_mm_counter)", renamed)

    def test_reverse_changes_the_order(self):
        text = metamorphic.rewrite_reverse(self.parse(SOURCE))[0]
        self.assertLess(text.index(b"int main(void) {"), text.index(b"int counter = 3;"))

    def test_split_refuses_a_static_name(self):
        program = self.parse(SOURCE.replace(b"int counter = 3", b"static int counter = 3"))
        with self.assertRaises(metamorphic.Skip):
            metamorphic.rewrite_split(program)


if __name__ == "__main__":
    unittest.main()
