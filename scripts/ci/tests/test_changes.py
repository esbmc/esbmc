"""Which PR jobs a set of changed paths selects."""

import ci_fixture  # pylint: disable=unused-import
import unittest

import ci_changes


class ChangesTest(unittest.TestCase):

    def check(self, paths, code, rust):
        self.assertEqual(ci_changes.affected(paths), {"code": code, "rust": rust}, paths)

    def test_documentation_runs_neither(self):
        self.check(["docs/ci/linux-regression.md", "website/a.png", "src/solvers/README.md"], False,
                   False)

    def test_unrelated_code_skips_rust(self):
        for path in ("src/python-frontend/models/esbmc.py", "src/cpp/library/vector",
                     "regression/esbmc/a/main.c", "unit/util/a.test.cpp"):
            self.check([path], True, False)

    def test_shared_or_unknown_code_runs_rust(self):
        for path in ("src/goto-symex/a.cpp", "src/rust-frontend/driver.rs",
                     "regression/rust-frontend/a/main.rs", "regression/testing_tool.py",
                     "CMakeLists.txt", "scripts/build.sh", ".github/workflows/ci-pull-request.yml",
                     "new-directory/file"):
            self.check([path], True, True)

    def test_one_relevant_path_is_enough(self):
        self.check(["docs/a.md", "unit/a.cpp", "src/irep2/a.cpp"], True, True)

    def test_an_empty_list_runs_everything(self):
        self.check([], True, True)


if __name__ == "__main__":
    unittest.main()
