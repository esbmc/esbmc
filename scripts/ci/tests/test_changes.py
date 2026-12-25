"""Which PR jobs a set of changed paths selects."""

import ci_fixture  # pylint: disable=unused-import
import unittest

import ci_changes
import ci_selection


class ChangesTest(unittest.TestCase):

    def check(self, paths, code, rust, scope="all"):
        self.assertEqual(ci_changes.affected(paths), {
            "code": code,
            "build": code and scope != "rust",
            "rust": rust,
            "scope": scope
        }, paths)

    def test_documentation_runs_neither(self):
        self.check(["docs/ci/linux-regression.md", "website/a.png", "src/solvers/README.md"], False,
                   False)

    def test_unrelated_code_skips_rust(self):
        for path in ("src/cpp/library/vector", "regression/esbmc/a/main.c", "unit/util/a.test.cpp"):
            self.check([path], True, False)
        self.check(["src/python-frontend/models/esbmc.py"], True, False, "python")

    def test_only_python_paths_narrow_the_regression(self):
        self.check([
            "src/python-frontend/a.cpp", "regression/python/a/main.py",
            "regression/numpy/a/main.py", "unit/python-frontend/a.cpp", "docs/a.md"
        ], True, False, "python")
        for other in ("src/util/a.cpp", "regression/esbmc/a/main.c",
                      "regression/witnesses/a/main.py", "scripts/ci/ci_selection.py"):
            self.assertEqual(
                ci_changes.affected(["src/python-frontend/a.cpp", other])["scope"], "all", other)

    def test_every_python_suite_of_the_planner_is_known(self):
        for suite in ("python/", "numpy/", ci_selection.INTENSIVE_LABEL,
                      *ci_selection.PYTHON_BENCHMARK_LABELS):
            self.check([f"regression/{suite}a/main.py"], True, False, "python")

    def test_only_rust_paths_skip_the_build(self):
        rust = ["src/rust-frontend/driver.rs", "regression/rust-frontend/a/main.rs",
                "unit/rust-frontend/a.test.cpp"]
        self.check(rust + ["docs/a.md"], True, True, "rust")
        for other in ("src/irep2/a.cpp", "src/python-frontend/a.cpp", "regression/CMakeLists.txt",
                      ".github/workflows/ci-pull-request.yml"):
            self.check(rust + [other], True, True)

    def test_shared_or_unknown_code_runs_rust(self):
        for path in ("src/goto-symex/a.cpp", "regression/testing_tool.py", "CMakeLists.txt",
                     "scripts/build.sh", ".github/workflows/ci-pull-request.yml",
                     "new-directory/file"):
            self.check([path], True, True)

    def test_one_relevant_path_is_enough(self):
        self.check(["docs/a.md", "unit/a.cpp", "src/irep2/a.cpp"], True, True)

    def test_an_empty_list_runs_everything(self):
        self.check([], True, True)


if __name__ == "__main__":
    unittest.main()
