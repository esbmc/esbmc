"""ENABLE_<X>_FRONTEND reaches only the targets that link esbmc_frontends."""

from pathlib import Path
import re
import unittest

SRC = Path(__file__).resolve().parents[3] / "src"
MACRO = re.compile(r"^\s*#.*\bENABLE_(SOLIDITY|JIMPLE|PYTHON|LD)_FRONTEND\b", re.MULTILINE)


class FrontendMacroTest(unittest.TestCase):

    def test_only_targets_with_the_definitions_test_them(self):
        # Elsewhere the #ifdef would be false in every build.
        users = {
            path.relative_to(SRC).parts[0]
            for path in SRC.rglob("*") if path.suffix in (".h", ".hpp", ".c", ".cpp")
            and MACRO.search(path.read_text(encoding="utf-8", errors="replace"))
        }
        self.assertEqual(users, {"esbmc", "c2goto"})


if __name__ == "__main__":
    unittest.main()
