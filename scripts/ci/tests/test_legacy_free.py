"""scripts/irep2-migration/check_legacy_free.sh: which spellings it rejects."""

from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "irep2-migration/check_legacy_free.sh"


class LegacyFreeTest(unittest.TestCase):

    def check(self, line):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "a.cpp").write_text(line + "\n", encoding="utf-8")
            return subprocess.run([SCRIPT, root], capture_output=True, check=False).returncode

    def test_pointer_analysis_is_clean(self):
        result = subprocess.run([SCRIPT], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_legacy_uses_fail(self):
        for line in ("exprt e;", "const struct_typet &s = t;", "const irept &a = b;", "codet c;",
                     "code_assignt a;", "struct_union_typet::componentt c;",
                     "auto t = sym->get_type();", "auto v = sym.get_value();",
                     "auto e = symbol_expr(sym);", "migrate_expr(a, b);",
                     "auto t = migrate_type_back(u);", "migrate_namespace_lookup = &ns;",
                     "#include <util/irep/std_expr.h>"):
            with self.subTest(line=line):
                self.assertEqual(self.check(line), 1)

    def test_irep2_uses_pass(self):
        for line in ("expr2tc e;", "const struct_type2t &s = t;", "to_code_assign2t(c);",
                     "auto t = sym->get_type2();", "auto v = sym.get_value2();",
                     "value_sets.get_value_set(e, s);", "auto e = symbol_expr2tc(sym);",
                     "irep_idt id;", "#include <util/irep/location.h>"):
            with self.subTest(line=line):
                self.assertEqual(self.check(line), 0)

    def test_missing_directory_is_an_error(self):
        result = subprocess.run([SCRIPT, "/nonexistent"], capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
