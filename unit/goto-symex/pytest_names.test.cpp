#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <goto-symex/testgen/pytest.h>

TEST_CASE(
  "pytest parameter names drop every renaming suffix",
  "[testgen][pytest]")
{
  // A module-level input under --ir has no `!` level-0 part (#11175).
  CHECK(pytest_generator::clean_variable_name("py:h.py@x&0#1") == "x");
  CHECK(pytest_generator::clean_variable_name("x&0#1") == "x");
  CHECK(pytest_generator::clean_variable_name("py:h.py@F@f@n!0&0#2") == "n");
  CHECK(pytest_generator::clean_variable_name("c::main::count?1") == "count");
}
