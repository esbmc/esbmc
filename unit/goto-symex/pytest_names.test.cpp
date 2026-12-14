#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <goto-symex/testgen/pytest.h>
#include <util/arith/ieee_float.h>
#include <cfloat>
#include <clocale>
#include <cstdlib>
#include <cstring>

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

namespace
{
ieee_floatt binary64(double d)
{
  ieee_floatt f(ieee_float_spect::double_precision());
  f.from_double(d);
  return f;
}

// strtod in the "C" locale reads a Python float literal's decimal forms.
double read_back(const std::string &text)
{
  char *end = nullptr;
  const double d = std::strtod(text.c_str(), &end);
  REQUIRE(end == text.c_str() + text.size());
  return d;
}

bool same_bits(double a, double b)
{
  return std::memcmp(&a, &b, sizeof a) == 0;
}
} // namespace

TEST_CASE(
  "pytest float literals read back as the same double",
  "[testgen][pytest]")
{
  std::setlocale(LC_NUMERIC, "C");
  for (const double d :
       {0x1.bffffffffffc0p-1,
        0.1,
        1.0,
        -0.0,
        -2.5,
        5e-324,
        DBL_MAX,
        1e16,
        1e300})
  {
    const std::string text =
      pytest_generator::python_float_literal(binary64(d));
    CAPTURE(text);
    // Without '.' or an exponent, Python reads an int, and -0 loses its sign.
    CHECK(text.find_first_of(".e") != std::string::npos);
    CHECK(same_bits(read_back(text), d));
  }

  ieee_floatt single(ieee_float_spect::single_precision());
  single.from_float(0.1f);
  const std::string text = pytest_generator::python_float_literal(single);
  CAPTURE(text);
  CHECK(same_bits(read_back(text), static_cast<double>(0.1f)));
  // The shortest binary32 form, 0.1, is another double in CPython.
  CHECK(text == "0.10000000149011612");
}

TEST_CASE("pytest float literals are Python float syntax", "[testgen][pytest]")
{
  CHECK(
    pytest_generator::python_float_literal(binary64(0x1.bffffffffffc0p-1)) ==
    "0.8749999999999929");
  CHECK(pytest_generator::python_float_literal(binary64(1.0)) == "1.0");
  CHECK(pytest_generator::python_float_literal(binary64(-0.0)) == "-0.0");
  CHECK(pytest_generator::python_float_literal(binary64(1e16)) == "1e+16");

  const ieee_float_spect spec = ieee_float_spect::double_precision();
  CHECK(
    pytest_generator::python_float_literal(ieee_floatt::NaN(spec)) ==
    "float('nan')");
  CHECK(
    pytest_generator::python_float_literal(ieee_floatt::plus_infinity(spec)) ==
    "float('inf')");
  CHECK(
    pytest_generator::python_float_literal(ieee_floatt::minus_infinity(spec)) ==
    "float('-inf')");
}

TEST_CASE(
  "pytest float literals of other widths keep the C form",
  "[testgen][pytest]")
{
  ieee_floatt quad = binary64(0.5);
  quad.change_spec(ieee_float_spect::quadruple_precision());
  REQUIRE(quad.spec == ieee_float_spect::quadruple_precision());
  CHECK(
    pytest_generator::python_float_literal(quad) == quad.to_ansi_c_string());
}
