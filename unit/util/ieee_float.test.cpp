#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <util/arith/ieee_float.h>

TEST_CASE("ieee float can handle 1", "[core][util][ieee_floatt]")
{
  int one = 1;
  double d_one = 1;
  ieee_floatt ieee_one(ieee_float_spect(52, 11));

  SECTION("Basic context")
  {
    REQUIRE(std::isnormal(d_one)); // Holds
  }

  SECTION("From double")
  {
    ieee_one.from_double(d_one);
    CAPTURE(
      ieee_one.get_exponent(), ieee_one.get_fraction(), ieee_one.get_sign());
    REQUIRE(std::isnormal(ieee_one.to_double())); // Holds
  }

  SECTION("From integer")
  {
    ieee_one.from_integer(one);
    CAPTURE(
      ieee_one.get_exponent(), ieee_one.get_fraction(), ieee_one.get_sign());
    REQUIRE(std::isnormal(ieee_one.to_double())); // Holds
  }
}

TEST_CASE("ieee float converts zero to double", "[core][util][ieee_floatt]")
{
  // Zero is not "normal" (isnormal(0.0) is false) but it must still convert
  // back to exactly 0.0 -- see #1037, where the interval domain mistook this
  // for a conversion failure.
  ieee_floatt ieee_zero(ieee_float_spect(52, 11));
  ieee_zero.from_integer(0);

  CAPTURE(
    ieee_zero.get_exponent(), ieee_zero.get_fraction(), ieee_zero.get_sign());

  REQUIRE(ieee_zero.is_zero());
  REQUIRE_FALSE(std::isnormal(ieee_zero.to_double()));
  REQUIRE(ieee_zero.to_double() == 0.0);
}

TEST_CASE("ieee float classifies infinities", "[core][util][ieee_floatt]")
{
  // #7320: the division-by-zero and overflow sections are the ones that bite;
  // the others pin the rest of the classification.
  const ieee_float_spect spec(52, 11);

  ieee_floatt one(spec);
  one.from_integer(1);
  REQUIRE(one.is_normal());

  SECTION("division by zero")
  {
    ieee_floatt zero(spec);
    zero.from_integer(0);

    ieee_floatt inf = one;
    inf /= zero;

    REQUIRE(inf.is_infinity());
    REQUIRE_FALSE(inf.is_normal());
  }

  SECTION("overflow")
  {
    ieee_floatt max(spec);
    max.make_fltmax();
    REQUIRE(max.is_normal());

    ieee_floatt two(spec);
    two.from_integer(2);

    ieee_floatt inf = max;
    inf *= two;

    REQUIRE(inf.is_infinity());
    REQUIRE_FALSE(inf.is_normal());
  }

  SECTION("explicit infinity and NaN")
  {
    ieee_floatt inf(spec);
    inf.make_plus_infinity();
    REQUIRE_FALSE(inf.is_normal());

    inf.make_minus_infinity();
    REQUIRE_FALSE(inf.is_normal());

    ieee_floatt nan(spec);
    nan.make_NaN();
    REQUIRE_FALSE(nan.is_normal());
  }

  SECTION("subnormal stays subnormal")
  {
    ieee_floatt min_normal(spec);
    min_normal.make_fltmin();
    REQUIRE(min_normal.is_normal());

    ieee_floatt two(spec);
    two.from_integer(2);

    ieee_floatt subnormal = min_normal;
    subnormal /= two;

    REQUIRE(subnormal.is_finite());
    REQUIRE_FALSE(subnormal.is_normal());
  }
}

TEST_CASE(
  "ieee float division is correctly rounded",
  "[core][util][ieee_floatt]")
{
  // #10172: a quotient just above a halfway point must not round as a tie.
  const std::pair<int, ieee_floatt::rounding_modet> modes[] = {
    {FE_TONEAREST, ieee_floatt::ROUND_TO_EVEN},
    {FE_TOWARDZERO, ieee_floatt::ROUND_TO_ZERO},
    {FE_UPWARD, ieee_floatt::ROUND_TO_PLUS_INF},
    {FE_DOWNWARD, ieee_floatt::ROUND_TO_MINUS_INF}};

  std::vector<std::pair<double, double>> operands;

  // k / (2^53 - c) has a long run of zeros after its 54th bit, so a quotient
  // truncated there lands on a halfway point; also with subnormal dividends.
  for (int k = 1; k <= 64; ++k)
    for (int c = 1; c <= 64; ++c)
    {
      const double b = 9007199254740992.0 - c;
      operands.emplace_back(k, b);
      operands.emplace_back(std::ldexp(k, -1074), std::ldexp(b, -100));
    }

  std::mt19937_64 rng(10172);
  for (unsigned i = 0; i < 20000; ++i)
  {
    // Every fourth operand is subnormal.
    uint64_t bits[2];
    for (uint64_t &b : bits)
    {
      b = rng();
      if (rng() % 4 == 0)
        b &= 0x800fffffffffffffULL;
    }
    double a;
    double b;
    std::memcpy(&a, &bits[0], sizeof a);
    std::memcpy(&b, &bits[1], sizeof b);
    if (!std::isnan(a) && !std::isnan(b))
      operands.emplace_back(a, b);
  }

  for (const auto &[a, b] : operands)
  {
    for (const auto &[host_mode, mode] : modes)
    {
      std::fesetround(host_mode);
      volatile double va = a;
      volatile double vb = b;
      const double expected = va / vb;
      std::fesetround(FE_TONEAREST);

      ieee_floatt x;
      ieee_floatt y;
      x.from_double(a);
      y.from_double(b);
      x.rounding_mode = mode;
      x /= y;

      CAPTURE(a, b, host_mode, expected, x.to_double());
      if (std::isnan(expected))
        REQUIRE(std::isnan(x.to_double()));
      else
      {
        REQUIRE(x.to_double() == expected);
        REQUIRE(std::signbit(x.to_double()) == std::signbit(expected));
      }
    }
  }
}

TEST_CASE(
  "ieee float rounds to integral in every mode",
  "[core][util][ieee_floatt]")
{
  const std::pair<int, ieee_floatt::rounding_modet> modes[] = {
    {FE_TONEAREST, ieee_floatt::ROUND_TO_EVEN},
    {FE_TOWARDZERO, ieee_floatt::ROUND_TO_ZERO},
    {FE_UPWARD, ieee_floatt::ROUND_TO_PLUS_INF},
    {FE_DOWNWARD, ieee_floatt::ROUND_TO_MINUS_INF}};

  std::vector<double> values;
  // Ties, values one ulp either side of a tie, and the edge of 2^52.
  for (int k = -64; k <= 64; ++k)
  {
    const double tie = k + 0.5;
    values.push_back(tie);
    values.push_back(std::nextafter(tie, -INFINITY));
    values.push_back(std::nextafter(tie, INFINITY));
    values.push_back(k + 0.25);
  }
  for (double d : {4503599627370495.5, 4503599627370496.0, 0.49999999999999994})
  {
    values.push_back(d);
    values.push_back(-d);
  }

  std::mt19937_64 rng(11956);
  for (unsigned i = 0; i < 20000; ++i)
  {
    uint64_t bits = rng();
    // Most values get a small exponent, so they have a fractional part.
    if (rng() % 4 != 0)
      bits = (bits & 0x800fffffffffffffULL) | ((1013 + (rng() % 40)) << 52);
    double d;
    std::memcpy(&d, &bits, sizeof d);
    if (!std::isnan(d))
      values.push_back(d);
  }

  for (const double d : values)
  {
    ieee_floatt x;
    x.from_double(d);

    for (const auto &[host_mode, mode] : modes)
    {
      std::fesetround(host_mode);
      volatile double vd = d;
      const double expected = std::nearbyint(vd);
      std::fesetround(FE_TONEAREST);

      x.rounding_mode = mode;
      const double got = x.round_to_integral().to_double();
      CAPTURE(d, host_mode, expected, got);
      REQUIRE(got == expected);
      REQUIRE(std::signbit(got) == std::signbit(expected));
    }

    x.rounding_mode = ieee_floatt::ROUND_TO_AWAY;
    const double got = x.round_to_integral().to_double();
    CAPTURE(d, std::round(d), got);
    REQUIRE(got == std::round(d));
    REQUIRE(std::signbit(got) == std::signbit(std::round(d)));
  }
}

TEST_CASE("ieee float packs NaN as a quiet NaN", "[core][util][ieee_floatt]")
{
  const ieee_float_spect single = ieee_float_spect::single_precision();
  const ieee_float_spect dbl = ieee_float_spect::double_precision();

  REQUIRE(ieee_floatt::NaN(single).pack() == BigInt(0x7fc00000));
  REQUIRE(ieee_floatt::NaN(dbl).pack() == BigInt(0x7ff8000000000000ULL));

  REQUIRE(ieee_floatt::NaN(ieee_float_spect(10, 5)).pack() == BigInt(0x7e00));
  REQUIRE(ieee_floatt::NaN(ieee_float_spect(7, 8)).pack() == BigInt(0x7fc0));

  ieee_floatt negative = ieee_floatt::NaN(single);
  negative.set_sign(true);
  REQUIRE(negative.pack() == BigInt(0xffc00000ULL));

  ieee_floatt round_trip(single);
  round_trip.unpack(BigInt(0x7fc00000));
  REQUIRE(round_trip.is_NaN());
}

TEST_CASE(
  "ieee float keeps an infinity across formats",
  "[core][util][ieee_floatt]")
{
  // #13881: arithmetic leaves the finite operand's fraction behind the flag.
  const auto mode = GENERATE(
    ieee_floatt::ROUND_TO_EVEN,
    ieee_floatt::ROUND_TO_AWAY,
    ieee_floatt::ROUND_TO_ZERO,
    ieee_floatt::ROUND_TO_PLUS_INF,
    ieee_floatt::ROUND_TO_MINUS_INF);
  const double x = GENERATE(1e300, -1e300);
  const double inf = std::numeric_limits<double>::infinity();
  const auto single = ieee_float_spect::single_precision();
  CAPTURE(mode, x);

  ieee_floatt value;
  ieee_floatt operand;
  value.from_double(x);

  SECTION("division by zero")
  {
    operand.from_double(0.0);
    value /= operand;
  }

  SECTION("multiplication by infinity")
  {
    operand.from_double(inf);
    value *= operand;
  }

  SECTION("addition of an infinity")
  {
    operand.from_double(std::copysign(inf, x));
    value += operand;
  }

  SECTION("subtraction of an infinity")
  {
    operand.from_double(-std::copysign(inf, x));
    value -= operand;
  }

  SECTION("overflow under round-to-nearest")
  {
    operand.from_double(1e300);
    value.rounding_mode = ieee_floatt::ROUND_TO_EVEN;
    value *= operand;
  }

  REQUIRE(value.is_infinity());
  value.rounding_mode = mode;
  value.change_spec(single);

  REQUIRE(value.is_infinity());
  REQUIRE(value.get_sign() == (x < 0));
  REQUIRE(value.spec == single);
}

TEST_CASE(
  "ieee float narrowing saturates a finite overflow",
  "[core][util][ieee_floatt]")
{
  ieee_floatt value;
  value.from_double(1e300);
  value.rounding_mode = ieee_floatt::ROUND_TO_ZERO;
  value.change_spec(ieee_float_spect::single_precision());

  REQUIRE(value.is_finite());
  REQUIRE(value.to_float() == std::numeric_limits<float>::max());
}
