#include <python-frontend/math/convert_float_literal.h>
#include <python-frontend/math/parse_float.h>
#include <python-frontend/type/type_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/arith/ieee_float.h>
#include <util/irep/std_types.h>

void convert_float_literal(const std::string &src, exprt &dest)
{
  BigInt significand;
  BigInt exponent;
  bool is_float;
  bool is_long;
  unsigned base;

  parse_float(src, significand, exponent, base, is_float, is_long);

  dest = exprt("constant");

  dest.cformat(src);

  if (is_float)
  {
    dest.type() = float_type();
    type_utils::set_cpp_type(dest.type(), "float");
  }
  else if (is_long)
  {
    dest.type() = long_double_type();
    type_utils::set_cpp_type(dest.type(), "long_double");
  }
  else
  {
    dest.type() = double_type();
    type_utils::set_cpp_type(dest.type(), "double");
  }

  if (config.ansi_c.use_fixed_for_float)
  {
    unsigned width = atoi(dest.type().width().c_str());
    unsigned fraction_bits;
    const std::string &integer_bits = dest.type().integer_bits().as_string();

    if (integer_bits.empty())
      fraction_bits = width / 2;
    else
      fraction_bits = width - atoi(integer_bits.c_str());

    BigInt factor = BigInt(1) << fraction_bits;
    BigInt value = significand * factor;

    if (value != 0)
    {
      if (exponent < 0)
        value /= power(base, -exponent);
      else
      {
        value *= power(base, exponent);

        if (value >= power(2, width - 1))
        {
          // saturate: use "biggest value"
          value = power(2, width - 1) - 1;
        }
        else if (value <= -power(2, width - 1) - 1)
        {
          // saturate: use "smallest value"
          value = -power(2, width - 1);
        }
      }
    }

    dest.value(integer2binary(value, width));
  }
  else
  {
    ieee_floatt a;

    a.spec = to_floatbv_type(dest.type());

    if (base == 10)
      a.from_base10(significand, exponent);
    else if (base == 2) // hex
      a.build(significand, exponent);
    else
      assert(false);

    // A folded -0.0 loses its sign in the integer significand.
    if (a.is_zero() && src.front() == '-')
      a.negate();

    dest.value(integer2binary(a.pack(), a.spec.width()));
  }
}

std::optional<ieee_floatt>
nonfinite_float_from_spelling(const std::string &spelling)
{
  ieee_floatt f(ieee_float_spect::double_precision());

  if (spelling == "nan")
    f.make_NaN();
  else if (
    spelling == "inf" || spelling == "+inf" || spelling == "infinity" ||
    spelling == "+infinity")
    f.make_plus_infinity();
  else if (spelling == "-inf" || spelling == "-infinity")
    f.make_minus_infinity();
  else
    return std::nullopt;

  return f;
}
