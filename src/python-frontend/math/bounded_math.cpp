#include <python-frontend/math/bounded_math.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/arith/ieee_float.h>
#include <util/arith/transcendental.h>
#include <util/irep/migrate.h>
#include <util/lang/c_types.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <numbers>
#include <optional>
#include <set>

namespace python_frontend
{
exprt is_nan(const exprt &x)
{
  expr2tc x2;
  migrate_expr(x, x2);
  return migrate_expr_back(isnan2tc(x2));
}

exprt sign_bit(const exprt &x)
{
  expr2tc x2;
  migrate_expr(x, x2);
  return migrate_expr_back(typecast2tc(get_bool_type(), signbit2tc(x2)));
}

exprt number(double value)
{
  return from_double(value, double_type());
}

exprt ieee_op(const irep_idt &op, const exprt &a, const exprt &b)
{
  exprt result(op, double_type());
  result.copy_to_operands(a, b);
  result.add("rounding_mode") =
    symbol_exprt("c:@__ESBMC_rounding_mode", int_type());
  return result;
}
} // namespace python_frontend

using python_frontend::ieee_op;
using python_frontend::is_nan;
using python_frontend::number;
using python_frontend::sign_bit;

namespace
{
const double inf = INFINITY;

exprt between(const exprt &value, double low, double high)
{
  return and_exprt(
    binary_relation_exprt(value, ">=", from_double(low, double_type())),
    binary_relation_exprt(value, "<=", from_double(high, double_type())));
}

// An exact value at a signed zero, where the bounds cannot keep the sign.
exprt at_zero(const std::string &function, const exprt &x)
{
  static const std::set<std::string> one = {
    "exp", "exp2", "cos", "cosh", "erfc"};
  if (one.contains(function))
    return from_double(1.0, double_type());
  if (transcendental::keeps_signed_zero(function))
    return x;
  return nil_exprt();
}

exprt is_infinite(const exprt &x)
{
  expr2tc x2;
  migrate_expr(x, x2);
  return migrate_expr_back(isinf2tc(x2));
}

exprt abs_value(const exprt &x)
{
  expr2tc x2;
  migrate_expr(x, x2);
  return migrate_expr_back(abs2tc(x2->type, x2));
}

expr2tc number2(double value)
{
  return from_double(value, double_type2());
}

expr2tc finite(const expr2tc &x)
{
  return not2tc(or2tc(isnan2tc(x), isinf2tc(x)));
}

// x rounded to an integral value in the IEEE rounding mode `mode`.
expr2tc rounded(const expr2tc &x, ieee_floatt::rounding_modet mode)
{
  return nearbyint2tc(
    x->type, x, constant_int2tc(get_int32_type(), BigInt(mode)));
}

expr2tc is_integral(const expr2tc &x)
{
  return and2tc(
    finite(x), equality2tc(rounded(x, ieee_floatt::ROUND_TO_ZERO), x));
}

expr2tc half_of(const expr2tc &x)
{
  return ieee_div2tc(
    double_type2(), x, number2(2.0), python_expr::rounding_mode());
}

// floor(x) is even; x finite, below 2^53 in magnitude.
expr2tc even_floor(const expr2tc &x)
{
  return is_integral(half_of(rounded(x, ieee_floatt::ROUND_TO_MINUS_INF)));
}

// c with the sign of y, as C's copysign; y may be a signed zero.
exprt with_sign_of(double c, const exprt &y)
{
  return if_exprt(sign_bit(y), number(-c), number(c));
}

// A constant of arctan2 widened by a relative 2^-48 on each side, more than
// any implementation's rounding.
double below(double c)
{
  return c * (1 - 0x1p-48);
}

double above(double c)
{
  return c * (1 + 0x1p-48);
}

exprt arithmetic(const irep_idt &op, const exprt &a, const exprt &b)
{
  exprt result(op, double_type());
  result.copy_to_operands(a, b);
  return result;
}

exprt between(const exprt &value, const exprt &low, const exprt &high)
{
  return and_exprt(
    binary_relation_exprt(value, ">=", low),
    binary_relation_exprt(value, "<=", high));
}

// Where math.* raises "math domain error": outside the domain, at a pole, or
// at an infinity of a periodic function.
exprt domain_error(const std::string &function, const exprt &x)
{
  const transcendental::domain domain = transcendental::domain_of(function);
  exprt::operandst outside = {not_exprt(between(x, domain.low, domain.high))};
  for (double pole : domain.poles)
    outside.push_back(equality_exprt(x, from_double(pole, double_type())));
  if (domain.periodic)
    outside.push_back(is_infinite(x));
  return and_exprt(not_exprt(is_nan(x)), or_exprt(outside));
}

// The powers every implementation computes exactly: an integral result of
// an integral base below 2^53, a power of two that stays normal, a square
// root whose square is exactly the base, and the special values C99 F.9.4.4
// fixes.
bool exact_power(double x, double y, double value)
{
  if (!std::isfinite(value) || value == 0.0 || y == 0.0 || x == 1.0 || y == 1.0)
    return true;
  if (y == 0.5)
    return std::fma(value, value, -x) == 0.0;
  if (!std::isfinite(x) || !std::isfinite(y) || y != std::floor(y))
    return false;
  int exponent = 0;
  const bool power_of_two = std::frexp(std::fabs(x), &exponent) == 0.5;
  if (power_of_two)
    return std::fabs(value) >= DBL_MIN;
  return x == std::floor(x) && y > 0 && std::fabs(value) <= 0x1p53;
}

// The value of a number literal, int or float, possibly cast to double.
std::optional<double> literal_double(const exprt &e)
{
  if (e.id() == "typecast")
    return literal_double(e.op0());
  if (e.id() == "unary-")
  {
    const std::optional<double> operand = literal_double(e.op0());
    return operand ? std::optional<double>(-*operand) : std::nullopt;
  }
  const exprt &x = e;
  if (!x.is_constant())
    return std::nullopt;
  const type2tc type = migrate_type(x.type());
  if (is_floatbv_type(type))
    return ieee_floatt(to_constant_expr(x)).to_double();
  BigInt value;
  if (
    (is_signedbv_type(type) || is_unsignedbv_type(type)) &&
    !to_integer(x, value))
    return value.to_int64();
  return std::nullopt;
}

expr2tc odd_integer(const expr2tc &y)
{
  return and2tc(is_integral(y), not2tc(is_integral(half_of(y))));
}

expr2tc multiply(const expr2tc &a, const expr2tc &b)
{
  return ieee_mul2tc(double_type2(), a, b, python_expr::rounding_mode());
}

// Whether a * b rounds to `product` exactly, by fma(a, b, -product) == 0.
expr2tc
exact_product(const expr2tc &a, const expr2tc &b, const expr2tc &product)
{
  const expr2tc residual = ieee_fma2tc(
    a->type,
    a,
    b,
    neg2tc(product->type, product),
    python_expr::rounding_mode());
  return equality2tc(residual, gen_zero(residual->type));
}

expr2tc negated(const expr2tc &x)
{
  return neg2tc(double_type2(), x);
}

expr2tc less(const expr2tc &a, double b)
{
  return lessthan2tc(a, number2(b));
}

expr2tc greater(const expr2tc &a, double b)
{
  return greaterthan2tc(a, number2(b));
}

expr2tc equal(const expr2tc &a, double b)
{
  return equality2tc(a, number2(b));
}

expr2tc choose(const expr2tc &cond, const expr2tc &then_, const expr2tc &else_)
{
  return if2tc(double_type2(), cond, then_, else_);
}

expr2tc choose(const expr2tc &cond, double then_, double else_)
{
  return choose(cond, number2(then_), number2(else_));
}

exprt less(const exprt &a, double b)
{
  return binary_relation_exprt(a, "<", number(b));
}

exprt greater(const exprt &a, double b)
{
  return binary_relation_exprt(a, ">", number(b));
}

// The exponent e of a >= 0 written m * 2^e with m in [0.5, 1), from its bits;
// `low` asks for the bound below a subnormal's, `high` for the one above.
expr2tc binary_exponent(const expr2tc &a, bool high)
{
  const expr2tc bits = bitcast2tc(get_uint64_type(), a);
  const expr2tc biased = typecast2tc(
    get_int64_type(),
    lshr2tc(get_uint64_type(), bits, constant_int2tc(get_uint64_type(), 52)));
  const expr2tc normal = sub2tc(
    get_int64_type(),
    biased,
    constant_int2tc(get_int64_type(), high ? 1022 : 1023));
  const expr2tc subnormal =
    constant_int2tc(get_int64_type(), high ? BigInt(-1021) : BigInt(-1075));
  const expr2tc exponent = if2tc(
    get_int64_type(),
    equality2tc(biased, constant_int2tc(get_int64_type(), 0)),
    subnormal,
    normal);
  return typecast2tc(double_type2(), exponent);
}

expr2tc power_infinite_exponent(const expr2tc &x, const expr2tc &y)
{
  const expr2tc ax = abs2tc(x->type, x);
  return choose(
    equal(ax, 1.0),
    number2(1.0),
    choose(equality2tc(less(ax, 1.0), greater(y, 0.0)), 0.0, inf));
}

expr2tc
power_infinite_base(const expr2tc &x, const expr2tc &y, const expr2tc &odd)
{
  const expr2tc positive_y = greater(y, 0.0);
  return choose(
    greater(x, 0.0),
    choose(positive_y, inf, 0.0),
    choose(positive_y, choose(odd, -inf, inf), choose(odd, -0.0, 0.0)));
}

expr2tc power_zero_base(const expr2tc &x, const expr2tc &y, const expr2tc &odd)
{
  const expr2tc negative = typecast2tc(get_bool_type(), signbit2tc(x));
  return choose(
    greater(y, 0.0),
    choose(odd, x, number2(0.0)),
    choose(odd, choose(negative, -inf, inf), number2(inf)));
}

// a^y overflows for a >= 1 < y once y * e_low >= 1025, and cannot while
// y * e_high <= 1022, where 2^(e_low - 1) <= a < 2^e_high; likewise for
// a < 1 and y < 0 with (1 / a)^-y.
expr2tc power_overflow(const expr2tc &a, const expr2tc &y, const expr2tc &m)
{
  const expr2tc high = binary_exponent(a, true);
  const expr2tc low = binary_exponent(a, false);
  const expr2tc low_minus_one = ieee_sub2tc(
    double_type2(), low, number2(1.0), python_expr::rounding_mode());
  const expr2tc neg_y = negated(y);
  const expr2tc grows =
    and2tc(greaterthanequal2tc(a, number2(1.0)), greater(y, 0.0));
  const expr2tc shrinks = and2tc(less(a, 1.0), less(y, 0.0));
  const expr2tc safe = or2tc(
    and2tc(grows, lessthanequal2tc(multiply(y, high), number2(1022.0))),
    and2tc(
      shrinks,
      lessthanequal2tc(multiply(neg_y, negated(low)), number2(1022.0))));
  const expr2tc sure = or2tc(
    and2tc(
      grows, greaterthanequal2tc(multiply(y, low_minus_one), number2(1025.0))),
    and2tc(
      shrinks,
      greaterthanequal2tc(multiply(neg_y, negated(high)), number2(1025.0))));
  return and2tc(
    or2tc(not2tc(safe), finite(m)), or2tc(not2tc(sure), isinf2tc(m)));
}

// m within the library's ulps of `product`, which rounded `steps` times,
// while the product stays normal.
expr2tc relative_to(const expr2tc &product, const expr2tc &m, int steps)
{
  const double tolerance =
    ((2.0 * steps) + (2.0 * transcendental::max_ulps()) + 4.0) * 0x1p-53;
  const expr2tc normal = and2tc(
    greaterthanequal2tc(product, number2(0x1p-1000)),
    lessthanequal2tc(product, number2(0x1p1000)));
  const expr2tc radius = multiply(product, number2(tolerance));
  const expr2tc rm = python_expr::rounding_mode();
  return or2tc(
    not2tc(normal),
    and2tc(
      greaterthanequal2tc(m, ieee_sub2tc(double_type2(), product, radius, rm)),
      lessthanequal2tc(m, ieee_add2tc(double_type2(), product, radius, rm))));
}

// A literal exponent of 1 keeps |x|; 0.5 is sqrt and 2..8 in magnitude the
// product (its reciprocal for a negative one), within the ulps of the
// library plus the product's own rounding while the product stays normal.
expr2tc power_literal_exponent(
  const expr2tc &a,
  const std::optional<double> &literal,
  const expr2tc &m)
{
  if (!literal)
    return gen_true_expr();
  const double exponent = *literal;
  if (exponent == 1.0)
    return equality2tc(m, a);
  const expr2tc rm = python_expr::rounding_mode();
  if (exponent == 0.5)
    return relative_to(ieee_sqrt2tc(double_type2(), a, rm), m, 1);
  if (
    exponent != std::floor(exponent) || std::fabs(exponent) < 2 ||
    std::fabs(exponent) > 8)
    return gen_true_expr();
  const int steps = static_cast<int>(std::fabs(exponent));
  expr2tc product = a;
  std::vector<expr2tc> factors_exact;
  for (int k = 1; k < steps; ++k)
  {
    const expr2tc next = multiply(product, a);
    factors_exact.push_back(exact_product(product, a, next));
    product = next;
  }
  if (exponent < 0)
    return relative_to(
      ieee_div2tc(double_type2(), number2(1.0), product, rm), m, steps);
  // Every implementation returns a product it can represent exactly.
  const expr2tc exact = conjunction(factors_exact);
  return or2tc(
    and2tc(exact, equality2tc(m, product)),
    and2tc(not2tc(exact), relative_to(product, m, steps)));
}
} // namespace

bounded_math::bounded_math(
  python_converter &converter,
  const nlohmann::json &call)
  : converter_(converter), call_(call)
{
}

bool bounded_math::is_bounded(const std::string &function)
{
  return transcendental::is_bounded(function);
}

bool bounded_math::is_bounded_binary(const std::string &function)
{
  return transcendental::is_bounded_binary(function);
}

bool bounded_math::has_runtime_model(const std::string &function)
{
  return (is_bounded(function) &&
          !transcendental::cpython_implements(function)) ||
         function == "sqrt";
}

double bounded_math::host_value(const std::string &function, double x)
{
  return transcendental::host_value(function, x);
}

bool bounded_math::outside_domain(const std::string &function, double x)
{
  const transcendental::domain domain = transcendental::domain_of(function);
  return !(x >= domain.low && x <= domain.high) ||
         std::find(domain.poles.begin(), domain.poles.end(), x) !=
           domain.poles.end();
}

exprt bounded_math::literal(const std::string &function, double x)
{
  const transcendental::interval result = transcendental::at(function, x);
  if (result.low == result.high || std::isnan(result.low))
    return from_double(result.low, double_type());
  return within(result.low, result.high);
}

exprt bounded_math::runtime(
  const std::string &function,
  const exprt &x,
  math_module module)
{
  const exprt argument = read_once(x);
  if (function == "sqrt")
    return converter_.get_math_handler().handle_sqrt(argument, call_);
  if (transcendental::cpython_implements(function))
    return gamma_family(function, argument);
  const exprt value =
    special_cases(function, argument, bounded_call(function, argument, module));
  if (module == math_module::math)
    raise_math_errors(function, argument, value);
  return value;
}

exprt bounded_math::binary(
  const std::string &function,
  const exprt &a,
  const exprt &b,
  math_module module)
{
  if (function == "pow")
    return power(a, b, module);
  const exprt x = read_once(a);
  const exprt y = read_once(b);
  if (x.is_constant() && y.is_constant())
  {
    const double first = ieee_floatt(to_constant_expr(x)).to_double();
    const double second = ieee_floatt(to_constant_expr(y)).to_double();
    const double value = transcendental::host_value(function, first, second);
    // A zero, infinite or NaN argument gives a value C99 F.9 fixes exactly.
    const bool special = first == 0.0 || second == 0.0 ||
                         !std::isfinite(first) || !std::isfinite(second);
    const transcendental::interval result =
      module == math_module::math || special
        ? transcendental::interval{value, value}
        : transcendental::within_ulps(value);
    return result.low == result.high || std::isnan(result.low)
             ? number(result.low)
             : within(result.low, result.high);
  }
  return function == "hypot" ? hypot(x, y) : arctan2(x, y);
}

// pow(x, y) of math.pow (raising Python's errors) or numpy.power: the
// special values of C99 F.9.4.4 are exact, and otherwise the result has the
// sign an odd integral exponent gives a negative base, and the magnitude
// power_magnitude bounds.
exprt bounded_math::power(const exprt &a, const exprt &b, math_module module)
{
  const exprt base_value = read_once(a);
  const exprt exponent_value = read_once(b);
  const std::optional<double> base = literal_double(base_value);
  const std::optional<double> exponent = literal_double(exponent_value);
  if (base && exponent)
    return constant_power(*base, *exponent, module);
  const expr2tc x = migrate_expr(base_value);
  const expr2tc y = migrate_expr(exponent_value);
  const expr2tc odd = odd_integer(y);
  const expr2tc domain = and2tc(
    and2tc(less(x, 0.0), finite(x)), and2tc(finite(y), not2tc(is_integral(y))));
  const expr2tc regular = and2tc(
    and2tc(finite(x), finite(y)),
    and2tc(
      and2tc(not2tc(equal(x, 0.0)), not2tc(equal(y, 0.0))),
      and2tc(not2tc(equal(x, 1.0)), not2tc(domain))));
  const expr2tc magnitude =
    power_magnitude(abs2tc(x->type, x), y, exponent, regular);
  const expr2tc general =
    choose(and2tc(less(x, 0.0), odd), negated(magnitude), magnitude);
  const expr2tc result = choose(
    or2tc(equal(y, 0.0), equal(x, 1.0)),
    number2(1.0),
    choose(
      or2tc(isnan2tc(x), isnan2tc(y)),
      number2(NAN),
      choose(
        isinf2tc(y),
        power_infinite_exponent(x, y),
        choose(
          isinf2tc(x),
          power_infinite_base(x, y, odd),
          choose(
            equal(x, 0.0),
            power_zero_base(x, y, odd),
            choose(domain, number2(NAN), general))))));
  if (module == math_module::math)
  {
    raise_if(
      or2tc(domain, and2tc(equal(x, 0.0), and2tc(less(y, 0.0), finite(y)))),
      "ValueError",
      "math domain error");
    raise_if(
      and2tc(and2tc(finite(x), finite(y)), isinf2tc(result)),
      "OverflowError",
      "math range error");
  }
  return migrate_expr_back(result);
}

// |x|^y for x and y finite and away from the special values: within the
// ulps of the product for a literal integral exponent up to 8 in magnitude
// (sqrt for 0.5), on the side of 1 and of |x| monotonicity gives, and
// infinite exactly where the binary exponents of |x| and y say it overflows.
// A factor of 2^-48 covers every implementation's rounding.
expr2tc bounded_math::power_magnitude(
  const expr2tc &a,
  const expr2tc &y,
  const std::optional<double> &exponent,
  const expr2tc &regular)
{
  const expr2tc m = migrate_expr(fresh("$math$", nil_exprt()));
  const expr2tc one = number2(1.0);
  const expr2tc down = number2(1 - 0x1p-48);
  const expr2tc up = number2(1 + 0x1p-48);
  const expr2tc above_one = or2tc(
    and2tc(greater(a, 1.0), greater(y, 0.0)),
    and2tc(less(a, 1.0), less(y, 0.0)));
  const expr2tc below_one = or2tc(
    and2tc(greater(a, 1.0), less(y, 0.0)),
    and2tc(less(a, 1.0), greater(y, 0.0)));
  const expr2tc not_below_a = greaterthanequal2tc(m, multiply(a, down));
  const expr2tc not_above_a = lessthanequal2tc(m, multiply(a, up));
  const expr2tc a_from_one = greaterthanequal2tc(a, one);
  const expr2tc beyond_a =
    if2tc(get_bool_type(), a_from_one, not_below_a, not_above_a);
  const expr2tc within_a =
    if2tc(get_bool_type(), a_from_one, not_above_a, not_below_a);
  const expr2tc shape = and2tc(
    and2tc(
      greaterthanequal2tc(m, number2(0.0)),
      and2tc(
        or2tc(not2tc(above_one), greaterthanequal2tc(m, down)),
        or2tc(not2tc(below_one), lessthanequal2tc(m, up)))),
    and2tc(
      or2tc(less(y, 1.0), beyond_a),
      or2tc(or2tc(less(y, 0.0), greater(y, 1.0)), within_a)));
  assume(or2tc(
    not2tc(regular),
    and2tc(
      shape,
      and2tc(
        power_overflow(a, y, m), power_literal_exponent(a, exponent, m)))));
  return m;
}

// pow of two literals: math.* the C library's value and its errors, raised
// where the call runs; numpy.* within the ulps unless every implementation
// is exact.
exprt bounded_math::constant_power(
  double base,
  double exponent,
  math_module module)
{
  const double value = std::pow(base, exponent);
  const bool finite_args = std::isfinite(base) && std::isfinite(exponent);
  if (module == math_module::math)
  {
    const bool domain =
      finite_args && ((base < 0 && exponent != std::floor(exponent)) ||
                      (base == 0 && exponent < 0));
    if (domain)
      raise_if(true_exprt(), "ValueError", "math domain error");
    else if (finite_args && std::isinf(value))
      raise_if(true_exprt(), "OverflowError", "math range error");
    return number(domain ? NAN : value);
  }
  if (exact_power(base, exponent, value))
    return number(value);
  const transcendental::interval bound = transcendental::within_ulps(value);
  return within(bound.low, bound.high);
}

// An infinity wins over NaN, a zero argument leaves the other's magnitude,
// and otherwise the result lies between the larger magnitude and the sum.
exprt bounded_math::hypot(const exprt &x, const exprt &y)
{
  const exprt ax = abs_value(x);
  const exprt ay = abs_value(y);
  const exprt zero = number(0.0);
  const exprt regular = and_exprt(
    and_exprt(
      not_exprt(or_exprt(is_infinite(x), is_infinite(y))),
      not_exprt(or_exprt(is_nan(x), is_nan(y)))),
    and_exprt(
      not_exprt(equality_exprt(x, zero)), not_exprt(equality_exprt(y, zero))));
  const exprt larger = if_exprt(binary_relation_exprt(ax, ">=", ay), ax, ay);
  // hypot <= min(|x| + |y|, sqrt(2) * max(|x|, |y|)); the factor allows any
  // rounding of an implementation, and the bound an overflow to infinity.
  const exprt sum = arithmetic("+", ax, ay);
  const exprt diagonal = arithmetic("*", larger, number(std::numbers::sqrt2));
  const exprt upper = arithmetic(
    "*",
    if_exprt(binary_relation_exprt(sum, "<=", diagonal), sum, diagonal),
    number(1 + 0x1p-48));
  // Constrained only for regular arguments, so the paths of NaN and infinite
  // arguments survive the assumption.
  const exprt result = fresh("$math$", nil_exprt());
  assume(or_exprt(
    not_exprt(regular),
    and_exprt(between(result, larger, upper), squares_relation(x, y, result))));
  return if_exprt(
    or_exprt(is_infinite(x), is_infinite(y)),
    number(inf),
    if_exprt(
      or_exprt(is_nan(x), is_nan(y)),
      number(NAN),
      if_exprt(
        equality_exprt(x, zero),
        ay,
        if_exprt(equality_exprt(y, zero), ax, result))));
}

// r^2 within the ulps of x^2 + y^2, while that sum stays normal: r is within
// max_ulps of the exact hypot, and each square and the sum round once more.
exprt bounded_math::squares_relation(
  const exprt &x,
  const exprt &y,
  const exprt &r)
{
  const exprt sum =
    ieee_op("ieee_add", ieee_op("ieee_mul", x, x), ieee_op("ieee_mul", y, y));
  const exprt normal = and_exprt(greater(sum, 0x1p-1000), less(sum, 0x1p1000));
  const exprt radius = ieee_op(
    "ieee_mul",
    sum,
    number(((2 * transcendental::max_ulps()) + 16) * DBL_EPSILON));
  const exprt square = ieee_op("ieee_mul", r, r);
  return or_exprt(
    not_exprt(normal),
    between(
      square,
      ieee_op("ieee_sub", sum, radius),
      ieee_op("ieee_add", sum, radius)));
}

// The special values of C99 F.9.1.4 are exact; otherwise the result lies in
// the quadrant of (x, y), on the side of pi/4 or 3*pi/4 that |y| >= |x| picks,
// and is the magnitude of what symex gives arguments that are constant by
// then: the C library's value within the ulps bound.
exprt bounded_math::arctan2(const exprt &y, const exprt &x)
{
  static const double pi = std::numbers::pi;
  static const double half_pi = pi / 2;
  static const double quarter_pi = pi / 4;
  static const double three_quarter_pi = 3 * pi / 4;
  const exprt zero = number(0.0);
  const exprt x_positive = binary_relation_exprt(x, ">", zero);
  const exprt regular = and_exprt(
    and_exprt(
      not_exprt(or_exprt(is_infinite(x), is_infinite(y))),
      not_exprt(or_exprt(is_nan(x), is_nan(y)))),
    and_exprt(
      not_exprt(equality_exprt(x, zero)), not_exprt(equality_exprt(y, zero))));
  const exprt steep = binary_relation_exprt(abs_value(y), ">=", abs_value(x));
  const exprt magnitude = fresh("$math$", nil_exprt());
  const exprt in_quadrant = if_exprt(
    x_positive,
    if_exprt(
      steep,
      between(magnitude, number(below(quarter_pi)), number(above(half_pi))),
      between(magnitude, zero, number(above(quarter_pi)))),
    if_exprt(
      steep,
      between(
        magnitude, number(below(half_pi)), number(above(three_quarter_pi))),
      between(magnitude, number(below(three_quarter_pi)), number(above(pi)))));
  const exprt library = bounded_binary_call("arctan2", y, x);
  assume(or_exprt(
    not_exprt(regular),
    and_exprt(in_quadrant, equality_exprt(magnitude, abs_value(library)))));
  exprt negated("unary-", double_type());
  negated.copy_to_operands(magnitude);
  const exprt general = if_exprt(sign_bit(y), negated, magnitude);
  const exprt at_infinite_y = if_exprt(
    is_infinite(x),
    if_exprt(
      x_positive,
      with_sign_of(quarter_pi, y),
      with_sign_of(three_quarter_pi, y)),
    with_sign_of(half_pi, y));
  const exprt at_infinite_x =
    if_exprt(x_positive, with_sign_of(0.0, y), with_sign_of(pi, y));
  const exprt at_zero_y = if_exprt(
    and_exprt(equality_exprt(x, zero), not_exprt(sign_bit(x))),
    y,
    if_exprt(x_positive, y, with_sign_of(pi, y)));
  return if_exprt(
    or_exprt(is_nan(x), is_nan(y)),
    number(NAN),
    if_exprt(
      equality_exprt(y, zero),
      at_zero_y,
      if_exprt(
        is_infinite(y),
        at_infinite_y,
        if_exprt(
          is_infinite(x),
          at_infinite_x,
          if_exprt(
            equality_exprt(x, zero), with_sign_of(half_pi, y), general)))));
}

// Symex gives a constant argument the module's literal result (the C
// library's exact value for math.*) and otherwise the bounds of its piece.
exprt bounded_math::bounded_call(
  const std::string &function,
  const exprt &x,
  math_module module)
{
  const std::string name = "__builtin_bounded_" + function;
  const std::string id = "c:@F@" + name;
  code_typet type;
  type.return_type() = double_type();
  type.arguments().emplace_back(double_type());
  type.arguments().emplace_back(bool_type());
  if (!converter_.symbol_table_.find_symbol(id))
    converter_.add_symbol(converter_.create_symbol(
      converter_.python_file(),
      name,
      id,
      converter_.get_location_from_decl(call_),
      type));
  code_function_callt call;
  call.function() = symbol_exprt(id, type);
  call.arguments().push_back(x);
  call.arguments().push_back(
    module == math_module::math ? exprt(true_exprt()) : false_exprt());
  call.type() = double_type();
  call.location() = converter_.get_location_from_decl(call_);
  return fresh("$math$", call);
}

// Symex gives arguments that are constant by then the C library's value
// within the ulps bound (exact at C99's special values), and anything else
// no constraint.
exprt bounded_math::bounded_binary_call(
  const std::string &function,
  const exprt &a,
  const exprt &b)
{
  const std::string name = "__builtin_bounded_" + function;
  const std::string id = "c:@F@" + name;
  code_typet type;
  type.return_type() = double_type();
  type.arguments().emplace_back(double_type());
  type.arguments().emplace_back(double_type());
  if (!converter_.symbol_table_.find_symbol(id))
    converter_.add_symbol(converter_.create_symbol(
      converter_.python_file(),
      name,
      id,
      converter_.get_location_from_decl(call_),
      type));
  code_function_callt call;
  call.function() = symbol_exprt(id, type);
  call.arguments().push_back(a);
  call.arguments().push_back(b);
  call.type() = double_type();
  call.location() = converter_.get_location_from_decl(call_);
  return fresh("$math$", call);
}

// The value of a number literal, int or float.
static std::optional<double> constant_value(const exprt &x)
{
  if (!x.is_constant())
    return std::nullopt;
  const type2tc type = python_expr::scalar_probe_type(x.type());
  if (is_floatbv_type(type))
    return ieee_floatt(to_constant_expr(x)).to_double();
  if (is_signedbv_type(type) || is_unsignedbv_type(type))
  {
    BigInt value;
    if (!to_integer(x, value))
      return value.to_int64();
  }
  return std::nullopt;
}

// An infinite argument wins over NaN, and NaN over a sum that overflows, as
// CPython checks the arguments before it sums their squares.
exprt bounded_math::hypot_of(const std::vector<exprt> &args)
{
  bool constant = true;
  bool infinite = false;
  bool nan = false;
  double value = 0.0;
  for (const exprt &x : args)
  {
    const std::optional<double> literal = constant_value(x);
    constant = constant && literal.has_value();
    if (!constant)
      break;
    infinite = infinite || std::isinf(*literal);
    nan = nan || std::isnan(*literal);
    value = transcendental::host_value("hypot", value, *literal);
  }
  if (!constant)
    return hypot_of_runtime(args);
  if (infinite || nan)
    return number(infinite ? inf : NAN);
  // CPython rounds a sum of more than two squares once, where each step here
  // rounds again.
  if (args.size() <= 2 || value == 0.0 || !std::isfinite(value))
    return from_double(value, double_type());
  const transcendental::interval bound = transcendental::within_ulps(value);
  return within(bound.low, bound.high);
}

exprt bounded_math::hypot_of_runtime(const std::vector<exprt> &args)
{
  std::vector<exprt> operands;
  exprt::operandst infinite;
  exprt::operandst nan;
  for (const exprt &x : args)
  {
    operands.push_back(read_once(x));
    infinite.push_back(is_infinite(operands.back()));
    nan.push_back(is_nan(operands.back()));
  }
  operands.resize(std::max<std::size_t>(operands.size(), 2), number(0.0));
  exprt result = binary("hypot", operands[0], operands[1], math_module::math);
  for (std::size_t i = 2; i < operands.size(); ++i)
    result = binary("hypot", result, operands[i], math_module::math);
  if (args.size() <= 2)
    return result;
  return if_exprt(
    or_exprt(infinite),
    number(inf),
    if_exprt(or_exprt(nan), number(NAN), result));
}

bool bounded_math::is_float_predicate(const std::string &function)
{
  return function == "isnan" || function == "isinf" || function == "isfinite";
}

exprt bounded_math::float_predicate(const std::string &function, const exprt &x)
{
  const exprt value = read_once(x);
  if (function == "isnan")
    return is_nan(value);
  if (function == "isinf")
    return is_infinite(value);
  return not_exprt(or_exprt(is_nan(value), is_infinite(value)));
}

// NaN propagates, an argument outside the domain gives NaN, and a signed
// zero, a pole or an infinity has an exact result.
exprt bounded_math::special_cases(
  const std::string &function,
  const exprt &x,
  exprt result)
{
  const transcendental::domain domain = transcendental::domain_of(function);
  const exprt zero = at_zero(function, x);
  if (!zero.is_nil())
    result = if_exprt(
      equality_exprt(x, from_double(0.0, double_type())), zero, result);
  for (double pole : domain.poles)
    result = if_exprt(
      equality_exprt(x, from_double(pole, double_type())),
      from_double(host_value(function, pole), double_type()),
      result);
  const exprt positive =
    binary_relation_exprt(x, ">", from_double(0.0, double_type()));
  result = if_exprt(
    is_infinite(x),
    if_exprt(positive, literal(function, inf), literal(function, -inf)),
    result);
  result = if_exprt(
    not_exprt(between(x, domain.low, domain.high)),
    from_double(NAN, double_type()),
    result);
  return if_exprt(is_nan(x), x, result);
}

// math.gamma or math.lgamma: the pieces bound a positive argument; a zero, a
// negative integer and gamma's -inf are poles ("math domain error"), lgamma's
// -inf is +inf, and between the negative poles gamma has the sign of
// (-1)^ceil(-x) and lgamma is finite. Only math.* has them; NumPy does not.
exprt bounded_math::gamma_family(const std::string &function, const exprt &x)
{
  const bool gamma = function == "gamma";
  const exprt zero = number(0.0);
  // The pieces cover x > 0 only, so a constant x <= 0 must not reach them.
  const exprt positive_part = bounded_call(
    function,
    if_exprt(binary_relation_exprt(x, ">", zero), x, number(1.0)),
    math_module::math);
  // CPython's gamma of a tiny x is 1/x, which overflows below this magnitude.
  const exprt tiny_negative = and_exprt(
    binary_relation_exprt(x, "<", zero),
    binary_relation_exprt(x, ">", number(-5.5626846462680084e-309)));
  const expr2tc x2 = migrate_expr(x);
  const exprt pole = migrate_expr_back(
    and2tc(lessthanequal2tc(x2, number2(0.0)), is_integral(x2)));
  const exprt negative_infinity =
    and_exprt(is_infinite(x), binary_relation_exprt(x, "<", zero));
  const exprt between_poles = fresh("$math$", nil_exprt());
  const expr2tc value = migrate_expr(between_poles);
  // gamma only underflows to zero well below x = -170.
  const expr2tc underflow = and2tc(less(x2, -170.0), equal(value, 0.0));
  assume(
    gamma ? and2tc(
              finite(value),
              or2tc(
                underflow,
                if2tc(
                  get_bool_type(),
                  even_floor(x2),
                  greater(value, 0.0),
                  less(value, 0.0))))
          : finite(value));
  const exprt result = if_exprt(
    is_nan(x),
    x,
    if_exprt(
      negative_infinity,
      number(gamma ? NAN : inf),
      if_exprt(
        pole,
        number(gamma ? NAN : inf),
        if_exprt(
          binary_relation_exprt(x, "<", zero),
          gamma ? if_exprt(tiny_negative, number(-inf), between_poles)
                : between_poles,
          positive_part))));
  raise_if(
    or_exprt(pole, gamma ? negative_infinity : false_exprt()),
    "ValueError",
    "math domain error");
  raise_if(
    and_exprt(
      not_exprt(or_exprt(is_nan(x), is_infinite(x))), is_infinite(result)),
    "OverflowError",
    "math range error");
  return result;
}

exprt bounded_math::fresh(const std::string &name, const exprt &value)
{
  const typet type = value.is_nil() ? double_type() : value.type();
  symbolt &tmp = converter_.create_tmp_symbol(call_, name, type, exprt());
  const exprt symbol = symbol_expr(tmp);
  const locationt location = converter_.get_location_from_decl(call_);
  code_declt decl(symbol);
  decl.location() = location;
  converter_.add_instruction(decl);
  if (value.id() == "code" && value.get("statement") == "function_call")
  {
    code_function_callt call = to_code_function_call(to_code(value));
    call.lhs() = symbol;
    converter_.add_instruction(call);
    return symbol;
  }
  code_assignt assign(
    symbol, value.is_nil() ? side_effect_expr_nondett(type) : value);
  assign.location() = location;
  converter_.add_instruction(assign);
  return symbol;
}

// A number literal, such as -52.0, reads nothing, so it stays a literal.
exprt bounded_math::capture(const exprt &x)
{
  return x.is_constant() || literal_double(x) ? x : fresh("$math_arg$", x);
}

exprt bounded_math::read_once(const exprt &x)
{
  if (const std::optional<double> literal = literal_double(x))
    return number(*literal);
  const exprt value =
    x.is_symbol() || x.is_constant() ? x : fresh("$math_arg$", x);
  if (type_utils::scalar_kind(value.type()) == double_type2())
    return value;
  return typecast_exprt(value, double_type());
}

exprt bounded_math::within(double low, double high)
{
  const exprt result = fresh("$math$", nil_exprt());
  assume(between(result, low, high));
  return result;
}

void bounded_math::raise_math_errors(
  const std::string &function,
  const exprt &x,
  const exprt &value)
{
  raise_if(domain_error(function, x), "ValueError", "math domain error");
  raise_if(
    and_exprt(
      not_exprt(or_exprt(is_nan(x), is_infinite(x))), is_infinite(value)),
    "OverflowError",
    "math range error");
}

void bounded_math::raise_if(
  const expr2tc &condition,
  const std::string &exception,
  const std::string &message)
{
  raise_if(migrate_expr_back(condition), exception, message);
}

void bounded_math::raise_if(
  const exprt &condition,
  const std::string &exception,
  const std::string &message)
{
  const locationt location = converter_.get_location_from_decl(call_);
  exprt raise =
    converter_.get_exception_handler().gen_exception_raise(exception, message);
  raise.location() = location;
  raise.location().user_provided(true);
  code_expressiont raise_code(raise);
  raise_code.location() = location;
  code_ifthenelset guard;
  guard.cond() = condition;
  guard.then_case() = std::move(raise_code);
  guard.location() = location;
  guard.location().property("skipped");
  converter_.add_instruction(guard);
}

void bounded_math::assume(const exprt &condition)
{
  code_assumet assumption(condition);
  assumption.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(assumption);
}

void bounded_math::assume(const expr2tc &condition)
{
  assume(migrate_expr_back(condition));
}
