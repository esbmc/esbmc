#include <util/arith/transcendental.h>
#include <util/config/config.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>

using namespace transcendental;

namespace
{
const double inf = INFINITY;

// Where a function is bounded piecewise between breakpoints, its range, the
// nearest doubles to where it turns or jumps, and the domain outside which
// the result is NaN. Outside [from, to] a periodic function only keeps its
// range for a finite argument.
struct math_spec
{
  double from, to;
  double range_low, range_high;
  std::vector<double> turning;
  bool periodic;
  std::vector<double> poles = {};
  double domain_low = -inf, domain_high = inf;
  // Where the function is an infinity inside its domain.
  std::vector<double> domain_poles = {};
  // Breakpoints a function needs beyond the shared grid, such as where it
  // overflows.
  std::vector<double> extra_points = {};
};

const std::map<std::string, math_spec> &specs()
{
  static const double pi = std::numbers::pi;
  static const double half_pi = pi / 2;
  static const double above_minus_one = std::nextafter(-1.0, 0.0);
  // The nearest double to where gamma, and so lgamma, is smallest.
  static const double gamma_min = 1.4616321603398799;
  static const double below_one = std::nextafter(1.0, 0.0);
  static const std::map<std::string, math_spec> table = {
    {"exp", {-inf, inf, 0.0, inf, {}, false}},
    {"expm1", {-inf, inf, -1.0, inf, {}, false}},
    {"exp2",
     {-inf,
      inf,
      0.0,
      inf,
      {},
      false,
      {},
      -inf,
      inf,
      {},
      {std::nextafter(1024.0, 0.0), 1024.0}}},
    {"log", {DBL_TRUE_MIN, inf, -inf, inf, {}, false, {}, 0.0, inf, {0.0}}},
    {"log2", {DBL_TRUE_MIN, inf, -inf, inf, {}, false, {}, 0.0, inf, {0.0}}},
    {"log10", {DBL_TRUE_MIN, inf, -inf, inf, {}, false, {}, 0.0, inf, {0.0}}},
    {"log1p",
     {above_minus_one, inf, -inf, inf, {}, false, {}, -1.0, inf, {-1.0}}},
    {"sin",
     {-8.0,
      8.0,
      -1.0,
      1.0,
      {-5 * half_pi, -3 * half_pi, -half_pi, half_pi, 3 * half_pi, 5 * half_pi},
      true}},
    {"cos", {-8.0, 8.0, -1.0, 1.0, {-2 * pi, -pi, 0.0, pi, 2 * pi}, true}},
    {"tan", {-4.5, 4.5, -DBL_MAX, DBL_MAX, {}, true, {-half_pi, half_pi}}},
    {"arcsin", {-1.0, 1.0, -half_pi, half_pi, {}, false, {}, -1.0, 1.0}},
    {"arccos", {-1.0, 1.0, 0.0, pi, {}, false, {}, -1.0, 1.0}},
    {"arctan", {-inf, inf, -half_pi, half_pi, {}, false}},
    {"sinh", {-inf, inf, -inf, inf, {}, false}},
    {"cosh", {-inf, inf, 1.0, inf, {0.0}, false}},
    {"tanh", {-inf, inf, -1.0, 1.0, {}, false}},
    {"arcsinh", {-inf, inf, -inf, inf, {}, false}},
    {"arccosh", {1.0, inf, 0.0, inf, {}, false, {}, 1.0}},
    {"arctanh",
     {above_minus_one,
      below_one,
      -inf,
      inf,
      {},
      false,
      {},
      -1.0,
      1.0,
      {-1.0, 1.0}}},
    {"cbrt", {-inf, inf, -inf, inf, {}, false}},
    {"erf", {-inf, inf, -1.0, 1.0, {}, false}},
    {"erfc", {-inf, inf, 0.0, 2.0, {}, false}},
    // Pieces for x > 0 only, monotone on each side of the minimum at
    // gamma_min; the non-positive arguments are bounded by the caller.
    {"gamma",
     {DBL_TRUE_MIN,
      inf,
      0.0,
      inf,
      {},
      false,
      {},
      -inf,
      inf,
      {},
      {gamma_min,
       5.5626846462680035e-309,
       5.5626846462680084e-309,
       171.62437695630271,
       171.62437695630274,
       23.0,
       24.0}}},
    {"lgamma",
     {DBL_TRUE_MIN,
      inf,
      -0.125,
      inf,
      {},
      false,
      {},
      -inf,
      inf,
      {},
      {gamma_min, 2.5599833278516383e+305, 2.5599833278516387e+305}}}};
  return table;
}

const math_spec &spec_of(const std::string &function)
{
  auto it = specs().find(function);
  if (it == specs().end())
    throw std::runtime_error("Unsupported Numpy unary function: " + function);
  return it->second;
}

// CPython keeps exact factorials for gamma of 1..23, and lgamma(1) =
// lgamma(2) = 0.
bool cpython_exact(const std::string &function, double x)
{
  if (function == "gamma")
    return x >= 1.0 && x <= 23.0 && x == std::floor(x);
  return function == "lgamma" && (x == 1.0 || x == 2.0);
}

// Exact for every implementation: a correctly rounded square root, an odd
// function at a signed zero, exp(0), log(1), log2 of a power of two, a limit
// at infinity, and any result that is not finite.
bool exact_everywhere(const std::string &function, double x, double value)
{
  static const std::set<std::string> one_at_zero = {
    "exp", "exp2", "cos", "cosh", "erfc"};
  static const std::set<std::string> zero_at_one = {
    "log", "log2", "log10", "arccos", "arccosh"};
  int exponent = 0;
  const bool power_of_two = x > 0 && std::frexp(x, &exponent) == 0.5;
  if (cpython_exact(function, x))
    return true;
  return function == "sqrt" || function == "rint" || !std::isfinite(value) ||
         !std::isfinite(x) ||
         (x == 0.0 &&
          (keeps_signed_zero(function) || one_at_zero.contains(function))) ||
         (x == 1.0 && zero_at_one.contains(function)) ||
         (function == "log2" && power_of_two);
}

// How many ulps a result may lie from the C library's value
// (--python-math-ulps): 8 by default, as NumPy's vectorised code differs
// from libm (SVML on AVX-512 is tested to 4 ulps of the exact value), and 0
// for a correctly rounded library.
double ulps_option()
{
  const std::string option = config.options.get_option("python-math-ulps");
  if (option.empty())
    return 8;
  const int ulps = std::stoi(option);
  if (ulps < 0)
    throw std::runtime_error("--python-math-ulps must not be negative");
  return ulps;
}

// Past the largest double the spacing below it continues, not infinity.
double spacing_at(double magnitude)
{
  return magnitude == DBL_MAX ? magnitude - std::nextafter(magnitude, 0.0)
                              : std::nextafter(magnitude, inf) - magnitude;
}

double ulps(double value)
{
  return ulps_option() * spacing_at(std::fabs(value));
}

// How far a result may lie from the host's value. CPython computes gamma and
// lgamma itself (within about 10 ulps, and lgamma within an absolute error
// near its zeros at 1 and 2), whatever the C library is.
double ulps_of(const std::string &function, double value)
{
  if (transcendental::cpython_implements(function))
    return 64 * spacing_at(std::max(std::fabs(value), 1.0));
  return ulps(value);
}

// The results around x: at x itself, or near it, where only a zero keeps
// its sign under a relative error. A nonzero result may underflow to zero
// but keeps its sign, which a few ulps of a subnormal would cross.
interval around(const std::string &function, double x, bool at_x)
{
  const double value = host_value(function, x);
  const bool exact = exact_everywhere(function, x, value);
  if (exact && (at_x || value == 0.0 || !std::isfinite(value)))
    return {value, value};
  const math_spec &spec = spec_of(function);
  const double low = value > 0 ? std::max(spec.range_low, 0.0) : spec.range_low;
  const double high =
    value < 0 ? std::min(spec.range_high, 0.0) : spec.range_high;
  const double radius = ulps_of(function, value);
  return {std::max(value - radius, low), std::min(value + radius, high)};
}

// tan grows towards its pole, so the pole lies past the nearest double on
// the side where tan has that double's sign.
double pole_partner(double pole)
{
  return std::nextafter(pole, std::tan(pole) > 0 ? inf : -inf);
}

bool spans_pole(const math_spec &spec, double a, double b)
{
  for (double pole : spec.poles)
    if (
      std::min(pole, pole_partner(pole)) == a &&
      std::max(pole, pole_partner(pole)) == b)
      return true;
  return false;
}

std::vector<double> breakpoints(const math_spec &spec)
{
  static const std::vector<double> grid = {
    0.0,
    0x1p-26,
    0.125,
    0.5,
    1.0,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    32.0,
    256.0,
    709.78,
    709.79,
    710.47,
    710.48,
    1e300,
    DBL_MIN,
    DBL_TRUE_MIN};
  std::set<double> points = {spec.from, spec.to};
  for (double magnitude : grid)
    for (double point : {magnitude, -magnitude})
      if (point > spec.from && point < spec.to)
        points.insert(point);
  points.insert(spec.turning.begin(), spec.turning.end());
  points.insert(spec.extra_points.begin(), spec.extra_points.end());
  for (double pole : spec.poles)
    points.insert({pole, pole_partner(pole)});
  return {points.begin(), points.end()};
}

std::vector<piece> build_pieces(const std::string &function)
{
  const math_spec &spec = spec_of(function);
  const std::vector<double> points = breakpoints(spec);
  std::vector<piece> out;
  for (std::size_t i = 0; i + 1 < points.size(); ++i)
  {
    const double a = points[i];
    const double b = points[i + 1];
    if (spans_pole(spec, a, b))
      continue;
    const interval left = around(function, a, false);
    const interval right = around(function, b, false);
    interval result = {
      std::min(left.low, right.low), std::max(left.high, right.high)};
    for (double turn : spec.turning)
      if (std::nextafter(turn, -inf) <= b && std::nextafter(turn, inf) >= a)
      {
        const double peak = std::round(host_value(function, turn));
        result = {std::min(result.low, peak), std::max(result.high, peak)};
      }
    out.push_back({a, b, result});
  }
  if (spec.periodic)
  {
    const interval range = {spec.range_low, spec.range_high};
    out.push_back({-DBL_MAX, spec.from, range});
    out.push_back({spec.to, DBL_MAX, range});
  }
  return out;
}

} // namespace

bool transcendental::is_bounded(const std::string &function)
{
  return specs().contains(function);
}

double transcendental::max_ulps()
{
  return ulps_option();
}

bool transcendental::cpython_implements(const std::string &function)
{
  return function == "gamma" || function == "lgamma";
}

bool transcendental::is_odd(const std::string &function)
{
  static const std::set<std::string> odd = {
    "sin",
    "tan",
    "arctan",
    "arcsin",
    "sinh",
    "tanh",
    "arcsinh",
    "arctanh",
    "cbrt",
    "erf"};
  return odd.contains(function);
}

bool transcendental::keeps_signed_zero(const std::string &function)
{
  return is_odd(function) || function == "expm1" || function == "log1p";
}

double transcendental::host_value(const std::string &function, double x)
{
  static const std::map<std::string, double (*)(double)> functions = {
    {"sin", [](double v) { return std::sin(v); }},
    {"cos", [](double v) { return std::cos(v); }},
    {"tan", [](double v) { return std::tan(v); }},
    {"exp", [](double v) { return std::exp(v); }},
    {"log", [](double v) { return std::log(v); }},
    {"log2", [](double v) { return std::log2(v); }},
    {"log10", [](double v) { return std::log10(v); }},
    {"sqrt", [](double v) { return std::sqrt(v); }},
    {"arcsin", [](double v) { return std::asin(v); }},
    {"arccos", [](double v) { return std::acos(v); }},
    {"arctan", [](double v) { return std::atan(v); }},
    {"sinh", [](double v) { return std::sinh(v); }},
    {"cosh", [](double v) { return std::cosh(v); }},
    {"tanh", [](double v) { return std::tanh(v); }},
    {"expm1", [](double v) { return std::expm1(v); }},
    {"exp2", [](double v) { return std::exp2(v); }},
    {"log1p", [](double v) { return std::log1p(v); }},
    {"arcsinh", [](double v) { return std::asinh(v); }},
    {"arccosh", [](double v) { return std::acosh(v); }},
    {"arctanh", [](double v) { return std::atanh(v); }},
    {"cbrt", [](double v) { return std::cbrt(v); }},
    {"erf", [](double v) { return std::erf(v); }},
    {"erfc", [](double v) { return std::erfc(v); }},
    {"gamma", [](double v) { return std::tgamma(v); }},
    {"lgamma", [](double v) { return std::lgamma(v); }},
    {"rint", [](double v) { return std::rint(v); }}};
  auto it = functions.find(function);
  if (it == functions.end())
    throw std::runtime_error("Unsupported Numpy unary function: " + function);
  return it->second(x);
}

interval transcendental::at(const std::string &function, double x)
{
  const double value = host_value(function, x);
  if (!is_bounded(function) || exact_everywhere(function, x, value))
    return {value, value};
  return around(function, x, true);
}

const std::vector<piece> &transcendental::pieces(const std::string &function)
{
  static std::map<std::string, std::vector<piece>> cache;
  auto it = cache.find(function);
  if (it == cache.end())
    it = cache.emplace(function, build_pieces(function)).first;
  return it->second;
}

bool transcendental::is_bounded_binary(const std::string &function)
{
  return function == "hypot" || function == "arctan2" || function == "pow";
}

double
transcendental::host_value(const std::string &function, double a, double b)
{
  if (function == "hypot")
    return std::hypot(a, b);
  if (function == "arctan2")
    return std::atan2(a, b);
  if (function == "pow")
    return std::pow(a, b);
  throw std::runtime_error("Unsupported Numpy binary function: " + function);
}

interval transcendental::within_ulps(double value)
{
  if (!std::isfinite(value) || value == 0.0)
    return {value, value};
  const double low = value > 0 ? 0.0 : -inf;
  const double high = value < 0 ? 0.0 : inf;
  return {
    std::max(value - ulps(value), low), std::min(value + ulps(value), high)};
}

domain transcendental::domain_of(const std::string &function)
{
  const math_spec &spec = spec_of(function);
  return {spec.domain_low, spec.domain_high, spec.periodic, spec.domain_poles};
}
