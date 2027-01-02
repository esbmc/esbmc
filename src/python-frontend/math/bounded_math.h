#pragma once

#include <irep2/irep2.h>
#include <nlohmann/json.hpp>
#include <util/irep/expr.h>

#include <optional>
#include <string>
#include <vector>

class python_converter;

namespace transcendental
{
struct interval;
}

namespace python_frontend
{
exprt is_nan(const exprt &x);
/// Set for a negative number and for -0.0.
exprt sign_bit(const exprt &x);
exprt number(double value);
/// IEEE double arithmetic in the program's rounding mode.
exprt ieee_op(const irep_idt &op, const exprt &a, const exprt &b);
} // namespace python_frontend

/// numpy.* returns NaN or an infinity where math.* raises, and a literal
/// numpy.* argument gets the bounded result where math.* gets the C
/// library's exact value.
enum class math_module
{
  numpy,
  math
};

/// The transcendental functions shared by numpy.* and math.* (NumPy
/// spelling), bounded as util/arith/transcendental.h describes.
class bounded_math
{
public:
  bounded_math(python_converter &converter, const nlohmann::json &call);

  /// Functions whose result of a run-time argument is bounded.
  static bool is_bounded(const std::string &function);
  /// hypot and arctan2.
  static bool is_bounded_binary(const std::string &function);
  /// The numpy.* functions with a run-time model: is_bounded() but for the
  /// math-only gamma and lgamma, or exact (sqrt).
  static bool has_runtime_model(const std::string &function);
  static double host_value(const std::string &function, double x);
  /// x lies outside the domain, poles included, where math.* raises.
  static bool outside_domain(const std::string &function, double x);

  /// The numpy.* result for a literal argument.
  exprt literal(const std::string &function, double x);
  /// The result for a number known only at run time, which is read once.
  exprt
  runtime(const std::string &function, const exprt &x, math_module module);
  /// hypot(a, b), arctan2(a, b) or pow(a, b), each argument read once.
  /// NumPy and math.* agree on hypot and arctan2: neither raises, and an
  /// overflow is an infinity; math.pow raises Python's errors.
  exprt binary(
    const std::string &function,
    const exprt &a,
    const exprt &b,
    math_module module);
  /// math.hypot of any number of arguments, each read once: hypot() is 0
  /// and hypot(x) is |x|.
  exprt hypot_of(const std::vector<exprt> &args);
  /// The value of an argument at this point, before a later argument's
  /// call can change what it reads.
  exprt capture(const exprt &x);
  /// isnan, isinf or isfinite of a number, which is read once.
  static bool is_float_predicate(const std::string &function);
  exprt float_predicate(const std::string &function, const exprt &x);

private:
  python_converter &converter_;
  const nlohmann::json &call_;

  expr2tc
  bounded_call(const std::string &function, const expr2tc &a, const expr2tc &b);
  expr2tc
  special_cases(const std::string &function, const expr2tc &x, expr2tc result);
  void raise_math_errors(
    const std::string &function,
    const expr2tc &x,
    const expr2tc &value);
  expr2tc gamma_family(const std::string &function, const expr2tc &x);
  exprt power(const exprt &a, const exprt &b, math_module module);
  exprt constant_power(double base, double exponent, math_module module);
  expr2tc power_magnitude(
    const expr2tc &a,
    const expr2tc &y,
    const std::optional<double> &exponent,
    const expr2tc &regular);
  expr2tc hypot(const expr2tc &x, const expr2tc &y);
  exprt hypot_of_runtime(const std::vector<exprt> &args);
  expr2tc arctan2(const expr2tc &y, const expr2tc &x);
  expr2tc unknown();
  expr2tc fresh(const std::string &name, const exprt &value);
  expr2tc read_once(const exprt &x);
  expr2tc within(double low, double high);
  /// As within(), or the value itself where the bounds fix it.
  expr2tc result_in(const transcendental::interval &bounds);
  void raise_if(
    const expr2tc &condition,
    const std::string &exception,
    const std::string &message);
  void assume(const expr2tc &condition);
};
