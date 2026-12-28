#ifndef CPROVER_PYTHON_FRONTEND_PYTHON_MATH_H
#define CPROVER_PYTHON_FRONTEND_PYTHON_MATH_H

#include <util/arith/arith_tools.h>
#include <util/irep/expr.h>
#include <util/irep/std_code.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

class python_converter;
class type_handler;
class contextt;
class symbolt;

/**
 * @brief Handles mathematical operations for Python-to-C conversion
 *
 * This class encapsulates all math-related operations in the ESBMC Python
 * frontend, including arithmetic evaluation, power operations, division
 * variants (true division, floor division, modulo), and type promotions
 * required by Python's semantics.
 */
class python_math
{
private:
  python_converter &converter;
  contextt &symbol_table;
  type_handler &type_handler_;
  mutable std::unordered_map<std::string_view, const symbolt *>
    c_math_symbol_cache_;

  /**
   * @brief Resolve a symbol to its constant value if possible
   * @param operand The operand to resolve (may be symbol or constant)
   * @return The resolved constant expression
   */
  exprt resolve_symbol(const exprt &operand) const;

  /// Fold an expression to an integer constant *only* when it genuinely is one:
  /// an integer literal, or a +,-,*,/ tree whose leaves all fold to integer
  /// constants. Symbols are deliberately NOT resolved: their symbol-table value
  /// holds only the last statically-assigned constant, which is unsound to fold
  /// when the variable is reassigned under control flow (a false negative).
  /// Returns std::nullopt for anything symbolic/nondet, so callers keep a
  /// symbolic encoding rather than fabricating a bogus constant (issue #5915).
  std::optional<BigInt> try_fold_int_constant(const exprt &expr) const;

  /// Promote operand to double if needed, preserving the original expression
  /// when already floating-point.
  exprt promote_to_double_if_needed(exprt operand) const;

  /// Build a unary C-math call expression (e.g. sin, cos, exp, log).
  exprt build_unary_c_math_call(
    const char *symbol_id,
    const char *display_name,
    exprt operand,
    const nlohmann::json &element);

  /// Resolve C-math symbol through a tiny local cache to avoid repeated
  /// symbol-table lookups in hot math call paths.
  const symbolt &
  get_c_math_symbol_cached(const char *symbol_id, const char *display_name);

  /// {lhs // rhs, lhs % rhs} as CPython computes them for float operands, when
  /// both are constants, possibly negated, and rhs is nonzero.
  std::optional<std::pair<double, double>>
  try_fold_float_divmod(const exprt &lhs, const exprt &rhs) const;

public:
  /// Resolve a constant-like expression (constant or constant-valued symbol)
  /// to a host double when possible.
  std::optional<double> try_resolve_constant_double(const exprt &operand) const;

  /**
   * @brief Constructor
   * @param conv Reference to the parent python_converter
   * @param ctx Reference to the symbol table context
   * @param th Reference to the type handler
   */
  python_math(python_converter &conv, contextt &ctx, type_handler &th);

  static BigInt pow_bigint_non_negative(BigInt base, BigInt exp);

  static bool
  fits_in_width(const BigInt &value, unsigned width, bool is_signed);

  static const BigInt kMaxConstantFoldExponent;

  /**
   * @brief Classify whether a call should be handled by math dispatch.
   *
   * Returns true for:
   * - direct `math.<func>` calls supported by the frontend, and
   * - internal math wrappers such as `__ESBMC_*`.
   *
   * @param caller Module/object name for attribute calls (e.g., "math")
   * @param func_name Called function name
   * @return true when the call belongs to math dispatch
   */
  bool is_math_dispatch_target(
    const std::string &caller,
    const std::string &func_name) const;

  /**
   * @brief Cached variant of is_math_dispatch_target.
   *
   * Uses function_call_cache to memoize math-dispatch classification,
   * reducing repeated set lookups during large regression batches.
   *
   * @param caller Module/object name for attribute calls (e.g., "math")
   * @param func_name Called function name
   * @return true when the call belongs to math dispatch
   */
  bool is_math_dispatch_target_cached(
    const std::string &caller,
    const std::string &func_name);

  /// Return true when @p func_name is handled by unary math dispatch.
  bool is_unary_dispatch_function(std::string_view func_name) const;

  /// Return true when @p func_name is handled by binary math dispatch.
  bool is_binary_dispatch_function(std::string_view func_name) const;

  /**
   * @brief Dispatch supported unary math functions through a single entrypoint.
   *
   * Returns nil_exprt() when @p func_name is not a supported unary-dispatch
   * target.
   */
  exprt handle(
    std::string_view func_name,
    exprt operand,
    const nlohmann::json &element);

  /**
   * @brief Dispatch supported binary math functions through a single
   * entrypoint.
   *
   * Returns nil_exprt() when @p func_name is not a supported binary-dispatch
   * target.
   */
  exprt handle(
    std::string_view func_name,
    exprt lhs,
    exprt rhs,
    const nlohmann::json &element);

  /**
   * @brief Fold a +,-,*,/ expression to a constant when it is genuinely one.
   *
   * Returns a constant expression when @p expr (and all its operands) resolve
   * to integer constants; otherwise returns @p expr unchanged so callers keep
   * a symbolic encoding. Never fabricates a 0 from a non-constant operand
   * (issue #5915).
   *
   * @param expr A +,-,*,/ binary expression
   * @return The folded constant, or @p expr unchanged if not constant
   */
  exprt compute_expr(const exprt &expr) const;

  /**
   * @brief Handle Python's power operator (**)
   *
   * Implements Python's exponentiation with special handling for:
   * - Floating-point operands (delegates to symbolic pow)
   * - Constant integer exponents (compile-time evaluation)
   * - Negative exponents (converts to symbolic)
   * - Special cases (0**n, 1**n, (-1)**n)
   *
   * @param lhs Base expression
   * @param rhs Exponent expression
   * @return Expression representing base**exponent
   */
  exprt handle_power(exprt lhs, exprt rhs);

  /**
   * @brief Handle power operation symbolically using C's pow() function
   *
   * Creates a function call to C's pow(base, exp) for cases where
   * compile-time evaluation isn't possible or operands are floating-point.
   *
   * @param base Base expression (promoted to double if needed)
   * @param exp Exponent expression (promoted to double if needed)
   * @return Function call expression to pow()
   * @throws std::runtime_error if pow symbol not found
   */
  exprt handle_power_symbolic(exprt base, exprt exp);
  /// An integer power whose exponent is not a constant: pow(), or the bits of
  /// 2.0 ** n for a base of 2.
  exprt handle_power_symbolic_exponent(exprt lhs, exprt rhs);

  /**
   * @brief Build power expression using exponentiation by squaring
   *
   * Efficiently constructs a multiplication tree for base**exp using
   * the binary exponentiation algorithm, reducing operations from O(n) to O(log
   * n).
   *
   * @param base The base expression
   * @param exp The exponent (must be non-negative integer)
   * @return Expression tree representing the power operation
   */
  exprt build_power_expression(const exprt &base, const BigInt &exp);

  /**
   * @brief Handle Python's modulo operator (%)
   *
   * Implements Python's modulo semantics where the result has the sign of the
   * divisor: x % y = x - floor(x/y) * y
   *
   * This differs from C's fmod where result has the sign of the dividend.
   *
   * @param lhs Dividend expression
   * @param rhs Divisor expression
   * @param element JSON AST node for location information
   * @return Expression implementing Python modulo semantics
   * @throws std::runtime_error if floor function not found
   */
  exprt handle_modulo(exprt lhs, exprt rhs, const nlohmann::json &element);

  /**
   * @brief Handle Python's integer modulo operator (%)
   *
   * Python's `%` result has the sign of the *divisor* (floored modulo), unlike
   * C's truncated remainder which has the sign of the dividend. Corrects the
   * C remainder `bin_expr` so that, e.g., `-7 % 3 == 2` and `7 % -3 == -2`:
   * result = rem + (rhs if (rem != 0 and signs_differ) else 0)
   *
   * @param lhs Dividend expression
   * @param rhs Divisor expression
   * @param bin_expr The C remainder expression (lhs % rhs) to correct
   * @return Expression implementing Python integer modulo
   */
  exprt
  handle_int_modulo(const exprt &lhs, const exprt &rhs, const exprt &bin_expr);

  /**
   * @brief Handle Python's floor division operator (//)
   *
   * Implements floor division: (lhs // rhs) = floor(lhs / rhs)
   * Special handling ensures correct behavior with negative operands:
   * result = (lhs / rhs) - (1 if (lhs % rhs != 0) and signs_differ else 0)
   *
   * @param lhs Dividend expression
   * @param rhs Divisor expression
   * @param bin_expr The division expression to modify
   * @return Expression implementing floor division
   */
  exprt handle_floor_division(
    const exprt &lhs,
    const exprt &rhs,
    const exprt &bin_expr);

  /**
   * @brief Handle Python's true division operator (/)
   *
   * Python 3's / operator always performs floating-point division,
   * even with integer operands. This function promotes operands to float
   * and sets up IEEE floating-point division. With @p round_once, two ints
   * under --ir-ieee are divided in a wider format, and the caller casts the
   * result to double.
   *
   * @param lhs Left operand (modified to float if needed)
   * @param rhs Right operand (modified to float if needed)
   * @param bin_expr Binary expression (modified to ieee_div)
   * @param round_once Whether an int operand is a Python int
   */
  void handle_float_division(
    exprt &lhs,
    exprt &rhs,
    exprt &bin_expr,
    bool round_once) const;

  /**
   * @brief Promote integer expression to floating-point type
   *
   * Converts integer operands to floatbv type, typically for Python's
   * true division where / must always yield float results.
   *
   * Handles both constant integers (converts literal value) and
   * non-constant integers (updates type metadata).
   *
   * @param op The operand to promote (modified in place)
   * @param target_type The target floating-point type
   */
  void promote_int_to_float(exprt &op, const typet &target_type) const;

  /**
   * @brief Handle square root operation (math.sqrt)
   *
   * Implements Python's math.sqrt() function by creating a call to C's sqrt().
   * Always returns a float (double) result. Negative inputs will produce
   * domain errors at runtime (matching Python behavior).
   *
   * @param operand The value to take square root of (promoted to float if
   * needed)
   * @param element JSON AST node for location information (optional)
   * @return Function call expression to sqrt()
   * @throws std::runtime_error if sqrt symbol not found in symbol table
   *
   * Examples:
   *   math.sqrt(4) -> 2.0
   *   math.sqrt(2) -> 1.414...
   *   math.sqrt(0) -> 0.0
   *   math.sqrt(-1) -> domain error at runtime
   */
  exprt handle_sqrt(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle sine function (math.sin)
   *
   * Implements Python's math.sin() function by creating a call to C's sin().
   * Always returns a float (double) result representing the sine of the angle
   * in radians.
   *
   * @param operand The angle in radians (promoted to float if needed)
   * @param element JSON AST node for location information
   * @return Function call expression to sin()
   * @throws std::runtime_error if sin symbol not found in symbol table
   *
   * Examples:
   *   math.sin(0) -> 0.0
   *   math.sin(math.pi/2) -> 1.0
   *   math.sin(math.pi) -> 0.0 (approximately)
   *   math.sin(-math.pi/2) -> -1.0
   */
  exprt handle_sin(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle cosine function (math.cos)
   *
   * Implements Python's math.cos() function by creating a call to C's cos().
   * Always returns a float (double) result representing the cosine of the angle
   * in radians.
   *
   * @param operand The angle in radians (promoted to float if needed)
   * @param element JSON AST node for location information
   * @return Function call expression to cos()
   * @throws std::runtime_error if cos symbol not found in symbol table
   *
   * Examples:
   *   math.cos(0) -> 1.0
   *   math.cos(math.pi/2) -> 0.0 (approximately)
   *   math.cos(math.pi) -> -1.0
   *   math.cos(2*math.pi) -> 1.0
   */
  exprt handle_cos(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle divmod() built-in function
   *
   * Implements Python's divmod(a, b) function, which returns a tuple containing
   * the quotient and remainder of division: (a // b, a % b).
   *
   * The function follows Python's floor division semantics:
   * - The quotient is computed using floor division (rounds toward negative
   * infinity)
   * - The remainder has the same sign as the divisor
   * - The mathematical property always holds: a == (a // b) * b + (a % b)
   *
   * Type handling:
   * - If either operand is float, both are promoted to float (double)
   * - Integer operands use integer floor division and modulo
   * - Float operands use C's floor() function and floating-point modulo
   *
   * @param dividend The numerator (value to be divided)
   * @param divisor The denominator (value to divide by)
   * @param element JSON AST node for location information
   * @return Struct expression representing tuple (quotient, remainder) with
   *         components named "element_0" (quotient) and "element_1" (remainder)
   * @throws std::runtime_error if floor symbol not found (for float division)
   *
   * Examples:
   *   divmod(7, 3)      -> (2, 1)      [7 = 3*2 + 1]
   *   divmod(-7, 3)     -> (-3, 2)     [-7 = 3*(-3) + 2]
   *   divmod(7, -3)     -> (-3, -2)    [7 = (-3)*(-3) + (-2)]
   *   divmod(-7, -3)    -> (2, -1)     [-7 = (-3)*2 + (-1)]
   *   divmod(7.5, 2.0)  -> (3.0, 1.5)  [7.5 = 2.0*3.0 + 1.5]
   *   divmod(10, 5)     -> (2, 0)      [exact division]
   */
  exprt
  handle_divmod(exprt dividend, exprt divisor, const nlohmann::json &element);
  exprt handle_numeric_divmod(
    exprt dividend,
    exprt divisor,
    const nlohmann::json &element);
  exprt raise_divmod_type_error(
    const typet &dividend_type,
    const typet &divisor_type,
    const nlohmann::json &element);

  /**
   * @brief Handle exponential function (math.exp)
   *
   * Implements Python's math.exp() function by creating a call to C's exp().
   * Always returns a float (double) result representing e raised to the power
   * of the operand.
   *
   * @param operand The exponent value (promoted to float if needed)
   * @param element JSON AST node for location information
   * @return Function call expression to exp()
   * @throws std::runtime_error if exp symbol not found in symbol table
   *
   * Examples:
   *   math.exp(0) -> 1.0
   *   math.exp(1) -> 2.718... (e)
   *   math.exp(2) -> 7.389...
   *   math.exp(-1) -> 0.368...
   */
  exprt handle_exp(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle natural logarithm function (math.log)
   *
   * Implements Python's math.log() function by creating a call to C's log().
   * Always returns a float (double) result representing the natural logarithm
   * (base e) of the operand.
   *
   * Domain: x > 0 (positive values only)
   * - log(0) produces domain error
   * - log(negative) produces domain error
   *
   * @param operand The value to take logarithm of (promoted to float if needed)
   * @param element JSON AST node for location information
   * @return Function call expression to log()
   * @throws std::runtime_error if log symbol not found in symbol table
   *
   * Examples:
   *   math.log(1) -> 0.0
   *   math.log(math.e) -> 1.0
   *   math.log(10) -> 2.302...
   *   math.log(0) -> domain error at runtime
   *   math.log(-1) -> domain error at runtime
   */
  exprt handle_log(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle arccosine function (math.acos)
   */
  exprt handle_acos(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle arctangent function (math.atan)
   */
  exprt handle_atan(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle two-argument arctangent function (math.atan2)
   */
  exprt
  handle_atan2(exprt y_operand, exprt x_operand, const nlohmann::json &element);

  /**
   * @brief Handle base-2 logarithm function (math.log2)
   */
  exprt handle_log2(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle power function (math.pow)
   */
  exprt handle_pow(exprt base, exprt exp, const nlohmann::json &element);

  /**
   * @brief Handle absolute value for floats (math.fabs)
   */
  exprt handle_fabs(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle truncate to integer towards zero (math.trunc)
   */
  exprt handle_trunc(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle floating-point remainder (math.fmod)
   */
  exprt handle_fmod(exprt lhs, exprt rhs, const nlohmann::json &element);

  /**
   * @brief Handle copy sign (math.copysign)
   */
  exprt handle_copysign(exprt lhs, exprt rhs, const nlohmann::json &element);

  /**
   * @brief Handle tangent function (math.tan)
   */
  exprt handle_tan(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle arcsine function (math.asin)
   */
  exprt handle_asin(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle hyperbolic sine function (math.sinh)
   */
  exprt handle_sinh(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle hyperbolic cosine function (math.cosh)
   */
  exprt handle_cosh(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle hyperbolic tangent function (math.tanh)
   */
  exprt handle_tanh(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle base-10 logarithm function (math.log10)
   */
  exprt handle_log10(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle expm1 function (math.expm1)
   */
  exprt handle_expm1(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle log1p function (math.log1p)
   */
  exprt handle_log1p(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle exp2 function (math.exp2)
   */
  exprt handle_exp2(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle asinh function (math.asinh)
   */
  exprt handle_asinh(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle acosh function (math.acosh)
   */
  exprt handle_acosh(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle atanh function (math.atanh)
   */
  exprt handle_atanh(exprt operand, const nlohmann::json &element);

  /**
   * @brief Handle hypot function (math.hypot)
   */
  exprt handle_hypot(exprt lhs, exprt rhs, const nlohmann::json &element);

  /**
   * @brief Handle IEEE 754 remainder (math.remainder)
   */
  exprt handle_remainder(exprt lhs, exprt rhs, const nlohmann::json &element);

  /// ldexp(x, i) for an int @p i, which is read more than once; nil for any
  /// other @p i.
  exprt handle_ldexp(exprt x, const exprt &i, const nlohmann::json &element);

  /**
   * @brief Handle dist function (math.dist) for tuple arguments
   */
  exprt handle_dist(exprt p, exprt q, const nlohmann::json &element);
};

#endif
