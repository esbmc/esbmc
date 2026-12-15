#include <python-frontend/math/python_math.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/math/python_int_overflow.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/math/math_guard_utils.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/python_expr_builder.h>
#include <util/lang/c_typecast.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/arith/bitvector.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/arith/ieee_float.h>
#include <util/irep/migrate.h>
#include <util/irep/std_code.h>
#include <util/irep/std_types.h>
#include <util/lang/python_types.h>
#include <python-frontend/math/bounded_math.h>
#include <util/message/message.h>

#include <cmath>
#include <limits>

namespace
{
// Reconcile `value` to exactly `target_type`'s width. `c_implicit_typecast_
// arithmetic` (the same arithmetic promotion clang_cpp_adjust's adjust_expr_rel
// applies) buckets operands into coarse C ranks with a minimum promotion of
// `int` (src/util/c_typecast.cpp), so it does NOT preserve a sub-`int` target
// (e.g. a numpy int8/uint8/int16/uint16 dtype, which -- unlike a plain C
// integer -- keeps its declared width across `%`/`//`). Apply it for
// correctness against `value`'s own type, then narrow/widen the result back to
// `target_type` explicitly so the width-asserting IREP2 constructors
// (modulus2t/sub2t/if2t's then-branch-typed result) always see exactly
// `target_type`. Skipping the typecast when already equal keeps the common
// (already-matching-width) case a byte-identical, idempotent no-op.
exprt reconcile_operand(
  const namespacet &ns,
  const exprt &value,
  const typet &target_type)
{
  exprt op0 = value;
  exprt op1 = gen_zero(target_type);
  c_implicit_typecast_arithmetic(op0, op1, ns);
  if (op0.type() == target_type)
    return op0;
  return python_expr::build_typecast(op0, target_type);
}

// Build the sign test `value < 0` in IREP2 (V.1k keystone, W). `value` and the
// zero literal can have mismatched bit-widths (the operand may be narrower than
// the division result type), so reconcile them before building lessthan2t.
exprt build_sign_test(
  const namespacet &ns,
  const exprt &value,
  const exprt &zero)
{
  return python_expr::build_less_than(
    reconcile_operand(ns, value, zero.type()), zero);
}

// Build `lhs % rhs : mod_type` in IREP2 (V.1k keystone). Operands may have
// mismatched bit-widths (same hazard as build_sign_test), so reconcile each
// against mod_type before building modulus2t.
exprt build_remainder(
  const namespacet &ns,
  const exprt &lhs,
  const exprt &rhs,
  const typet &mod_type)
{
  return python_expr::build_mod(
    reconcile_operand(ns, lhs, mod_type),
    reconcile_operand(ns, rhs, mod_type),
    mod_type);
}

// V.3: build an IREP2 expression-context call `func(args...)` returning
// `return_type` (side_effect_function_call2tc + symbol_expr2tc), back-migrated
// for the legacy adjust/goto-convert seam. Behaviour-preserving exact
// round-trip of the side_effect_expr_function_callt the call sites hand-built.
// Caller sets `.location()` on the result where the legacy code did.
exprt build_c_math_call_expr(
  const symbolt &func_sym,
  const typet &return_type,
  const std::vector<exprt> &args)
{
  std::vector<expr2tc> args2;
  args2.reserve(args.size());
  for (const exprt &a : args)
  {
    expr2tc a2;
    migrate_expr(a, a2);
    args2.push_back(std::move(a2));
  }
  return migrate_expr_back(side_effect_function_call2tc(
    migrate_type(return_type), symbol_expr2tc(func_sym), args2));
}

// V.3: IREP2 struct-component access (exact round-trip of member_exprt). The
// source is struct-typed (the caller reads its .components()), so the member2t
// precondition holds.
exprt math_member(const exprt &base, const irep_idt &name, const typet &t)
{
  expr2tc base2;
  migrate_expr(base, base2);
  return migrate_expr_back(member2tc(migrate_type(t), base2, name));
}

std::string make_math_dispatch_cache_key(
  const std::string &caller,
  const std::string &func_name)
{
  if (caller.empty())
  {
    std::string key;
    key.reserve(8 + func_name.size()); // "global::"
    key += "global::";
    key += func_name;
    return key;
  }

  std::string key;
  key.reserve(6 + caller.size() + 2 + func_name.size()); // "attr::" + "::"
  key += "attr::";
  key += caller;
  key += "::";
  key += func_name;
  return key;
}

bool is_basic_math_expr(const exprt &expr)
{
  const irep_idt &id = expr.id();
  return id == "+" || id == "-" || id == "*" || id == "/";
}
} // namespace

python_math::python_math(
  python_converter &conv,
  contextt &ctx,
  type_handler &th)
  : converter(conv), symbol_table(ctx), type_handler_(th)
{
}

BigInt python_math::pow_bigint_non_negative(BigInt base, BigInt exp)
{
  BigInt result = 1;
  while (exp > 0)
  {
    if ((exp % 2) != 0)
      result *= base;
    exp /= 2;
    if (exp > 0)
      base *= base;
  }
  return result;
}

const BigInt python_math::kMaxConstantFoldExponent = 1024;

bool python_math::fits_in_width(
  const BigInt &value,
  unsigned width,
  bool is_signed)
{
  const BigInt min_val = is_signed ? -BigInt::power2(width - 1) : BigInt(0);
  const BigInt max_val =
    is_signed ? BigInt::power2(width - 1) - 1 : BigInt::power2(width) - 1;
  return value >= min_val && value <= max_val;
}

bool python_math::is_math_dispatch_target(
  const std::string &caller,
  const std::string &func_name) const
{
  if (func_name.empty())
    return false;

  const auto &math_module_names =
    math_guard_utils::math_module_function_names();
  const auto &math_wrapper_names =
    math_guard_utils::math_wrapper_function_names();
  if (caller != "math")
    return math_wrapper_names.count(func_name) != 0;

  if (math_module_names.count(func_name) != 0)
  {
    return true;
  }

  return math_wrapper_names.count(func_name) != 0;
}

bool python_math::is_math_dispatch_target_cached(
  const std::string &caller,
  const std::string &func_name)
{
  if (func_name.empty())
    return false;

  function_call_cache &cache = converter.get_function_call_cache();
  const std::string key = make_math_dispatch_cache_key(caller, func_name);
  if (
    std::optional<bool> cached = cache.get_math_dispatch_classification(key);
    cached.has_value())
  {
    return cached.value();
  }

  const bool matches = is_math_dispatch_target(caller, func_name);
  cache.set_math_dispatch_classification(key, matches);
  return matches;
}

bool python_math::is_unary_dispatch_function(std::string_view func_name) const
{
  return func_name == "sin" || func_name == "cos" || func_name == "exp" ||
         func_name == "atan" || func_name == "log2" || func_name == "tan" ||
         func_name == "asin" || func_name == "sinh" || func_name == "cosh" ||
         func_name == "tanh" || func_name == "log10" || func_name == "expm1" ||
         func_name == "log1p" || func_name == "exp2" || func_name == "asinh" ||
         func_name == "acosh" || func_name == "atanh" || func_name == "fabs" ||
         func_name == "trunc";
}

bool python_math::is_binary_dispatch_function(std::string_view func_name) const
{
  return func_name == "atan2" || func_name == "pow" || func_name == "fmod" ||
         func_name == "copysign" || func_name == "hypot" ||
         func_name == "__ESBMC_remainder";
}

exprt python_math::handle(
  std::string_view func_name,
  exprt operand,
  const nlohmann::json &element)
{
  if (func_name == "sin")
    return handle_sin(std::move(operand), element);
  if (func_name == "cos")
    return handle_cos(std::move(operand), element);
  if (func_name == "exp")
    return handle_exp(std::move(operand), element);
  if (func_name == "atan")
    return handle_atan(std::move(operand), element);
  if (func_name == "log2")
    return handle_log2(std::move(operand), element);
  if (func_name == "tan")
    return handle_tan(std::move(operand), element);
  if (func_name == "asin")
    return handle_asin(std::move(operand), element);
  if (func_name == "sinh")
    return handle_sinh(std::move(operand), element);
  if (func_name == "cosh")
    return handle_cosh(std::move(operand), element);
  if (func_name == "tanh")
    return handle_tanh(std::move(operand), element);
  if (func_name == "log10")
    return handle_log10(std::move(operand), element);
  if (func_name == "expm1")
    return handle_expm1(std::move(operand), element);
  if (func_name == "log1p")
    return handle_log1p(std::move(operand), element);
  if (func_name == "exp2")
    return handle_exp2(std::move(operand), element);
  if (func_name == "asinh")
    return handle_asinh(std::move(operand), element);
  if (func_name == "acosh")
    return handle_acosh(std::move(operand), element);
  if (func_name == "atanh")
    return handle_atanh(std::move(operand), element);
  if (func_name == "fabs")
    return handle_fabs(std::move(operand), element);
  if (func_name == "trunc")
    return handle_trunc(std::move(operand), element);

  return nil_exprt();
}

exprt python_math::handle(
  std::string_view func_name,
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (func_name == "atan2")
    return handle_atan2(std::move(lhs), std::move(rhs), element);
  if (func_name == "pow")
    return handle_pow(std::move(lhs), std::move(rhs), element);
  if (func_name == "fmod")
    return handle_fmod(std::move(lhs), std::move(rhs), element);
  if (func_name == "copysign")
    return handle_copysign(std::move(lhs), std::move(rhs), element);
  if (func_name == "hypot")
    return handle_hypot(std::move(lhs), std::move(rhs), element);
  if (func_name == "__ESBMC_remainder")
    return handle_remainder(std::move(lhs), std::move(rhs), element);
  if (func_name == "ldexp")
    return handle_ldexp(std::move(lhs), rhs, element);

  return nil_exprt();
}

exprt python_math::resolve_symbol(const exprt &operand) const
{
  if (operand.is_symbol())
  {
    symbolt *s = symbol_table.find_symbol(operand.identifier());
    assert(s && "Symbol not found in symbol table");
    return s->get_value();
  }
  return operand;
}

std::optional<BigInt>
python_math::try_fold_int_constant(const exprt &expr) const
{
  // Genuine integer literal.
  if (expr.is_constant())
  {
    if (!(expr.type().is_signedbv() || expr.type().is_unsignedbv()))
      return std::nullopt; // reject float / non-integer constants
    try
    {
      return binary2integer(
        expr.value().as_string(), expr.type().is_signedbv());
    }
    catch (...)
    {
      return std::nullopt;
    }
  }

  // Do NOT resolve a symbol to its symbol-table value. That value holds only
  // the last *statically* assigned constant, which is unsound to fold when the
  // variable is reassigned under control flow: e.g.
  //     n = 2
  //     if c: n = 3
  //     x = 5 ** n
  // leaves the symbol value at 3, so folding would prove `x == 125` even
  // though x is 25 on the `not c` path -- a false negative. The general
  // expression path (goto-symex SSA) keeps such a symbol symbolic; the fold
  // path must do the same. A genuinely single-assigned constant (e.g. a
  // module-level `a = 2`) is still handled correctly: for the base, symex
  // concretises the symbol in the integer multiplication tree, so the result
  // stays exact; for a symbolic exponent it flows to pow() (double) exactly as
  // a bare-symbol exponent already did before this fix (issue #5915).
  if (expr.is_symbol())
    return std::nullopt;

  // +,-,*,/ over sub-expressions that each fold to an integer constant.
  if (is_basic_math_expr(expr) && expr.operands().size() == 2)
  {
    const std::optional<BigInt> l = try_fold_int_constant(expr.operands()[0]);
    if (!l.has_value())
      return std::nullopt;
    const std::optional<BigInt> r = try_fold_int_constant(expr.operands()[1]);
    if (!r.has_value())
      return std::nullopt;

    const irep_idt &id = expr.id();
    if (id == "+")
      return *l + *r;
    if (id == "-")
      return *l - *r;
    if (id == "*")
      return *l * *r;
    if (id == "/" && *r != 0)
      return *l / *r;
  }

  return std::nullopt;
}

exprt python_math::compute_expr(const exprt &expr) const
{
  // Fold to a constant only when the expression is genuinely a compile-time
  // integer; otherwise return it unchanged so callers keep a symbolic encoding
  // rather than a fabricated 0 read from a non-constant operand (issue #5915).
  if (
    std::optional<BigInt> value = try_fold_int_constant(expr);
    value.has_value())
    return from_integer(*value, expr.type());
  return expr;
}

std::optional<double>
python_math::try_resolve_constant_double(const exprt &operand) const
{
  // Do not fold mutable symbols: symbol table values may be stale between
  // assignments (e.g. in chained compound assignments).
  if (operand.is_symbol())
    return std::nullopt;

  exprt resolved = operand;
  // Peel typecasts over constants: build_binary_expression may wrap a
  // constant int in a typecast-to-float. Such casts are value-preserving
  // here since the caller converts to double anyway.
  while (resolved.id() == "typecast" && resolved.operands().size() == 1 &&
         resolved.op0().is_constant())
    resolved = resolved.op0();
  if (!resolved.is_constant())
    return std::nullopt;

  if (resolved.type().is_floatbv())
  {
    ieee_floatt f;
    f.spec = to_floatbv_type(resolved.type());
    f.unpack(binary2integer(resolved.value().as_string(), false));
    return f.to_double();
  }

  if (resolved.type().is_signedbv() || resolved.type().is_unsignedbv())
  {
    const BigInt int_val = binary2integer(
      resolved.value().as_string(), resolved.type().is_signedbv());
    if (resolved.type().is_unsignedbv())
    {
      if (!int_val.is_uint64())
        return std::nullopt;
      return static_cast<double>(int_val.to_uint64());
    }
    if (!int_val.is_int64())
      return std::nullopt;
    return static_cast<double>(int_val.to_int64());
  }

  return std::nullopt;
}

exprt python_math::promote_to_double_if_needed(exprt operand) const
{
  if (operand.type().is_floatbv())
    return operand;

  // Fast path: fold numeric constants directly to double literal to avoid
  // generating extra typecast IR in hot math call paths.
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
  {
    return from_double(*val, double_type());
  }

  // A pointer-typed ("any") operand -- e.g. an unannotated parameter bound to
  // a dynamic-list element, which the frontend types as void* (issue #2848) --
  // has no statically known numeric value. Casting it to double builds an FP
  // operation over a pointer sort, which aborts the SMT backend in
  // get_significand_width() once an FP intrinsic such as ieee_sqrt consumes it
  // (reproduced under --smt-during-symex --bitwuzla; see humaneval/39).
  // Over-approximate soundly with a nondet double rather than emitting the
  // malformed cast; the concrete value is recoverable by annotating the
  // parameter's type.
  if (operand.type().is_pointer())
  {
    log_warning(
      "math on an unannotated (any-typed) value is over-approximated as "
      "nondet; annotate the argument's type for a precise result (#2848)");
    side_effect_expr_nondett nondet(double_type());
    nondet.location() = operand.location();
    return nondet;
  }

  exprt double_operand = exprt("typecast", double_type());
  double_operand.copy_to_operands(operand);
  return double_operand;
}

exprt python_math::build_unary_c_math_call(
  const char *symbol_id,
  const char *display_name,
  exprt operand,
  const nlohmann::json &element)
{
  exprt call = build_c_math_call_expr(
    get_c_math_symbol_cached(symbol_id, display_name),
    double_type(),
    {promote_to_double_if_needed(std::move(operand))});
  call.location() = converter.get_location_from_decl(element);
  return call;
}

const symbolt &python_math::get_c_math_symbol_cached(
  const char *symbol_id,
  const char *display_name)
{
  const std::string_view symbol_key{symbol_id};
  if (
    auto it = c_math_symbol_cache_.find(symbol_key);
    it != c_math_symbol_cache_.end() && it->second != nullptr)
  {
    return *it->second;
  }

  symbolt *symbol = symbol_table.find_symbol(symbol_id);
  if (!symbol)
    throw std::runtime_error(
      std::string(display_name) + " function not found in symbol table");

  c_math_symbol_cache_[symbol_key] = symbol;
  return *symbol;
}

/// pow(x, 0.5) as sqrt(x), which the solver decides far faster (#10552).
/// They differ only where pow takes -0.0 to +0.0 and -inf to +inf (C11
/// F.10.4.4), so those two inputs are guarded.
static exprt sqrt_for_half_power(const expr2tc &x)
{
  const type2tc &type = x->type;
  const expr2tc zero = gen_zero(type);
  expr2tc inf;
  migrate_expr(from_double(INFINITY, migrate_type_back(type)), inf);
  const expr2tc root = ieee_sqrt2tc(
    type, x, symbol2tc(get_int32_type(), "c:@__ESBMC_rounding_mode"));
  return migrate_expr_back(if2tc(
    type,
    and2tc(isinf2tc(x), lessthan2tc(x, zero)),
    inf,
    if2tc(type, equality2tc(x, zero), zero, root)));
}

exprt python_math::handle_power_symbolic(exprt base, exprt exp)
{
  // Convert arguments to double type if needed
  exprt double_base = promote_to_double_if_needed(std::move(base));
  exprt double_exp = promote_to_double_if_needed(std::move(exp));

  // The guards read the base three times, so a call or nondet keeps pow().
  expr2tc x;
  migrate_expr(double_base, x);
  if (try_resolve_constant_double(double_exp) == 0.5 && !contains_sideeffect(x))
    return sqrt_for_half_power(x);

  // Create the function call.
  // Always return double result: Python power with float operands returns float
  return build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@pow", "pow"),
    double_type(),
    {double_base, double_exp});
}

exprt python_math::build_power_expression(const exprt &base, const BigInt &exp)
{
  if (exp == 0)
    return from_integer(1, base.type());
  if (exp == 1)
    return base;

  // For larger exponents, use an iterative exponentiation-by-squaring loop.
  // This keeps O(log n) multiplications without recursive call overhead.
  std::optional<exprt> result;
  exprt factor = base;
  BigInt remaining = exp;

  while (remaining > 0)
  {
    if (remaining % 2 != 0)
    {
      if (!result.has_value())
      {
        result = factor;
      }
      else
      {
        exprt mul_expr("*", base.type());
        mul_expr.copy_to_operands(*result, factor);
        result = mul_expr;
      }
    }

    remaining /= 2;
    if (remaining > 0)
    {
      exprt square("*", base.type());
      square.copy_to_operands(factor, factor);
      factor = square;
    }
  }

  return result.has_value() ? *result : from_integer(1, base.type());
}

/// 2.0 ** n for an integer n, as the IEEE double those bits spell: exact,
/// like pow(), but bit-vector arithmetic the solver need not treat as floating
/// point (#8877).
static exprt power_of_two(const exprt &exponent)
{
  expr2tc n;
  migrate_expr(exponent, n);
  const type2tc i64 = get_int_type(64);
  const type2tc u64 = get_uint_type(64);
  n = typecast2tc(i64, n);
  auto i = [&i64](long v) { return constant_int2tc(i64, BigInt(v)); };
  auto u = [&u64](const char *v) {
    return constant_int2tc(u64, string2integer(v));
  };
  const expr2tc normal =
    shl2tc(u64, typecast2tc(u64, add2tc(i64, n, i(1023))), u("52"));
  const expr2tc subnormal =
    shl2tc(u64, u("1"), typecast2tc(u64, add2tc(i64, n, i(1074))));
  const expr2tc bits = if2tc(
    u64,
    greaterthan2tc(n, i(1023)),
    u("9218868437227405312"), // +inf
    if2tc(
      u64,
      greaterthanequal2tc(n, i(-1022)),
      normal,
      if2tc(u64, greaterthanequal2tc(n, i(-1074)), subnormal, u("0"))));
  return migrate_expr_back(bitcast2tc(double_type2(), bits));
}

exprt python_math::handle_power_symbolic_exponent(exprt lhs, exprt rhs)
{
  if (
    try_fold_int_constant(lhs) == BigInt(2) &&
    config.ansi_c.double_width == 64 &&
    !config.options.get_bool_option("int-encoding"))
    return power_of_two(rhs);
  return handle_power_symbolic(lhs, rhs);
}

exprt python_math::handle_power(exprt lhs, exprt rhs)
{
  // Handle pow symbolically if one of the operands is floatbv
  if (lhs.type().is_floatbv() || rhs.type().is_floatbv())
    return handle_power_symbolic(lhs, rhs);

  // Resolve the exponent first: if it is not a compile-time integer, return
  // early via pow() without resolving the base. A symbolic or nondet-containing
  // exponent (e.g. `2 ** (a + 1)`) must stay symbolic -- folding it silently
  // read an empty value string as 0 (issue #5915). This also correctly handles
  // negative exponents, which Python's ** returns as float.
  // try_fold_int_constant returns nullopt for anything non-constant, so it is
  // safe to call directly.
  const std::optional<BigInt> exponent_opt = try_fold_int_constant(rhs);
  if (!exponent_opt.has_value())
    return handle_power_symbolic_exponent(lhs, rhs);
  const BigInt exponent = *exponent_opt;

  // Negative exponents: Python returns a float (e.g. 2**-1 == 0.5)
  if (exponent < 0)
    return handle_power_symbolic(lhs, rhs);

  // Fast-path exponents before attempting any base constant resolution.
  if (exponent == 0)
    return from_integer(1, lhs.type());
  if (exponent == 1)
    return lhs;

  // Fold the base only when it is genuinely a compile-time integer. A nondet
  // base or a +,-,*,/ tree over a symbolic operand (e.g. `(a // b)`, whose
  // operand is a `/` sub-expression) stays symbolic and flows into the
  // multiplication tree (build_power_expression) below (issue #5915).
  const std::optional<BigInt> resolved_base_value = try_fold_int_constant(lhs);

  // Cap constant folding to keep conversion fast; large symbolic trees are
  // cheaper than huge BigInt powers.
  if (resolved_base_value.has_value() && exponent <= kMaxConstantFoldExponent)
  {
    const BigInt power_value =
      pow_bigint_non_negative(*resolved_base_value, exponent);
    // ESBMC approximates Python int as int64 (see type_handler::get_typet
    // FIXME); reject overflow at fold time rather than letting from_integer
    // silently truncate. Bignum support tracked in #4642.
    const unsigned width = bv_width(lhs.type());
    const bool is_signed = lhs.type().is_signedbv();
    if (!fits_in_width(power_value, width, is_signed))
    {
      // Under --ir the SMT layer drops widths and reasons over unbounded
      // Int. Widen the *result* of ** to the helper type (signedbv(512))
      // so the BigInt survives IR construction. Issue #1964 (Part 2) /
      // #4642. This widening is scoped to the ** result and does not flow
      // back into the lhs operand's type — that's the surgical bound that
      // avoids the OM byte-width coupling discussed in #4653.
      if (
        config.options.get_bool_option("int-encoding") &&
        type_handler::python_int_width() > width)
      {
        const typet wide = type_handler::python_int_typet();
        const unsigned wide_width = type_handler::python_int_width();
        if (fits_in_width(power_value, wide_width, true))
          return from_integer(power_value, wide);
      }
      throw python_int_overflow_excp(
        "Python int overflow: " + integer2string(*resolved_base_value) +
        " ** " + integer2string(exponent) + " = " +
        integer2string(power_value) + " does not fit in " +
        std::to_string(width) +
        "-bit int. ESBMC approximates Python int as a fixed-width "
        "bitvector; arbitrary-precision int support is tracked in "
        "issue #4642.");
    }
    return from_integer(power_value, lhs.type());
  }

  // TODO(#4642): exponents above kMaxConstantFoldExponent fall through to
  // build_power_expression below, which builds a symbolic multiplication tree
  // at the same int64 type — the result still wraps silently on overflow.
  // Full bignum support will close this residual gap.

  // Check resolved base for special cases
  if (resolved_base_value.has_value())
  {
    const BigInt &base = *resolved_base_value;

    // Special cases for constant base
    if (base == 0 && exponent > 0)
      return from_integer(0, lhs.type());
    if (base == 1)
      return from_integer(1, lhs.type());
    if (base == -1)
      return from_integer((exponent % 2 == 0) ? 1 : -1, lhs.type());
  }

  // Build symbolic multiplication tree using exponentiation by squaring for
  // efficiency
  return build_power_expression(lhs, exponent);
}

exprt python_math::handle_modulo(
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (
    std::optional<double> lhs_const = try_resolve_constant_double(lhs),
    rhs_const = try_resolve_constant_double(rhs);
    lhs_const.has_value() && rhs_const.has_value() && *rhs_const != 0.0)
  {
    const double q = std::floor(*lhs_const / *rhs_const);
    const double r = *lhs_const - (q * *rhs_const);
    return from_double(r, double_type());
  }

  // Promote both operands to double if needed
  exprt double_lhs = promote_to_double_if_needed(std::move(lhs));
  exprt double_rhs = promote_to_double_if_needed(std::move(rhs));

  // Create division: x / y
  exprt div_expr("ieee_div", double_type());
  div_expr.copy_to_operands(double_lhs, double_rhs);

  // Create floor(x / y)
  exprt floor_call = build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@floor", "floor"), double_type(), {div_expr});
  floor_call.location() = converter.get_location_from_decl(element);

  // Create floor(x/y) * y
  exprt mult_expr("ieee_mul", double_type());
  mult_expr.copy_to_operands(floor_call, double_rhs);

  // Create x - floor(x/y) * y
  exprt result_expr("ieee_sub", double_type());
  result_expr.copy_to_operands(double_lhs, mult_expr);
  result_expr.location() = converter.get_location_from_decl(element);

  return result_expr;
}

exprt python_math::handle_floor_division(
  const exprt &lhs,
  const exprt &rhs,
  const exprt &bin_expr)
{
  if (
    lhs.type().is_floatbv() || rhs.type().is_floatbv() ||
    bin_expr.type().is_floatbv())
  {
    if (
      std::optional<double> lhs_const = try_resolve_constant_double(lhs),
      rhs_const = try_resolve_constant_double(rhs);
      lhs_const.has_value() && rhs_const.has_value() && *rhs_const != 0.0)
      return from_double(std::floor(*lhs_const / *rhs_const), double_type());

    exprt div_expr("ieee_div", double_type());
    div_expr.copy_to_operands(
      promote_to_double_if_needed(lhs), promote_to_double_if_needed(rhs));

    exprt floor_call = build_c_math_call_expr(
      get_c_math_symbol_cached("c:@F@floor", "floor"),
      double_type(),
      {div_expr});
    floor_call.location() = bin_expr.location();
    return floor_call;
  }

  if (lhs.type().is_signedbv() || lhs.type().is_unsignedbv())
  {
    // Only fold direct constants; folding symbols can become unsound when
    // symbol-table values are not kept in sync after reassignment.
    if (
      lhs.is_constant() && rhs.is_constant() &&
      (rhs.type().is_signedbv() || rhs.type().is_unsignedbv()))
    {
      const BigInt lhs_val =
        binary2integer(lhs.value().as_string(), lhs.type().is_signedbv());
      const BigInt rhs_val =
        binary2integer(rhs.value().as_string(), rhs.type().is_signedbv());

      if (rhs_val != 0)
      {
        BigInt q = lhs_val / rhs_val;
        const BigInt rem = lhs_val % rhs_val;
        const bool sign_diff = (lhs_val < 0) != (rhs_val < 0);
        if (rem != 0 && sign_diff)
          q -= 1;
        return from_integer(q, bin_expr.type());
      }
    }
  }

  typet div_type = bin_expr.type();

  // Built in IREP2 (V.1k keystone): num/den signals, remainder = num % den,
  // and the correction term, all width-reconciled against div_type.
  namespacet ns(symbol_table);
  exprt is_num_neg = build_sign_test(ns, lhs, gen_zero(div_type));
  exprt is_den_neg = build_sign_test(ns, rhs, gen_zero(div_type));

  // remainder != 0
  exprt remainder = build_remainder(ns, lhs, rhs, div_type);
  exprt pos_remainder =
    python_expr::build_notequal(remainder, gen_zero(div_type));

  // diff_signals = is_num_neg ^ is_den_neg;
  // Boolean XOR — `bitxor` over bool-typed operands is malformed and
  // crashes Bitwuzla's BV encoder ("term with unexpected sort"); GitHub #4548.
  exprt diff_signals = python_expr::build_xor(is_num_neg, is_den_neg);

  exprt cond = python_expr::build_and(pos_remainder, diff_signals);

  exprt if_expr =
    python_expr::build_if(cond, gen_one(div_type), gen_zero(div_type));

  // floor_div = (lhs / rhs) - (1 if (lhs % rhs != 0) and (lhs < 0) ^ (rhs < 0)
  // else 0)
  return python_expr::build_sub(bin_expr, if_expr, div_type);
}

exprt python_math::handle_int_modulo(
  const exprt &lhs,
  const exprt &rhs,
  const exprt &bin_expr)
{
  const typet mod_type = bin_expr.type();

  // Fold direct constants (matching handle_floor_division's caution: only
  // literals, never symbols, whose symbol-table value may be stale).
  if (
    lhs.is_constant() && rhs.is_constant() &&
    (lhs.type().is_signedbv() || lhs.type().is_unsignedbv()) &&
    (rhs.type().is_signedbv() || rhs.type().is_unsignedbv()))
  {
    const BigInt lhs_val =
      binary2integer(lhs.value().as_string(), lhs.type().is_signedbv());
    const BigInt rhs_val =
      binary2integer(rhs.value().as_string(), rhs.type().is_signedbv());
    if (rhs_val != 0)
    {
      BigInt rem = lhs_val % rhs_val; // C remainder, sign of dividend
      const bool sign_diff = (lhs_val < 0) != (rhs_val < 0);
      if (rem != 0 && sign_diff)
        rem += rhs_val; // shift to the sign of the divisor (Python)
      return from_integer(rem, mod_type);
    }
  }

  // Symbolic: corrected = rem + (rhs if (rem != 0 and signs_differ) else 0),
  // where rem is the C remainder already in bin_expr. Built in IREP2 (V.1k
  // keystone); rhs is reconciled to mod_type first so the `if` branches
  // (rhs vs. the mod_type-typed zero) share a width, per build_if's
  // then-branch-typed result.
  namespacet ns(symbol_table);
  exprt is_num_neg = build_sign_test(ns, lhs, gen_zero(mod_type));
  exprt is_den_neg = build_sign_test(ns, rhs, gen_zero(mod_type));

  exprt rem_nonzero = python_expr::build_notequal(bin_expr, gen_zero(mod_type));

  // Boolean XOR (not bitxor — see handle_floor_division / GitHub #4548).
  exprt diff_signals = python_expr::build_xor(is_num_neg, is_den_neg);

  exprt cond = python_expr::build_and(rem_nonzero, diff_signals);

  exprt correction = python_expr::build_if(
    cond, reconcile_operand(ns, rhs, mod_type), gen_zero(mod_type));

  exprt result = python_expr::build_add(bin_expr, correction, mod_type);
  result.location() = bin_expr.location();

  return result;
}

void python_math::handle_float_division(exprt &lhs, exprt &rhs, exprt &bin_expr)
  const
{
  const typet float_type = double_type();

  auto promote_to_float = [&](exprt &e) {
    const typet &t = e.type();
    const bool is_integer = type_utils::is_integer_type(t);

    if (!is_integer)
      return;

    // Handle constant integers: convert them to float literals
    if (e.is_constant())
    {
      try
      {
        const bool is_signed = t.is_signedbv();
        const BigInt val = binary2integer(e.value().as_string(), is_signed);
        double float_val;
        if (is_signed)
        {
          if (!val.is_int64())
            throw std::runtime_error("integer constant out of int64 range");
          float_val = static_cast<double>(val.to_int64());
        }
        else
        {
          if (!val.is_uint64())
            throw std::runtime_error("integer constant out of uint64 range");
          float_val = static_cast<double>(val.to_uint64());
        }
        e = from_double(float_val, float_type);
      }
      catch (const std::exception &ex)
      {
        log_error(
          "handle_float_division: failed to promote constant to float: {}",
          ex.what());
      }
    }
    else
    {
      // For non-constant operands (like function parameters), create explicit
      // typecast expression
      e = python_expr::build_plain_typecast(e, float_type);
    }
  };

  promote_to_float(lhs);
  promote_to_float(rhs);

  // Set the result type and operator ID to reflect float division
  bin_expr.type() = float_type;
  bin_expr.id("ieee_div");
}

void python_math::promote_int_to_float(exprt &op, const typet &target_type)
  const
{
  typet &op_type = op.type();

  // Only promote if operand is an integer type
  if (!(type_utils::is_integer_type(op_type)))
    return;

  // Handle constant integers
  if (op.is_constant())
  {
    try
    {
      const BigInt int_val =
        binary2integer(op.value().as_string(), op_type.is_signedbv());
      double as_double;
      if (op_type.is_signedbv())
      {
        if (!int_val.is_int64())
          throw std::runtime_error("integer constant out of int64 range");
        as_double = static_cast<double>(int_val.to_int64());
      }
      else
      {
        if (!int_val.is_uint64())
          throw std::runtime_error("integer constant out of uint64 range");
        as_double = static_cast<double>(int_val.to_uint64());
      }
      op = from_double(as_double, target_type);
    }
    catch (const std::exception &e)
    {
      log_error(
        "math_handler_.promote_int_to_float: Failed to promote constant to "
        "float: {}",
        e.what());
      return;
    }
  }

  // Update the operand type
  op.type() = target_type;

  // Update symbol type info if necessary
  if (op.is_symbol())
    converter.update_symbol(op);
}

exprt python_math::handle_sqrt(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
  {
    // Constant-fold when we have a concrete value that is either:
    //  - non-negative finite, or
    //  - NaN or +/-infinity (IEEE-754 defines std::sqrt for these)
    if (*val >= 0.0 || std::isnan(*val) || std::isinf(*val))
      return from_double(std::sqrt(*val), double_type());
  }
  return build_unary_c_math_call(
    "c:@F@sqrt", "sqrt", std::move(operand), element);
}

/// The built-in types divmod rejects. A class instance may define __divmod__,
/// and an unannotated any_type is unknown here, so neither is rejected.
static bool rejected_by_divmod(const typet &t, const typet &list_type)
{
  return type_utils::is_string_type(t) || type_utils::is_char_type(t) ||
         t.is_array() || t == list_type || t == none_type() ||
         is_complex_type(t);
}

/// The TypeError is planted as a statement ahead of the call, and an (int,
/// int) tuple stands in for the result so a caller that unpacks it still
/// converts.
exprt python_math::raise_divmod_type_error(
  const typet &dividend_type,
  const typet &divisor_type,
  const nlohmann::json &element)
{
  exprt raise = converter.get_exception_handler().gen_exception_raise(
    "TypeError",
    "unsupported operand type(s) for divmod(): '" +
      type_handler_.get_python_type_name(dividend_type) + "' and '" +
      type_handler_.get_python_type_name(divisor_type) + "'");
  raise.location() = converter.get_location_from_decl(element);
  converter.add_instruction(code_expressiont(raise));
  const typet int_t = type_handler_.get_typet(std::string("int"));
  exprt tuple(
    "struct",
    converter.get_tuple_handler().create_tuple_struct_type({int_t, int_t}));
  tuple.copy_to_operands(gen_zero(int_t), gen_zero(int_t));
  return tuple;
}

exprt python_math::handle_divmod(
  exprt dividend,
  exprt divisor,
  const nlohmann::json &element)
{
  // A lambda body or the type-probe pass cannot take the planted raise.
  const typet list_type = type_handler_.get_list_type();
  if (
    converter.safe_to_emit_side_effecting_statement() &&
    (rejected_by_divmod(dividend.type(), list_type) ||
     rejected_by_divmod(divisor.type(), list_type)))
    return raise_divmod_type_error(dividend.type(), divisor.type(), element);

  // An unannotated parameter no call site types is a void* carrier. Read it
  // as an int, as binary arithmetic does, so the divmod lowering stays typed.
  auto is_any_ptr = [](const exprt &e) {
    return e.type().is_pointer() && e.type().subtype().is_empty();
  };
  auto int_like = [this](const exprt &other) {
    const typet &t = other.type();
    return t.is_signedbv() || t.is_unsignedbv()
             ? t
             : type_handler_.get_typet(std::string("int"));
  };
  if (is_any_ptr(dividend))
    dividend = typecast_exprt(dividend, int_like(divisor));
  if (is_any_ptr(divisor))
    divisor = typecast_exprt(divisor, int_like(dividend));
  // A bool operand is an int in arithmetic: divmod(7, True) == (7, 0).
  if (is_bool_type(migrate_type(dividend.type())))
    dividend = typecast_exprt(dividend, int_like(divisor));
  if (is_bool_type(migrate_type(divisor.type())))
    divisor = typecast_exprt(divisor, int_like(dividend));

  // A zero divisor raises a catchable ZeroDivisionError, as `//` and `%` do.
  if (
    converter.can_emit_runtime_guard() &&
    (divisor.type().is_signedbv() || divisor.type().is_unsignedbv() ||
     divisor.type().is_floatbv()))
  {
    dividend =
      converter.hoist_side_effecting_operand(dividend, element, "$divmod_lhs$");
    divisor =
      converter.hoist_side_effecting_operand(divisor, element, "$divmod_rhs$");
    exprt is_zero("=", bool_type());
    is_zero.copy_to_operands(divisor, gen_zero(divisor.type()));
    converter.emit_guarded_raise(
      is_zero,
      "ZeroDivisionError",
      "division by zero",
      converter.get_location_from_decl(element));
  }
  return handle_numeric_divmod(
    std::move(dividend), std::move(divisor), element);
}

exprt python_math::handle_numeric_divmod(
  exprt dividend,
  exprt divisor,
  const nlohmann::json &element)
{
  // Determine the result type (promote to float if either operand is float)
  typet result_type = dividend.type();
  if (dividend.type().is_floatbv() || divisor.type().is_floatbv())
  {
    result_type = double_type();
    if (
      std::optional<double> lhs_const = try_resolve_constant_double(dividend),
      rhs_const = try_resolve_constant_double(divisor);
      lhs_const.has_value() && rhs_const.has_value() && *rhs_const != 0.0)
    {
      const double q = std::floor(*lhs_const / *rhs_const);
      const double r = *lhs_const - (q * *rhs_const);

      // Use the shared tuple struct type (content-based tag) so a divmod
      // result is sort-compatible with a tuple literal of the same element
      // types: a hard-coded "tag-tuple_divmod" tag made `x = divmod(a, b);
      // x == (q, r)` crash on the SMT tuple-sort mismatch.
      struct_typet tuple_type =
        converter.get_tuple_handler().create_tuple_struct_type(
          {result_type, result_type});

      exprt tuple_expr("struct", tuple_type);
      tuple_expr.copy_to_operands(
        from_double(q, result_type), from_double(r, result_type));
      return tuple_expr;
    }

    dividend = promote_to_double_if_needed(std::move(dividend));
    divisor = promote_to_double_if_needed(std::move(divisor));
  }
  else
  {
    exprt resolved_dividend = resolve_symbol(dividend);
    exprt resolved_divisor = resolve_symbol(divisor);
    if (
      resolved_dividend.is_constant() && resolved_divisor.is_constant() &&
      (resolved_divisor.type().is_signedbv() ||
       resolved_divisor.type().is_unsignedbv()))
    {
      const BigInt lhs_val = binary2integer(
        resolved_dividend.value().as_string(),
        resolved_dividend.type().is_signedbv());
      const BigInt rhs_val = binary2integer(
        resolved_divisor.value().as_string(),
        resolved_divisor.type().is_signedbv());
      if (rhs_val != 0)
      {
        BigInt q = lhs_val / rhs_val;
        BigInt r = lhs_val % rhs_val;
        if (r != 0 && ((lhs_val < 0) != (rhs_val < 0)))
        {
          q -= 1;
          r += rhs_val;
        }

        struct_typet tuple_type =
          converter.get_tuple_handler().create_tuple_struct_type(
            {result_type, result_type});

        exprt tuple_expr("struct", tuple_type);
        tuple_expr.copy_to_operands(
          from_integer(q, result_type), from_integer(r, result_type));
        return tuple_expr;
      }
    }
  }

  // Calculate quotient: a // b (floor division)
  exprt quotient;
  if (result_type.is_floatbv())
  {
    // For floats, use floor(a / b)
    exprt div_expr("ieee_div", result_type);
    div_expr.copy_to_operands(dividend, divisor);

    exprt floor_call = build_c_math_call_expr(
      get_c_math_symbol_cached("c:@F@floor", "floor"), result_type, {div_expr});
    floor_call.location() = converter.get_location_from_decl(element);
    quotient = floor_call;
  }
  else
  {
    // For integers, use integer division then apply floor division logic
    exprt int_div("/", result_type);
    int_div.copy_to_operands(dividend, divisor);
    quotient = handle_floor_division(dividend, divisor, int_div);
  }

  // Calculate remainder: a % b
  // Python's remainder: a - (a // b) * b
  // This ensures the remainder has the same sign as the divisor
  exprt remainder;
  if (result_type.is_floatbv())
  {
    remainder = handle_modulo(dividend, divisor, element);
  }
  else
  {
    // For integers, compute: remainder = dividend - quotient * divisor
    // This matches Python's semantics: divmod(a, b) = (q, r) where a = q*b + r
    exprt quotient_times_divisor("*", result_type);
    quotient_times_divisor.copy_to_operands(quotient, divisor);

    remainder = exprt("-", result_type);
    remainder.copy_to_operands(dividend, quotient_times_divisor);
  }

  // Create a tuple struct to hold both values
  struct_typet tuple_type =
    converter.get_tuple_handler().create_tuple_struct_type(
      {result_type, result_type});

  // Build the tuple expression
  exprt tuple_expr("struct", tuple_type);
  tuple_expr.copy_to_operands(quotient, remainder);

  return tuple_expr;
}

exprt python_math::handle_sin(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::sin(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@sin", "sin", std::move(operand), element);
}

exprt python_math::handle_cos(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::cos(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@cos", "cos", std::move(operand), element);
}

exprt python_math::handle_exp(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::exp(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@exp", "exp", std::move(operand), element);
}

exprt python_math::handle_log(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val > 0.0)
    return from_double(std::log(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@log", "log", std::move(operand), element);
}

exprt python_math::handle_acos(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val >= -1.0 && *val <= 1.0)
    return from_double(std::acos(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@acos", "acos", std::move(operand), element);
}

exprt python_math::handle_atan(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::atan(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@atan", "atan", std::move(operand), element);
}

exprt python_math::handle_atan2(
  exprt y_operand,
  exprt x_operand,
  const nlohmann::json &element)
{
  if (
    std::optional<double> y_const = try_resolve_constant_double(y_operand),
    x_const = try_resolve_constant_double(x_operand);
    y_const.has_value() && x_const.has_value())
  {
    return from_double(std::atan2(*y_const, *x_const), double_type());
  }

  y_operand = promote_to_double_if_needed(std::move(y_operand));
  x_operand = promote_to_double_if_needed(std::move(x_operand));

  // Create the function call expression
  exprt atan2_call = build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@atan2", "atan2"),
    double_type(),
    {y_operand, x_operand});
  atan2_call.location() = converter.get_location_from_decl(element);

  return atan2_call;
}

exprt python_math::handle_log2(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val > 0.0)
  {
    // Avoid platform/libm rounding noise for exact powers of two.
    int exponent = 0;
    const double mantissa = std::frexp(*val, &exponent);
    if (mantissa == 0.5)
      return from_double(static_cast<double>(exponent - 1), double_type());

    return from_double(std::log2(*val), double_type());
  }

  return build_unary_c_math_call(
    "c:@F@log2", "log2", std::move(operand), element);
}

exprt python_math::handle_pow(
  exprt base,
  exprt exp,
  const nlohmann::json &element)
{
  if (
    std::optional<double> base_const = try_resolve_constant_double(base),
    exp_const = try_resolve_constant_double(exp);
    base_const.has_value() && exp_const.has_value())
  {
    return from_double(std::pow(*base_const, *exp_const), double_type());
  }

  exprt pow_call = handle_power_symbolic(std::move(base), std::move(exp));
  pow_call.location() = converter.get_location_from_decl(element);

  return pow_call;
}

exprt python_math::handle_fabs(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::fabs(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@fabs", "fabs", std::move(operand), element);
}

exprt python_math::handle_trunc(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && std::isfinite(*val))
  {
    const double truncated = std::trunc(*val);
    const double ll_min =
      static_cast<double>(std::numeric_limits<long long>::min());
    const double ll_max =
      static_cast<double>(std::numeric_limits<long long>::max());
    if (truncated >= ll_min && truncated <= ll_max)
      return from_integer(
        static_cast<long long>(truncated), long_long_int_type());
  }

  operand = converter.guard_nonfinite_float_to_int(std::move(operand), element);
  exprt trunc_call =
    build_unary_c_math_call("c:@F@trunc", "trunc", std::move(operand), element);
  exprt to_int("typecast", long_long_int_type());
  to_int.copy_to_operands(trunc_call);
  return to_int;
}

exprt python_math::handle_fmod(
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (
    std::optional<double> lhs_const = try_resolve_constant_double(lhs),
    rhs_const = try_resolve_constant_double(rhs);
    lhs_const.has_value() && rhs_const.has_value() && *rhs_const != 0.0)
  {
    return from_double(std::fmod(*lhs_const, *rhs_const), double_type());
  }

  lhs = promote_to_double_if_needed(std::move(lhs));
  rhs = promote_to_double_if_needed(std::move(rhs));

  // Create the function call expression
  exprt fmod_call = build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@fmod", "fmod"), double_type(), {lhs, rhs});
  fmod_call.location() = converter.get_location_from_decl(element);

  return fmod_call;
}

exprt python_math::handle_ldexp(
  exprt x,
  const exprt &i,
  const nlohmann::json &element)
{
  if (!type_utils::is_integer_type(i.type()) && !i.type().is_bool())
    return nil_exprt();
  // C's ldexp takes an int. Past 2200 every finite nonzero x has already
  // overflowed or underflowed (2^-1074 to 2^1024 spans 2098), so clamp.
  const typet wide = long_long_int_type();
  const exprt n = typecast_exprt(i, wide);
  const exprt high = from_integer(2200, wide);
  const exprt low = from_integer(-2200, wide);
  const exprt clamped = if_exprt(
    binary_relation_exprt(n, ">", high),
    high,
    if_exprt(binary_relation_exprt(n, "<", low), low, n));
  exprt call = build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@ldexp", "ldexp"),
    double_type(),
    {promote_to_double_if_needed(std::move(x)),
     typecast_exprt(clamped, int_type())});
  call.location() = converter.get_location_from_decl(element);
  return call;
}

exprt python_math::handle_copysign(
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (
    std::optional<double> lhs_const = try_resolve_constant_double(lhs),
    rhs_const = try_resolve_constant_double(rhs);
    lhs_const.has_value() && rhs_const.has_value())
  {
    return from_double(std::copysign(*lhs_const, *rhs_const), double_type());
  }

  lhs = promote_to_double_if_needed(std::move(lhs));
  rhs = promote_to_double_if_needed(std::move(rhs));

  // Create the function call expression
  exprt copysign_call = build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@copysign", "copysign"),
    double_type(),
    {lhs, rhs});
  copysign_call.location() = converter.get_location_from_decl(element);

  return copysign_call;
}

exprt python_math::handle_tan(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::tan(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@tan", "tan", std::move(operand), element);
}

exprt python_math::handle_asin(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val >= -1.0 && *val <= 1.0)
    return from_double(std::asin(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@asin", "asin", std::move(operand), element);
}

exprt python_math::handle_sinh(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::sinh(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@sinh", "sinh", std::move(operand), element);
}

exprt python_math::handle_cosh(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::cosh(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@cosh", "cosh", std::move(operand), element);
}

exprt python_math::handle_tanh(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::tanh(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@tanh", "tanh", std::move(operand), element);
}

exprt python_math::handle_log10(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val > 0.0)
    return from_double(std::log10(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@log10", "log10", std::move(operand), element);
}

exprt python_math::handle_expm1(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::expm1(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@expm1", "expm1", std::move(operand), element);
}

exprt python_math::handle_log1p(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val > -1.0)
    return from_double(std::log1p(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@log1p", "log1p", std::move(operand), element);
}

exprt python_math::handle_exp2(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::exp2(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@exp2", "exp2", std::move(operand), element);
}

exprt python_math::handle_asinh(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value())
    return from_double(std::asinh(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@asinh", "asinh", std::move(operand), element);
}

exprt python_math::handle_acosh(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && *val >= 1.0)
    return from_double(std::acosh(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@acosh", "acosh", std::move(operand), element);
}

exprt python_math::handle_atanh(exprt operand, const nlohmann::json &element)
{
  if (
    std::optional<double> val = try_resolve_constant_double(operand);
    val.has_value() && std::fabs(*val) < 1.0)
    return from_double(std::atanh(*val), double_type());

  return build_unary_c_math_call(
    "c:@F@atanh", "atanh", std::move(operand), element);
}

exprt python_math::handle_hypot(
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (
    std::optional<double> lhs_const = try_resolve_constant_double(lhs),
    rhs_const = try_resolve_constant_double(rhs);
    lhs_const.has_value() && rhs_const.has_value())
  {
    return from_double(std::hypot(*lhs_const, *rhs_const), double_type());
  }

  lhs = promote_to_double_if_needed(std::move(lhs));
  rhs = promote_to_double_if_needed(std::move(rhs));

  // Create the function call expression
  exprt hypot_call = build_c_math_call_expr(
    get_c_math_symbol_cached("c:@F@hypot", "hypot"), double_type(), {lhs, rhs});
  hypot_call.location() = converter.get_location_from_decl(element);

  return hypot_call;
}

exprt python_math::handle_remainder(
  exprt lhs,
  exprt rhs,
  const nlohmann::json &element)
{
  if (
    std::optional<double> lhs_const = try_resolve_constant_double(lhs),
    rhs_const = try_resolve_constant_double(rhs);
    lhs_const.has_value() && rhs_const.has_value())
  {
    return from_double(
      std::remainder(*lhs_const, *rhs_const), double_type());
  }

  lhs = promote_to_double_if_needed(std::move(lhs));
  rhs = promote_to_double_if_needed(std::move(rhs));

  exprt remainder = python_frontend::ieee_op("ieee_rem", lhs, rhs);
  remainder.location() = converter.get_location_from_decl(element);

  return remainder;
}

exprt python_math::handle_dist(exprt p, exprt q, const nlohmann::json &element)
{
  // Both arguments must be tuples (struct types with tag-tuple prefix)
  if (!p.type().is_struct() || !q.type().is_struct())
    throw std::runtime_error("math.dist() arguments must be tuples");

  const struct_typet &p_type = to_struct_type(p.type());
  const struct_typet &q_type = to_struct_type(q.type());

  if (
    p_type.tag().as_string().find("tag-tuple") != 0 ||
    q_type.tag().as_string().find("tag-tuple") != 0)
    throw std::runtime_error("math.dist() arguments must be tuples");

  size_t p_size = p_type.components().size();
  size_t q_size = q_type.components().size();

  if (p_size != q_size)
    throw std::runtime_error(
      "math.dist() requires both points to have the same number of dimensions");

  if (p_size == 0)
    throw std::runtime_error("math.dist() requires non-empty points");

  // Fast path: if both points resolve to concrete tuple literals, fold the
  // entire distance expression to a single constant.
  exprt resolved_p = resolve_symbol(p);
  exprt resolved_q = resolve_symbol(q);
  if (
    resolved_p.id() == "struct" && resolved_q.id() == "struct" &&
    resolved_p.operands().size() == p_size &&
    resolved_q.operands().size() == q_size)
  {
    double sum_sq = 0.0;
    bool all_constant_numeric = true;
    for (size_t i = 0; i < p_size; ++i)
    {
      std::optional<double> pi =
        try_resolve_constant_double(resolved_p.operands()[i]);
      std::optional<double> qi =
        try_resolve_constant_double(resolved_q.operands()[i]);
      if (!pi.has_value() || !qi.has_value())
      {
        all_constant_numeric = false;
        break;
      }
      const double diff = *pi - *qi;
      sum_sq += diff * diff;
    }

    if (all_constant_numeric)
      return from_double(std::sqrt(sum_sq), double_type());
  }

  // Build sum of squared differences: (p[0]-q[0])^2 + (p[1]-q[1])^2 + ...
  // Use ieee_* operations for floating-point arithmetic
  exprt rounding_mode = symbol_exprt("c:@__ESBMC_rounding_mode", int_type());

  exprt total = exprt();
  for (size_t i = 0; i < p_size; i++)
  {
    std::string member_name = "element_" + std::to_string(i);
    const typet &comp_type = p_type.components()[i].type();

    exprt pi = math_member(p, member_name, comp_type);
    exprt qi = math_member(q, member_name, q_type.components()[i].type());

    // Cast to double if needed
    if (!pi.type().is_floatbv())
    {
      exprt casted = exprt("typecast", double_type());
      casted.copy_to_operands(pi);
      pi = casted;
    }
    if (!qi.type().is_floatbv())
    {
      exprt casted = exprt("typecast", double_type());
      casted.copy_to_operands(qi);
      qi = casted;
    }

    // d = p[i] - q[i]
    exprt diff("ieee_sub", double_type());
    diff.copy_to_operands(pi, qi);
    diff.add("rounding_mode") = rounding_mode;

    // d * d
    exprt sq("ieee_mul", double_type());
    sq.copy_to_operands(diff, diff);
    sq.add("rounding_mode") = rounding_mode;

    if (i == 0)
      total = sq;
    else
    {
      exprt sum("ieee_add", double_type());
      sum.copy_to_operands(total, sq);
      sum.add("rounding_mode") = rounding_mode;
      total = sum;
    }
  }

  // Return sqrt(total) using ieee_sqrt (SMT-level intrinsic)
  exprt sqrt_expr("ieee_sqrt", double_type());
  sqrt_expr.copy_to_operands(total);
  sqrt_expr.add("rounding_mode") = rounding_mode;
  sqrt_expr.location() = converter.get_location_from_decl(element);

  return sqrt_expr;
}
