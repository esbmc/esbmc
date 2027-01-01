#include <python-frontend/math/complex_handler.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/math/python_math.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python_expr_builder.h>

#include <irep2/irep2_utils.h>
#include <map>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/irep/migrate.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>

#include <limits>

using python_expr::rounding_mode;

// -----------------------------------------------------------------------
// Construction
// -----------------------------------------------------------------------

complex_handler::complex_handler(
  python_converter &converter,
  contextt &symbol_table,
  type_handler &type_handler_ref)
  : converter_(converter),
    symbol_table_(symbol_table),
    type_handler_(type_handler_ref)
{
}

// -----------------------------------------------------------------------
// Cache helpers
// -----------------------------------------------------------------------

void complex_handler::clear_cache() const
{
  symbol_cache_.clear();
}

const symbolt *complex_handler::find_cached_symbol(const std::string &id) const
{
  auto it = symbol_cache_.find(id);
  if (it != symbol_cache_.end())
    return it->second;
  const symbolt *s = symbol_table_.find_symbol(id);
  symbol_cache_[id] = s;
  return s;
}

// -----------------------------------------------------------------------
// Shared IEEE / complex arithmetic helpers
// -----------------------------------------------------------------------

namespace
{
// 0.0 - x
expr2tc negated(const expr2tc &x)
{
  const type2tc dt = double_type2();
  return ieee_sub2tc(dt, from_double(0.0, dt), x, rounding_mode());
}

// (a+bi)(c+di) = (ac-bd)+(ad+bc)i
expr2tc complex_mul(const expr2tc &x, const expr2tc &y)
{
  const type2tc dt = double_type2();
  const expr2tc rm = rounding_mode();
  const expr2tc a = complex_part(x, "real");
  const expr2tc b = complex_part(x, "imag");
  const expr2tc c = complex_part(y, "real");
  const expr2tc d = complex_part(y, "imag");

  const expr2tc ac = ieee_mul2tc(dt, a, c, rm);
  const expr2tc bd = ieee_mul2tc(dt, b, d, rm);
  const expr2tc ad = ieee_mul2tc(dt, a, d, rm);
  const expr2tc bc = ieee_mul2tc(dt, b, c, rm);
  return complex_value(
    ieee_sub2tc(dt, ac, bd, rm), ieee_add2tc(dt, ad, bc, rm));
}
} // namespace

exprt complex_handler::complex_div(
  const expr2tc &x,
  const expr2tc &y,
  const nlohmann::json &loc_source) const
{
  const type2tc dt2 = double_type2();
  const expr2tc rm = rounding_mode();
  const expr2tc zero = from_double(0.0, dt2);
  const expr2tc xr = complex_part(x, "real");
  const expr2tc xi = complex_part(x, "imag");
  const expr2tc yr = complex_part(y, "real");
  const expr2tc yi = complex_part(y, "imag");

  auto ieee_mul = [&](const expr2tc &a, const expr2tc &b) {
    return ieee_mul2tc(dt2, a, b, rm);
  };
  const expr2tc ac = ieee_mul(xr, yr);
  const expr2tc bd = ieee_mul(xi, yi);
  const expr2tc bc = ieee_mul(xi, yr);
  const expr2tc ad = ieee_mul(xr, yi);
  const expr2tc c2 = ieee_mul(yr, yr);
  const expr2tc d2 = ieee_mul(yi, yi);

  const expr2tc numer_real = ieee_add2tc(dt2, ac, bd, rm);
  const expr2tc numer_imag = ieee_sub2tc(dt2, bc, ad, rm);
  const expr2tc denom = ieee_add2tc(dt2, c2, d2, rm);

  exprt normal_result = migrate_expr_back(complex_value(
    ieee_div2tc(dt2, numer_real, denom, rm),
    ieee_div2tc(dt2, numer_imag, denom, rm)));

  // Runtime ZeroDivisionError guard — denom==0 iff yr==0 AND yi==0.
  exprt denom_is_zero =
    migrate_expr_back(and2tc(equality2tc(yr, zero), equality2tc(yi, zero)));

  exprt raise_zdiv = converter_.get_exception_handler().gen_exception_raise(
    "ZeroDivisionError", "complex division by zero");

  locationt loc = converter_.get_location_from_decl(loc_source);
  raise_zdiv.location() = loc;
  raise_zdiv.location().user_provided(true);

  code_expressiont raise_code(raise_zdiv);
  raise_code.location() = loc;

  code_ifthenelset guard;
  guard.cond() = std::move(denom_is_zero);
  guard.then_case() = std::move(raise_code);
  guard.location() = std::move(loc);
  guard.location().property("skipped");

  converter_.current_block->copy_to_operands(guard);
  return normal_result;
}

exprt complex_handler::complex_log(
  const exprt &z,
  const nlohmann::json &loc_source) const
{
  const type2tc dt2 = double_type2();
  const expr2tc rm = rounding_mode();
  const expr2tc z2 = migrate_expr(z);
  const expr2tc real = complex_part(z2, "real");
  const expr2tc imag = complex_part(z2, "imag");
  exprt zr = migrate_expr_back(real);
  exprt zi = migrate_expr_back(imag);

  // |z|^2
  const expr2tc squared = ieee_add2tc(
    dt2,
    ieee_mul2tc(dt2, real, real, rm),
    ieee_mul2tc(dt2, imag, imag, rm),
    rm);
  exprt abs_z = converter_.get_math_handler().handle_sqrt(
    migrate_expr_back(squared), loc_source);
  if (abs_z.statement() == "cpp-throw")
    return abs_z;

  exprt ln_abs = converter_.get_math_handler().handle_log(abs_z, loc_source);
  if (ln_abs.statement() == "cpp-throw")
    return ln_abs;

  exprt arg_z = converter_.get_math_handler().handle_atan2(zi, zr, loc_source);
  if (arg_z.statement() == "cpp-throw")
    return arg_z;

  return make_complex(ln_abs, arg_z);
}

exprt complex_handler::complex_exp(
  const expr2tc &z,
  const nlohmann::json &loc_source) const
{
  exprt zr = migrate_expr_back(complex_part(z, "real"));
  exprt zi = migrate_expr_back(complex_part(z, "imag"));

  exprt exp_real = converter_.get_math_handler().handle_exp(zr, loc_source);
  if (exp_real.statement() == "cpp-throw")
    return exp_real;

  exprt cos_imag = converter_.get_math_handler().handle_cos(zi, loc_source);
  if (cos_imag.statement() == "cpp-throw")
    return cos_imag;

  exprt sin_imag = converter_.get_math_handler().handle_sin(zi, loc_source);
  if (sin_imag.statement() == "cpp-throw")
    return sin_imag;

  const type2tc dt2 = double_type2();
  const expr2tc rm = rounding_mode();
  const expr2tc er = migrate_expr(exp_real);
  const expr2tc ci = migrate_expr(cos_imag);
  const expr2tc si = migrate_expr(sin_imag);
  return migrate_expr_back(
    complex_value(ieee_mul2tc(dt2, er, ci, rm), ieee_mul2tc(dt2, er, si, rm)));
}

// -----------------------------------------------------------------------
// Numeric normalisation helpers
// -----------------------------------------------------------------------

exprt complex_handler::promote_int_arith_to_double(
  const exprt &input_expr,
  std::size_t depth) const
{
  if (depth > 64)
    return python_expr::build_plain_typecast(input_expr, cached_double_type());

  if (input_expr.statement() == "cpp-throw")
    return input_expr;

  const irep_idt id = input_expr.id();
  if (
    (id == "+" || id == "-" || id == "*" || id == "/") &&
    input_expr.operands().size() == 2)
  {
    exprt lhs = promote_int_arith_to_double(input_expr.op0(), depth + 1);
    if (lhs.statement() == "cpp-throw")
      return lhs;
    exprt rhs = promote_int_arith_to_double(input_expr.op1(), depth + 1);
    if (rhs.statement() == "cpp-throw")
      return rhs;

    // V.3: build the IEEE node in IREP2 and back-migrate, like complex_mul.
    // migrate_expr defaults a two-operand legacy ieee_* to this same
    // __ESBMC_rounding_mode symbol (migrate.cpp), and migrate_expr_back writes
    // it as a `rounding_mode` attribute rather than a third operand — so a
    // nested node re-migrates through the same arm rather than splice_expr,
    // and the tree this recursion builds stays byte-identical to the legacy
    // one.
    const type2tc dt2 = double_type2();
    const expr2tc rm = rounding_mode();
    expr2tc l2;
    expr2tc r2;
    migrate_expr(lhs, l2);
    migrate_expr(rhs, r2);

    return migrate_expr_back(
      id == "+"   ? ieee_add2tc(dt2, l2, r2, rm)
      : id == "-" ? ieee_sub2tc(dt2, l2, r2, rm)
      : id == "*" ? ieee_mul2tc(dt2, l2, r2, rm)
                  : ieee_div2tc(dt2, l2, r2, rm));
  }

  const typet &dt = cached_double_type();
  if (input_expr.type() == dt)
    return input_expr;

  const typet &expr_type = input_expr.type();
  if (!type_utils::is_number_type(python_expr::scalar_probe_type(expr_type)))
    return input_expr;

  return python_expr::build_plain_typecast(input_expr, dt);
}

exprt complex_handler::normalize_numeric_expr(const exprt &value) const
{
  if (value.statement() == "cpp-throw")
    return value;
  if (is_complex_type(value.type()))
    return value;

  const type2tc value_type = python_expr::scalar_probe_type(value.type());
  if (
    is_signedbv_type(value_type) || is_unsignedbv_type(value_type) ||
    is_bool_type(value_type))
    return promote_int_arith_to_double(value, 0);

  return value;
}

// -----------------------------------------------------------------------
// Public entry points
// -----------------------------------------------------------------------

static std::string op_symbol(const std::string &op_name)
{
  static const std::map<std::string, std::string> symbols = {
    {"Add", "+"}, {"Sub", "-"}, {"Mult", "*"}, {"Div", "/"}, {"Pow", "**"}};
  const auto symbol = symbols.find(op_name);
  return symbol == symbols.end() ? op_name : symbol->second;
}

// A complex number with an array, or a complex64 element, follows NumPy. Nil
// for a pair of Python numbers.
// NEP 50: a Python number compared with a complex64 scalar is complex64 too.
exprt complex_handler::compare_complex64_with_number(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element) const
{
  if (
    element.value("_type", "") != "Compare" ||
    is_complex64_type(lhs.type()) == is_complex64_type(rhs.type()))
    return nil_exprt();
  const bool left_narrow = is_complex64_type(lhs.type());
  const exprt &other = left_narrow ? rhs : lhs;
  const nlohmann::json &other_node =
    left_narrow ? element["comparators"][0] : element["left"];
  if (!converter_.is_weak_numpy_operand(other_node, other.type()))
    return nil_exprt();
  const exprt wide = promote_to_complex(other);
  const exprt rounded = complex_as_element(
    complex_part(wide, "real"),
    complex_part(wide, "imag"),
    left_narrow ? lhs.type() : rhs.type());
  return handle_binary_op(
    op, left_narrow ? lhs : rounded, left_narrow ? rounded : rhs, element);
}

exprt complex_handler::numpy_complex_operation(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element) const
{
  const exprt compared = compare_complex64_with_number(op, lhs, rhs, element);
  if (!compared.is_nil())
    return compared;
  if (
    element.value("_type", "") == "AugAssign" && lhs.type().is_array() &&
    !type_utils::is_numpy_complex_array(lhs.type()))
    throw std::runtime_error(
      "TypeError: an in-place numpy operation that cannot cast its result to "
      "the array's dtype is not supported");
  if (
    element.value("_type", "") != "BinOp" ||
    (!lhs.type().is_array() && !rhs.type().is_array() &&
     !type_utils::is_numpy_scalar_type(lhs.type()) &&
     !type_utils::is_numpy_scalar_type(rhs.type())))
    return nil_exprt();
  exprt x = lhs;
  exprt y = rhs;
  return converter_.numpy_or_array_operation(
    op, x, y, element["left"], element["right"], element);
}

exprt complex_handler::handle_binary_op(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element) const
{
  clear_cache();

  const exprt numpy_result = numpy_complex_operation(op, lhs, rhs, element);
  if (!numpy_result.is_nil())
    return numpy_result;

  // ---- helper lambdas (lightweight, capturing *this) ----

  auto expr_python_type_name = [&](const exprt &e) -> std::string {
    const typet &t = e.type();
    if (is_complex_type(t))
      return "complex";
    const type2tc t2 = python_expr::scalar_probe_type(t);
    if (is_bool_type(t2))
      return "bool";
    if (is_floatbv_type(t2))
      return "float";
    if (is_signedbv_type(t2) || is_unsignedbv_type(t2))
      return "int";
    if (t.is_array() && type_utils::is_char_integer(t.subtype()))
      return "str";
    if (t.is_array())
      return "bytes";
    return type_handler_.type_to_string(t);
  };

  auto raise_complex_type_error = [&](const std::string &msg) -> exprt {
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", msg);
  };

  auto is_real_numeric = [](const typet &t) -> bool {
    return type_utils::is_number_type(python_expr::scalar_probe_type(t));
  };

  auto is_compatible_numeric = [&](const exprt &e) -> bool {
    return is_complex_type(e.type()) || is_real_numeric(e.type());
  };

  // ---- reject unsupported operations ----

  if (op == "Lt" || op == "LtE" || op == "Gt" || op == "GtE")
    return raise_complex_type_error(
      "no ordering relation is defined for complex numbers");

  if (op == "FloorDiv" || op == "Mod")
    return raise_complex_type_error(
      "can't take floor or mod of complex number");

  // ---- Pow ----

  if (op == "Pow")
  {
    if (!is_compatible_numeric(lhs) || !is_compatible_numeric(rhs))
      return raise_complex_type_error(
        "unsupported operand type(s) for " + op_symbol(op) + ": '" +
        expr_python_type_name(lhs) + "' and '" + expr_python_type_name(rhs) +
        "'");

    exprt lhs_complex = promote_to_complex(lhs);
    if (lhs_complex.statement() == "cpp-throw")
      return lhs_complex;

    exprt resolved_rhs = rhs;
    if (rhs.is_symbol())
    {
      const symbolt *s = find_cached_symbol(rhs.identifier().as_string());
      if (s && !s->get_value().is_nil())
        resolved_rhs = s->get_value();
    }
    else if (
      rhs.id() == "+" || rhs.id() == "-" || rhs.id() == "*" || rhs.id() == "/")
    {
      resolved_rhs = converter_.get_math_handler().compute_expr(rhs);
    }
    if (resolved_rhs.statement() == "cpp-throw")
      return resolved_rhs;

    BigInt exponent_big;
    bool has_integer_exponent = false;

    if (resolved_rhs.is_true())
    {
      exponent_big = BigInt(1);
      has_integer_exponent = true;
    }
    else if (resolved_rhs.is_false())
    {
      exponent_big = BigInt(0);
      has_integer_exponent = true;
    }
    else if (
      resolved_rhs.id() == "unary-" && resolved_rhs.operands().size() == 1)
    {
      BigInt inner;
      if (!to_integer(resolved_rhs.op0(), inner))
      {
        exponent_big = -inner;
        has_integer_exponent = true;
      }
    }
    else if (
      resolved_rhs.id() == "unary+" && resolved_rhs.operands().size() == 1)
    {
      BigInt inner;
      if (!to_integer(resolved_rhs.op0(), inner))
      {
        exponent_big = std::move(inner);
        has_integer_exponent = true;
      }
    }
    else if (!to_integer(resolved_rhs, exponent_big))
    {
      has_integer_exponent = true;
    }

    if (!has_integer_exponent)
    {
      exprt rhs_complex = promote_to_complex(resolved_rhs);
      if (rhs_complex.statement() == "cpp-throw")
        return rhs_complex;

      exprt lhs_log = complex_log(lhs_complex, element);
      if (lhs_log.statement() == "cpp-throw")
        return lhs_log;

      const expr2tc exponent2 = migrate_expr(rhs_complex);
      const expr2tc log2 = migrate_expr(lhs_log);
      return complex_exp(complex_mul(exponent2, log2), element);
    }

    static const BigInt min_long = BigInt(std::numeric_limits<long>::min());
    static const BigInt max_long = BigInt(std::numeric_limits<long>::max());
    if (exponent_big < min_long || exponent_big > max_long)
    {
      return raise_complex_type_error(
        "complex exponent out of supported integer range");
    }

    const long exponent = exponent_big.to_int64();

    // Budget limit: for |exponent| > 16, inline binary-exponentiation
    // creates too many IR nodes (each complex_mul is ~8 IEEE ops).
    // Fall back to exp(n * log(z)) which produces a fixed-size IR tree.
    static constexpr long MAX_COMPLEX_POW_INLINE = 16;

    if (exponent > MAX_COMPLEX_POW_INLINE || exponent < -MAX_COMPLEX_POW_INLINE)
    {
      exprt lhs_log = complex_log(lhs_complex, element);
      if (lhs_log.statement() == "cpp-throw")
        return lhs_log;
      const type2tc dt = double_type2();
      const expr2tc exp_complex = complex_value(
        from_double(static_cast<double>(exponent), dt), from_double(0.0, dt));
      return complex_exp(
        complex_mul(exp_complex, migrate_expr(lhs_log)), element);
    }

    const type2tc dt = double_type2();
    const expr2tc one =
      complex_value(from_double(1.0, dt), from_double(0.0, dt));

    auto pow_nonnegative = [&](unsigned long long exponent_abs) {
      expr2tc acc = one;
      expr2tc base = migrate_expr(lhs_complex);

      while (exponent_abs > 0)
      {
        if ((exponent_abs & 1ULL) != 0ULL)
          acc = complex_mul(acc, base);

        exponent_abs >>= 1U;
        if (exponent_abs > 0)
          base = complex_mul(base, base);
      }

      return acc;
    };

    if (exponent >= 0)
      return migrate_expr_back(
        pow_nonnegative(static_cast<unsigned long long>(exponent)));

    if (exponent == std::numeric_limits<long>::min())
    {
      return raise_complex_type_error(
        "complex exponent out of supported integer range");
    }

    const unsigned long long exponent_abs =
      static_cast<unsigned long long>(-exponent);
    return complex_div(one, pow_nonnegative(exponent_abs), element);
  }

  // ---- Add / Sub / Mult / Div / Eq / NotEq ----

  if (
    op == "Add" || op == "Sub" || op == "Mult" || op == "Div" || op == "Eq" ||
    op == "NotEq")
  {
    if (op == "Eq" || op == "NotEq")
    {
      if (!is_compatible_numeric(lhs) || !is_compatible_numeric(rhs))
        return gen_boolean(op == "NotEq");
    }
    else
    {
      if (!is_compatible_numeric(lhs) || !is_compatible_numeric(rhs))
        return raise_complex_type_error(
          "unsupported operand type(s) for " + op_symbol(op) + ": '" +
          expr_python_type_name(lhs) + "' and '" + expr_python_type_name(rhs) +
          "'");
    }

    exprt lhs_complex = promote_to_complex(lhs);
    exprt rhs_complex = promote_to_complex(rhs);
    if (lhs_complex.statement() == "cpp-throw")
      return lhs_complex;
    if (rhs_complex.statement() == "cpp-throw")
      return rhs_complex;

    const type2tc dt2 = double_type2();
    const expr2tc rm = rounding_mode();
    const expr2tc lhs2 = migrate_expr(lhs_complex);
    const expr2tc rhs2 = migrate_expr(rhs_complex);

    // Includes the ZeroDivisionError guard.
    if (op == "Div")
      return complex_div(lhs2, rhs2, element);

    const expr2tc a = complex_part(lhs2, "real");
    const expr2tc b = complex_part(lhs2, "imag");
    const expr2tc c = complex_part(rhs2, "real");
    const expr2tc d = complex_part(rhs2, "imag");

    expr2tc result;
    if (op == "Eq")
      result = and2tc(equality2tc(a, c), equality2tc(b, d));
    else if (op == "NotEq")
      result = or2tc(not2tc(equality2tc(a, c)), not2tc(equality2tc(b, d)));
    else if (op == "Mult")
      result = complex_mul(lhs2, rhs2);
    else if (op == "Add")
      result =
        complex_value(ieee_add2tc(dt2, a, c, rm), ieee_add2tc(dt2, b, d, rm));
    else
      result =
        complex_value(ieee_sub2tc(dt2, a, c, rm), ieee_sub2tc(dt2, b, d, rm));
    return migrate_expr_back(result);
  }

  return raise_complex_type_error("unsupported operation for complex operands");
}

// -----------------------------------------------------------------------

exprt complex_handler::handle_unary_op(
  const std::string &op,
  const exprt &operand) const
{
  if (op == "UAdd")
    return operand;

  assert(op == "USub" && "handle_unary_op: unexpected operator");

  const expr2tc z = migrate_expr(operand);
  return migrate_expr_back(complex_value(
    negated(complex_part(z, "real")), negated(complex_part(z, "imag"))));
}

// -----------------------------------------------------------------------

exprt complex_handler::handle_attribute(const nlohmann::json &element) const
{
  if (!(element.contains("func") && element["func"].contains("attr")))
    return nil_exprt();

  const std::string &method_name = element["func"]["attr"].get<std::string>();

  if (method_name != "conjugate")
    return nil_exprt();

  const auto &args =
    element.contains("args") ? element["args"] : nlohmann::json::array();
  const auto &keywords = element.contains("keywords") ? element["keywords"]
                                                      : nlohmann::json::array();

  if (!args.empty() || !keywords.empty())
    return nil_exprt();

  exprt obj_expr = converter_.get_expr(element["func"]["value"]);
  if (obj_expr.statement() == "cpp-throw")
    return obj_expr;

  if (!is_complex_type(obj_expr.type()))
    return nil_exprt();

  const expr2tc z = migrate_expr(obj_expr);
  return migrate_expr_back(
    complex_value(complex_part(z, "real"), negated(complex_part(z, "imag"))));
}

// -----------------------------------------------------------------------

exprt complex_handler::handle_attribute_access(
  const exprt &obj,
  const std::string &attr) const
{
  if (attr != "real" && attr != "imag")
    return nil_exprt();

  // If the operand is pointer-to-complex (e.g. Optional[complex]),
  // dereference it before building the member access.
  exprt base = obj;
  if (base.type().is_pointer())
  {
    exprt deref("dereference");
    deref.type() = base.type().subtype();
    deref.move_to_operands(base);
    base = std::move(deref);
  }

  const exprt part = complex_member(base, attr, cached_double_type());
  // A complex64 component is a float32, which NEP 50 compares in float32.
  return is_complex64_type(base.type())
           ? exprt(typecast_exprt(part, float_type()))
           : part;
}

// -----------------------------------------------------------------------

exprt complex_handler::handle_abs(const exprt &z) const
{
  const typet &dt = cached_double_type();
  exprt real = complex_member(z, "real", dt);
  exprt imag = complex_member(z, "imag", dt);

  exprt real_sq("ieee_mul", dt);
  real_sq.copy_to_operands(real, real);
  exprt imag_sq("ieee_mul", dt);
  imag_sq.copy_to_operands(imag, imag);

  exprt sum("ieee_add", dt);
  sum.copy_to_operands(real_sq, imag_sq);

  exprt sqrt_expr("ieee_sqrt", dt);
  sqrt_expr.copy_to_operands(sum);
  sqrt_expr.add("rounding_mode") =
    symbol_exprt("c:@__ESBMC_rounding_mode", int_type());
  return sqrt_expr;
}

// -----------------------------------------------------------------------

exprt complex_handler::handle_cmath_log(
  const std::string &func_name,
  const nlohmann::json &call,
  const nlohmann::json &args,
  const nlohmann::json &keywords) const
{
  clear_cache();

  auto raise_type_error = [&](const std::string &msg) -> exprt {
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", msg);
  };

  auto as_complex_or_throw = [&](const nlohmann::json &node) -> exprt {
    exprt value = converter_.get_expr(node);
    if (value.statement() == "cpp-throw")
      return value;
    return promote_to_complex(value);
  };

  if (func_name == "log10")
  {
    if (!keywords.empty())
      return raise_type_error("cmath.log10() takes no keyword arguments");
    if (args.size() != 1)
      return raise_type_error("log10() takes exactly 1 argument");

    exprt z = as_complex_or_throw(args[0]);
    if (z.statement() == "cpp-throw")
      return z;
    exprt ln_z = complex_log(z, call);
    if (ln_z.statement() == "cpp-throw")
      return ln_z;

    const type2tc dt = double_type2();
    const expr2tc ln10 =
      complex_value(from_double(2.302585092994046, dt), from_double(0.0, dt));
    return complex_div(migrate_expr(ln_z), ln10, call);
  }

  // func_name == "log"
  if (args.empty() || args.size() > 2)
    return raise_type_error("log() takes from 1 to 2 positional arguments");
  if (!keywords.empty())
    return raise_type_error("cmath.log() takes no keyword arguments");

  const nlohmann::json *base_json = nullptr;
  if (args.size() == 2)
    base_json = &args[1];

  exprt z = as_complex_or_throw(args[0]);
  if (z.statement() == "cpp-throw")
    return z;
  exprt ln_z = complex_log(z, call);
  if (ln_z.statement() == "cpp-throw")
    return ln_z;

  if (base_json == nullptr)
    return ln_z;

  exprt base = as_complex_or_throw(*base_json);
  if (base.statement() == "cpp-throw")
    return base;
  exprt ln_base = complex_log(base, call);
  if (ln_base.statement() == "cpp-throw")
    return ln_base;

  const expr2tc numerator = migrate_expr(ln_z);
  const expr2tc denominator = migrate_expr(ln_base);
  return complex_div(numerator, denominator, call);
}
