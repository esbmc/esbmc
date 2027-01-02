#include <goto-programs/goto_check.h>
#include <cctype>
#include <unordered_map>
#include <util/lang/c_builtins.h>
#include <util/lang/c_expr2string.h>
#include <util/lang/c_types.h>
#include <langapi/language_util.h>
#include <util/arith/arith_tools.h>
#include <util/expr/array_name.h>
#include <util/expr/base_type.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2_guard.h>
#include <util/base/i2string.h>
#include <util/irep/location.h>
#include <util/irep/pad_names.h>
#include <util/irep/migrate.h>
#include <util/arith/mp_arith.h>
#include <util/lang/python_types.h>
#include <util/irep/std_types.h>

class goto_checkt
{
public:
  goto_checkt(const namespacet &_ns, optionst &_options)
    : ns(_ns),
      options(_options),
      disable_bounds_check(options.get_bool_option("no-bounds-check")),
      disable_pointer_arith_check(
        options.get_bool_option("no-pointer-arith-check")),
      disable_pointer_check(options.get_bool_option("no-pointer-check")),
      disable_div_by_zero_check(
        options.get_bool_option("no-div-by-zero-check")),
      disable_pointer_relation_check(
        options.get_bool_option("no-pointer-relation-check")),
      disable_unlimited_scanf_check(
        options.get_bool_option("no-unlimited-scanf-check")),
      enable_overflow_check(options.get_bool_option("overflow-check")),
      enable_unsigned_overflow_check(
        options.get_bool_option("unsigned-overflow-check")),
      enable_signed_underflow_check(
        options.get_bool_option("signed-underflow-check")),
      enable_unsigned_underflow_check(
        options.get_bool_option("unsigned-underflow-check")),
      enable_fp_overflow_check(
        (options.get_bool_option("fp-overflow-check") ||
         enable_overflow_check) &&
        !options.get_bool_option("no-fp-overflow-check")),
      enable_ub_shift_check(options.get_bool_option("ub-shift-check")),
      enable_nan_check(options.get_bool_option("nan-check")),
      enable_is_instance_check(options.get_bool_option("is-instance-check")),
      enable_clz_zero_check(options.get_bool_option("clz-zero-check")),
      disable_fp_conversion_check(
        options.get_bool_option("no-fp-conversion-check"))
  {
  }

  void goto_check(goto_programt &goto_program);

protected:
  const namespacet &ns;
  optionst &options;

  void check(const expr2tc &expr, const locationt &location);

  void check_rec(
    const expr2tc &expr,
    guard2tc &guard,
    const locationt &loc,
    bool address);

  /// Check the index2t @p index whose address is formed (#10787).
  void check_index_address(
    const expr2tc &index,
    guard2tc &guard,
    const locationt &loc,
    bool one_past);

  void div_by_zero_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc);

  /// @p address: @p expr only forms an address; @p one_past: the address may
  /// also be one past the last element (C11 6.5.6p8).
  void bounds_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc,
    bool address = false,
    bool one_past = false);

  void add_index_claims(
    const index2t &ind,
    const type2tc &t,
    const guard2tc &guard,
    const locationt &loc,
    bool address,
    bool one_past);

  void pointer_rel_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc);

  /// Which arithmetic claim @p expr gets.
  enum class arithmetic_claimt
  {
    none,
    overflow,
    underflow
  };

  arithmetic_claimt arithmetic_claim(const expr2tc &expr, bool is_signed) const;

  void overflow_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc);

  void float_overflow_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc);

  void cast_overflow_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc);

  /** check a floating-point value converts into the destination integer type */
  void fp_to_int_range_check(
    const expr2tc &expr,
    const guard2tc &guard,
    const locationt &loc);

  /** check for the buffer overflow in scanf/fscanf */
  void input_overflow_check(const expr2tc &expr, const locationt &loc);
  /** check __builtin_clz* is not called with a zero argument (UB) */
  void clz_zero_check(const expr2tc &code, const locationt &loc);
  /* check for signed/unsigned_bv */
  void input_overflow_check_int(
    const BigInt &width,
    const BigInt &limit,
    bool &buf_overflow);
  /* check for string/malloc array */
  void input_overflow_check_arr(
    const BigInt &width,
    const BigInt &limit,
    bool &buf_overflow);

  void
  shift_check(const expr2tc &expr, const guard2tc &guard, const locationt &loc);

  void
  nan_check(const expr2tc &expr, const guard2tc &guard, const locationt &loc);

  void is_instance_check(
    goto_programt::targett target,
    goto_programt &goto_program,
    const expr2tc &lhs,
    const expr2tc &rhs,
    const locationt &loc);

  expr2tc build_python_type_assertion(
    const expr2tc &value_expr,
    const symbolt &symbol) const;

  expr2tc build_python_isinstance_check(
    const expr2tc &value_expr,
    const type2tc &annotated_type) const;

  /// Solidity 0.8 checked arithmetic reverts when @p expr does not hold; like
  /// any other revert, that ends the path.
  void add_revert_assumption(
    const expr2tc &expr,
    const locationt &loc,
    const guard2tc &guard);

  void add_guarded_claim(
    const expr2tc &expr,
    const std::string &comment,
    const std::string &property,
    const locationt &location,
    const guard2tc &guard);

  goto_programt new_code;
  std::set<expr2tc> assertions;
  /// A divisor that every way into the current instruction has tested
  /// nonzero, or nil.
  expr2tc nonzero_divisor;

  bool disable_bounds_check;
  bool disable_pointer_arith_check;
  bool disable_pointer_check;
  bool disable_div_by_zero_check;
  bool disable_pointer_relation_check;
  bool disable_unlimited_scanf_check;
  bool enable_overflow_check;
  bool enable_unsigned_overflow_check;
  bool enable_signed_underflow_check;
  bool enable_unsigned_underflow_check;
  bool enable_fp_overflow_check;
  bool enable_ub_shift_check;
  bool enable_nan_check;
  bool enable_is_instance_check;
  bool enable_clz_zero_check;
  bool disable_fp_conversion_check;
};

void goto_checkt::div_by_zero_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  if (disable_div_by_zero_check)
    return;

  assert(is_div2t(expr) || is_modulus2t(expr));

  // add division by zero subgoal
  expr2tc side_2;
  if (is_div2t(expr))
    side_2 = to_div2t(expr).side_2;
  else
    side_2 = to_modulus2t(expr).side_2;

  if (side_2 == nonzero_divisor)
    return;

  expr2tc zero = gen_zero(side_2->type);
  assert(!is_nil_expr(zero));

  add_guarded_claim(
    notequal2tc(side_2, zero),
    "division by zero",
    "division-by-zero",
    loc,
    guard);
}

void goto_checkt::float_overflow_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  if (!enable_fp_overflow_check)
    return;

  // First, check type.
  const type2tc &type = ns.follow(expr->type);
  if (!is_floatbv_type(type))
    return;

  // We could use get_sub_expr(idx) instead of this switch case,
  // but the documentation states that the order is not guaranteed
  expr2tc side_1;
  expr2tc side_2;
  switch (expr->expr_id)
  {
  case expr2t::ieee_add_id:
    side_1 = to_ieee_add2t(expr).side_1;
    side_2 = to_ieee_add2t(expr).side_2;
    break;

  case expr2t::ieee_sub_id:
    side_1 = to_ieee_sub2t(expr).side_1;
    side_2 = to_ieee_sub2t(expr).side_2;
    break;

  case expr2t::ieee_mul_id:
    side_1 = to_ieee_mul2t(expr).side_1;
    side_2 = to_ieee_mul2t(expr).side_2;
    break;

  case expr2t::ieee_div_id:
    side_1 = to_ieee_div2t(expr).side_1;
    side_2 = to_ieee_div2t(expr).side_2;
    break;

  default:
    abort();
  }

  if (is_ieee_div2t(expr))
  {
    // Can overflow if dividing by something small
    expr2tc op0_inf = isinf2tc(side_1);
    expr2tc new_inf = isinf2tc(expr);
    make_not(new_inf);

    expr2tc overflow_check = or2tc(op0_inf, new_inf);

    add_guarded_claim(
      overflow_check,
      "arithmetic overflow on floating-point " + get_expr_id(expr),
      "overflow",
      loc,
      guard);
  }
  else if (is_ieee_add2t(expr) || is_ieee_sub2t(expr) || is_ieee_mul2t(expr))
  {
    // Can overflow
    expr2tc op0_inf = isinf2tc(side_1);
    expr2tc op1_inf = isinf2tc(side_2);
    expr2tc operands_or = or2tc(op0_inf, op1_inf);

    expr2tc new_inf = isinf2tc(expr);
    make_not(new_inf);

    expr2tc overflow_check = or2tc(operands_or, new_inf);

    add_guarded_claim(
      overflow_check,
      "arithmetic overflow on floating-point " + get_expr_id(expr),
      "overflow",
      loc,
      guard);
  }
}

/// C11 6.3.1.4p1 and [conv.fpint]/1: converting a floating value whose integral
/// part is not representable in the destination integer type is undefined.
/// cast_overflow_check's bitvector check is gated on --int-encoding, so in the
/// default mode this conversion went unchecked (#7572). A NaN operand fails
/// both comparisons, which is right -- it is equally undefined.
///
/// --no-fp-conversion-check exists for SV-COMP: its no-overflow property is
/// only about signed-integer arithmetic, and the rules say so explicitly --
/// "Hence, conversions to signed-integer types do not violate this property."
/// esbmc-wrapper.py reports any violated property under that run as
/// FALSE_OVERFLOW, so leaving this on turns a real conversion UB into a wrong
/// competition verdict.
void goto_checkt::fp_to_int_range_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  if (
    !enable_overflow_check || disable_fp_conversion_check ||
    !is_typecast2t(expr))
    return;

  const typecast2t &fp_cast = to_typecast2t(expr);
  const type2tc &src_type = ns.follow(fp_cast.from->type);
  const type2tc &dst_type = ns.follow(expr->type);
  if (!is_floatbv_type(src_type))
    return;

  const bool is_signed = is_signedbv_type(dst_type);
  if (!is_signed && !is_unsignedbv_type(dst_type))
    return;

  // 6.3.1.4p1 constrains the *integral part* after truncation toward zero, not
  // the value, so the defined operands are the open interval (MIN - 1, MAX +
  // 1): (unsigned)-0.5f is 0, and (int)-2147483648.5 is INT_MIN. Getting the
  // lower bound closed reported both as undefined, which cost an SV-COMP
  // incorrect-false on float-benchs/bary_diverge.
  const unsigned int w = dst_type->get_width();
  const BigInt lo = is_signed ? -power(2, w - 1) : BigInt(0);
  const BigInt hi = is_signed ? power(2, w - 1) : power(2, w);

  // MIN - 1 is representable only while the source significand can hold it.
  // Where it cannot, from_integer would round it to MIN and the strict bound
  // would then exclude MIN itself -- but no float lies between MIN - 1 and MIN
  // there, so the closed bound already describes the same set of operands.
  const expr2tc lo_open = from_integer(lo - 1, src_type);
  const bool lo_open_exact =
    to_constant_floatbv2t(lo_open).value.to_integer() == lo - 1;

  add_guarded_claim(
    and2tc(
      lo_open_exact ? expr2tc(greaterthan2tc(fp_cast.from, lo_open))
                    : expr2tc(greaterthanequal2tc(
                        fp_cast.from, from_integer(lo, src_type))),
      lessthan2tc(fp_cast.from, from_integer(hi, src_type))),
    "floating-point conversion out of range of " + get_type_id(dst_type) +
      " on " + get_expr_id(expr),
    "overflow",
    loc,
    guard);
}

/// Whether integer @p value lies outside @p dst's range; @p value must be
/// wider than @p dst, or unsigned and as wide. overflow_cast tests only the
/// unsigned range of its width, so a signed destination is spelled out in
/// @p value's own type (#8661).
static expr2tc narrowing_overflow(const expr2tc &value, const type2tc &dst)
{
  const unsigned int width = dst->get_width();
  if (!is_signedbv_type(dst))
    return overflow_cast2tc(value, width);
  if (is_unsignedbv_type(value->type))
    return overflow_cast2tc(value, width - 1);
  const BigInt half = BigInt::power2(width - 1);
  return or2tc(
    lessthan2tc(value, constant_int2tc(value->type, -half)),
    greaterthan2tc(value, constant_int2tc(value->type, half - 1)));
}

/// Under --ir an integer cast is the identity, but the simplifier folds a
/// constant cast with wrap-around, so a signed destination checks the source
/// rather than the result (#8661). Nil when the cast cannot overflow.
static expr2tc int_encoding_cast_overflow(
  const expr2tc &cast,
  const type2tc &dst_type,
  const type2tc &src_type)
{
  const unsigned int dst_width = dst_type->get_width();
  if (!is_signedbv_type(dst_type) || !is_bv_type(src_type))
    return overflow_cast2tc(cast, dst_width);

  const unsigned int src_width = src_type->get_width();
  if (
    src_width < dst_width ||
    (src_width == dst_width && is_signedbv_type(src_type)))
    return expr2tc();
  return narrowing_overflow(to_typecast2t(cast).from, dst_type);
}

void goto_checkt::cast_overflow_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  fp_to_int_range_check(expr, guard, loc);

  // For Solidity, narrowing casts (e.g. uint256 → uint8) need overflow checks
  // even in bitvector mode. Only apply to user .sol code, not C library models.
  bool is_solidity = (config.language.lid == language_idt::SOLIDITY);
  if (is_solidity)
  {
    if (!enable_overflow_check && !enable_unsigned_overflow_check)
      return;
    // Only check casts in .sol files, not C library models
    const std::string &file = loc.get_file().as_string();
    if (file.size() < 4 || file.substr(file.size() - 4) != ".sol")
      return;
    // Skip overflow checks inside Solidity unchecked blocks
    if (loc.get("#sol_unchecked") == "1")
      return;
  }
  else if (
    !options.get_bool_option("int-encoding") ||
    (!enable_overflow_check && !enable_unsigned_overflow_check))
    return;

  // First, check type.
  const type2tc &resolved_type = ns.follow(expr->type);
  if (!is_signedbv_type(resolved_type) && !is_unsignedbv_type(resolved_type))
    return;

  unsigned int dst_width = resolved_type->get_width();
  expr2tc cast_overflow;
  std::string claim_msg;

  const typecast2t &cast = to_typecast2t(expr);
  const type2tc &src_type = ns.follow(cast.from->type);
  if (is_solidity)
  {
    // Solidity: check the inner operand (before wrap) against the destination
    // width — required for narrowing casts like uint256 → uint8.
    if (!is_bv_type(src_type) || dst_width >= src_type->get_width())
      return;
    cast_overflow = narrowing_overflow(cast.from, resolved_type);
    claim_msg = "Narrowing cast overflow on ";
  }
  else
  {
    cast_overflow = int_encoding_cast_overflow(expr, resolved_type, src_type);
    if (is_nil_expr(cast_overflow))
      return;
    claim_msg = "Cast arithmetic overflow on ";
  }

  make_not(cast_overflow);

  add_guarded_claim(
    cast_overflow, claim_msg + get_expr_id(expr), "overflow", loc, guard);
}

/* Solidity checks no arithmetic inside an unchecked block, and never checks a
 * shift: its result is truncated (Solidity docs, Types, "Shifts"). Nor does a
 * remainder overflow: type(int).min % -1 is 0. */
static bool
solidity_skips_overflow_check(const expr2tc &expr, const locationt &loc)
{
  return config.language.lid == language_idt::SOLIDITY &&
         (loc.get("#sol_unchecked") == "1" || is_shl2t(expr) ||
          is_modulus2t(expr));
}

/* Atomic read-modify-write on a signed type wraps silently (C11 7.17.7.5p3;
 * GCC gives its __sync/__atomic builtins the same semantics). Their names are
 * reserved, so a body under one is the frontend's model of that builtin. */
static bool wraps_signed(const expr2tc &expr, const locationt &loc)
{
  const std::string &function = loc.function().as_string();
  return is_signedbv_type(expr->type) &&
         (has_prefix(function, "__sync_") ||
          has_prefix(function, "__atomic_") ||
          has_prefix(function, "__c11_atomic_"));
}

static expr2tc overflow_expr(const expr2tc &expr)
{
  if (is_neg2t(expr))
    return overflow_neg2tc(to_neg2t(expr).value);
  // abs overflows exactly when negating its operand does (C11 7.22.6.1p2).
  if (is_abs2t(expr))
    return overflow_neg2tc(to_abs2t(expr).value);
  return overflow2tc(expr);
}

// The claim that `expr` does not overflow. Before C++20, [expr.shift]/2
// (CWG 1457, which clang also applies to C++98) defines a signed shift of a
// non-negative E1 when E1 * 2^E2 fits the corresponding unsigned type, so only
// shifting a bit past the top overflows; `1 << 31` does not. A negative E1 or
// an out-of-range E2 is the undefined-shift check's.
static expr2tc no_overflow_claim(const expr2tc &expr)
{
  if (
    !is_shl2t(expr) || !is_signedbv_type(*expr->get_sub_expr(0)) ||
    config.language.cpp_std < cxx_stdt::cpp98)
  {
    expr2tc overflow = overflow_expr(expr);
    make_not(overflow);
    return overflow;
  }
  const expr2tc &e1 = to_shl2t(expr).side_1;
  const expr2tc &e2 = to_shl2t(expr).side_2;
  const type2tc u = get_uint_type(e1->type->get_width());
  const expr2tc width =
    constant_int2tc(e2->type, BigInt(e1->type->get_width()));
  return or2tc(
    or2tc(
      lessthan2tc(e1, gen_zero(e1->type)),
      or2tc(
        lessthan2tc(e2, gen_zero(e2->type)), greaterthanequal2tc(e2, width))),
    lessthanequal2tc(
      typecast2tc(u, e1),
      lshr2tc(
        u,
        constant_int2tc(u, power(2, e1->type->get_width()) - 1),
        typecast2tc(u, e2))));
}

/// The claim that @p expr does not wrap below its type's minimum, or nil when
/// it cannot. A signed sum or difference that overflows lands below the
/// minimum exactly when its first operand is negative, a product exactly when
/// the operand signs differ; unsigned arithmetic underflows only by subtracting
/// or negating past zero, where every overflow is an underflow. Shifts are not
/// covered here: a left shift's overflow and undefined behavior belong to
/// --ub-shift-check.
static expr2tc no_underflow_claim(const expr2tc &expr, bool is_signed)
{
  if (!is_signed)
    return is_sub2t(expr) || is_neg2t(expr) ? no_overflow_claim(expr)
                                            : expr2tc();
  if (!is_add2t(expr) && !is_sub2t(expr) && !is_mul2t(expr))
    return expr2tc();
  const expr2tc &a = *expr->get_sub_expr(0);
  const expr2tc &b = *expr->get_sub_expr(1);
  const expr2tc a_neg = lessthan2tc(a, gen_zero(a->type));
  const expr2tc negative =
    is_mul2t(expr) ? notequal2tc(a_neg, lessthan2tc(b, gen_zero(b->type)))
                   : a_neg;
  return or2tc(not2tc(overflow2tc(expr)), not2tc(negative));
}

/// Whether @p expr is one the arithmetic checks cover. Shifts right, types
/// they skip and C++20 shifts, whose overflow is defined wrapping, are not.
static bool arithmetic_check_applies(
  const expr2tc &expr,
  const locationt &loc,
  const namespacet &ns)
{
  // Don't check shift right
  if (is_lshr2t(expr) || is_ashr2t(expr))
    return false;

  if (solidity_skips_overflow_check(expr, loc) || wraps_signed(expr, loc))
    return false;

  // First, check type.
  const type2tc &type = ns.follow(expr->type);
  if (!is_signedbv_type(type) && !is_unsignedbv_type(type))
    return false;

  // Don't check pointer overflow
  if (is_pointer_type(*expr->get_sub_expr(0)))
    return false;

  // C++20 [expr.shift]/2 (P0907R4/P1236R1) defines signed left-shift as the
  // unique value congruent to E1 * 2^E2 modulo 2^N for any valid E2, removing
  // both the negative-E1 UB and the result-overflow UB from earlier standards.
  // Under C++20+ all signed left-shift overflow is well-defined wrapping.
  if (
    is_shl2t(expr) && is_signedbv_type(*expr->get_sub_expr(0)) &&
    config.language.cpp_std >= cxx_stdt::cpp20)
    return false;

  return true;
}

// --unsigned-overflow-check extends the signed check to unsigned types;
// --ub-shift-check covers the overflow of a signed left shift only. In
// Solidity shifts are skipped above, so there --ub-shift-check keeps
// enabling the arithmetic claims it enabled before the check was split.
goto_checkt::arithmetic_claimt
goto_checkt::arithmetic_claim(const expr2tc &expr, bool is_signed) const
{
  const bool shift_overflows = enable_ub_shift_check && is_shl2t(expr);
  const bool full =
    enable_unsigned_overflow_check ||
    (config.language.lid == language_idt::SOLIDITY
       ? enable_overflow_check || enable_ub_shift_check
       : is_signed && (enable_overflow_check || shift_overflows));
  if (full)
    return arithmetic_claimt::overflow;
  const bool underflow =
    is_signed ? enable_signed_underflow_check : enable_unsigned_underflow_check;
  return underflow ? arithmetic_claimt::underflow : arithmetic_claimt::none;
}

void goto_checkt::overflow_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  const bool reverts = loc.get("#sol_checked") == "1";
  if (
    !enable_overflow_check && !enable_unsigned_overflow_check &&
    !enable_ub_shift_check && !enable_signed_underflow_check &&
    !enable_unsigned_underflow_check && !reverts)
    return;

  if (!arithmetic_check_applies(expr, loc, ns))
    return;

  const bool is_signed = is_signedbv_type(ns.follow(expr->type));
  switch (arithmetic_claim(expr, is_signed))
  {
  case arithmetic_claimt::overflow:
    add_guarded_claim(
      no_overflow_claim(expr),
      "arithmetic overflow on " + get_expr_id(expr),
      "overflow",
      loc,
      guard);
    break;

  case arithmetic_claimt::underflow:
  {
    const expr2tc no_underflow = no_underflow_claim(expr, is_signed);
    if (!is_nil_expr(no_underflow))
      add_guarded_claim(
        no_underflow,
        "arithmetic underflow on " + get_expr_id(expr),
        "overflow",
        loc,
        guard);
    break;
  }

  case arithmetic_claimt::none:
    break;
  }

  // Solidity >=0.8 reverts on overflow, so the code after a checked operation
  // assumes it did not wrap. The check above still reports it when reachable.
  if (reverts)
    add_revert_assumption(no_overflow_claim(expr), loc, guard);
}

void goto_checkt::add_revert_assumption(
  const expr2tc &expr,
  const locationt &loc,
  const guard2tc &guard)
{
  expr2tc e = expr;
  base_type(e, ns);
  simplify(e);
  if (is_true(e))
    return;

  goto_programt::targett t = new_code.add_instruction(ASSUME);
  t->guard = guard.is_true() ? e : implies2tc(guard.as_expr(), e);
  t->location = loc;
}

void goto_checkt::input_overflow_check_int(
  const BigInt &width,
  const BigInt &limit,
  bool &buf_overflow)
{
  if (
    (width == 8 && limit > 3) || (width == 16 && limit > 5) ||
    (width == 32 && limit > 10) || (width == 64 && limit > 19))
    buf_overflow = true;
}

void goto_checkt::input_overflow_check_arr(
  const BigInt &width,
  const BigInt &limit,
  bool &buf_overflow)
{
  if (limit + 1 > width) // plus one as string always ends up with a null char
  {
    buf_overflow = true;
  }
}

/* The object whose type bounds what a scanf conversion may write through arg:
 * the member or array row arg points into, else its base variable. */
static expr2tc scanf_target(const expr2tc &arg, const expr2tc &base)
{
  expr2tc e = arg;
  while (is_typecast2t(e))
    e = to_typecast2t(e).from;
  if (!is_address_of2t(e))
    return base;
  expr2tc obj = to_address_of2t(e).ptr_obj;
  if (is_index2t(obj))
    obj = to_index2t(obj).source_value;
  return is_member2t(obj) || is_index2t(obj) ? obj : base;
}

void goto_checkt::input_overflow_check(
  const expr2tc &expr,
  const locationt &loc)
{
  if (disable_bounds_check)
    return;

  code_function_call2t func_call = to_code_function_call2t(expr);
  if (!is_symbol2t(func_call.function))
    return;
  const std::string func_name =
    to_symbol2t(func_call.function).thename.as_string();

  unsigned number_of_format_args;
  unsigned fmt_idx;

  if (func_name == "c:@F@scanf")
  {
    fmt_idx = 0;
    number_of_format_args = func_call.operands.size() - 1;
  }
  else if (func_name == "c:@F@fscanf" || func_name == "c:@F@sscanf")
  {
    fmt_idx = 1;
    number_of_format_args = func_call.operands.size() - 2;
  }
  else
    return;

  // obtain the format string
  const expr2tc &base_expr = get_base_object(func_call.operands[fmt_idx]);
  assert(is_constant_string2t(base_expr));
  const std::string fmt = to_constant_string2t(base_expr).value.as_string();

  // obtain the length limits in the format string
  // TODO: A specific class for the scanf/fscanf format string(e.g
  // scanf_formattert)
  long unsigned int pos = 0;
  std::vector<std::string> limits;

  for (std::string tmp_str = ""; pos < fmt.length(); pos++)
  {
    if (fmt[pos] == '%' && fmt[pos + 1] != '.')
    {
      pos++;

      // "%%" is a literal percent (no conversion) and "%*..." suppresses
      // assignment (it reads input but consumes no argument).  Neither maps to
      // a call argument, so skip it -- pushing a phantom limit here would
      // misalign limits[] against the argument list and abandon the whole check
      // ("too few arguments for format specifiers"), silently dropping a real
      // overflow on a later %s.
      if (pos < fmt.length() && (fmt[pos] == '%' || fmt[pos] == '*'))
        continue;

      while (std::isdigit(fmt[pos]))
      {
        tmp_str += fmt[pos];
        pos++;
      }

      // After the optional field width, skip C length modifiers (h, l, L, j,
      // z, t, q) to reach the actual conversion specifier.  Only string
      // conversions read an unbounded run of bytes into the caller's buffer:
      // %s, the %[...] scanset, and the XSI/glibc wide-string %S (= %ls).
      // Numeric, pointer and (wide-)char conversions write a single fixed-size
      // scalar -- including %c/%lc/%C, which read exactly one (wide) character
      // -- and so cannot overflow a buffer through a missing field width.  A
      // width-less non-string conversion is therefore recorded as BOUNDED
      // rather than INF, so it does not trip the unlimited buffer-overflow rule
      // below (esbmc/esbmc#1470, scanf "%ld" false alarm).
      const size_t conv_pos =
        std::min(fmt.find_first_not_of("hlLjztq", pos), fmt.length());
      // %ms allocates its buffer (POSIX), so a field width cannot overflow it.
      if (conv_pos < fmt.length() && fmt[conv_pos] == 'm')
      {
        limits.emplace_back("BOUNDED");
        tmp_str = "";
        continue;
      }
      const bool is_string_conv =
        conv_pos < fmt.length() &&
        (fmt[conv_pos] == 's' || fmt[conv_pos] == 'S' || fmt[conv_pos] == '[');

      if (!tmp_str.empty())
        limits.push_back(tmp_str);
      else
        limits.emplace_back(is_string_conv ? "INF" : "BOUNDED");
      tmp_str = "";
    }
  }

  // obtain the arguments name list
  std::vector<irep_idt> arg_names;
  std::vector<expr2tc> targets;

  for (long unsigned int i = fmt_idx + 1; i <= number_of_format_args + fmt_idx;
       i++)
  {
    expr2tc base_expr = get_base_object(func_call.operands[i]);
    irep_idt arg_name;

    // e.g
    // int *arr = (int*) malloc(10 * sizeof(int));
    // scanf("%13d",&arr[0]);  --> overflow
    //
    // `&arr[i]` is lowered to pointer arithmetic `arr + i` (an add2t),
    // which get_base_object does not peel.  Descend into the pointer-typed
    // operand to recover the underlying buffer symbol.
    if (
      (is_add2t(base_expr) || is_sub2t(base_expr)) &&
      is_pointer_type(base_expr))
    {
      const expr2tc &lhs = *base_expr->get_sub_expr(0);
      const expr2tc &rhs = *base_expr->get_sub_expr(1);
      base_expr = get_base_object(is_pointer_type(lhs) ? lhs : rhs);
    }

    if (is_symbol2t(base_expr))
      arg_name = to_symbol2t(base_expr).thename;

    arg_names.push_back(arg_name);
    targets.push_back(scanf_target(func_call.operands[i], base_expr));
  }

  if (limits.size() > arg_names.size())
  {
    log_error("too few arguments for format specifiers");
    return;
  }
  else if (limits.size() < arg_names.size())
  {
    log_debug(
      "scanf", "extra arguments provided beyond format specifiers (ignored)");
    arg_names.resize(limits.size());
  }

  // do checks
  bool buf_overflow = false;
  for (long unsigned int i = 0; i < arg_names.size(); i++)
  {
    if (arg_names.at(i).empty())
      return;

    // A non-string conversion with no field width writes a single scalar; there
    // is no buffer to overflow, so skip it (see the format-parse loop above).
    if (limits.at(i) == "BOUNDED")
      continue;

    // if no length limits, then we treat it as a buffer overflow
    if (limits.at(i) == "INF")
    {
      if (disable_unlimited_scanf_check)
        continue;

      buf_overflow = true;
      break;
    }

    const expr2tc &target = targets.at(i);
    const type2tc &t = target->type;
    const BigInt limit = string2integer(limits.at(i));
    if (is_array_type(t))
    {
      // A VLA or incomplete array has no size to check the width against.
      const expr2tc &size = to_array_type(t).array_size;
      if (is_constant_int2t(size))
        input_overflow_check_arr(
          to_constant_int2t(size).value, limit, buf_overflow);
    }
    else if (is_bv_type(t))
      input_overflow_check_int(t->get_width(), limit, buf_overflow);
    else if (is_fractional_type(t))
    {
      // TODO: check a float's width; skip it, not the arguments after it.
      continue;
    }
    else if (is_pointer_type(t) && is_symbol2t(target))
    {
      const symbolt &arg = *ns.lookup(arg_names.at(i));
      std::string width;
      // remove typecast
      assert(arg.get_value().is_typecast());
      const exprt out_operands = to_typecast_expr(arg.get_value()).op();
      const exprt::operandst operands = out_operands.op1().operands();

      if (!operands[0].has_operands())
      {
        // e.g
        // char *toParseStr = (char*)malloc(11);
        // scanf("%13s",toParseStr);  --> overflow
        const exprt &it = operands[0];
        width = integer2string(
          binary2integer(it.value().as_string(), it.id() == "signedbv"));
        input_overflow_check_arr(string2integer(width), limit, buf_overflow);
      }

      else if (operands[0].operands().size() == 2)
      {
        // e.g
        // int *arr = (int*) malloc(10 * sizeof(int));
        // scanf("%12d",&arr[0]);  --> overflow
        // The per-element type T rides on the sizeof(T) operand of the
        // `count * sizeof(T)` size expression (esbmc/esbmc#5337); peel any
        // surrounding typecast to reach it.
        const exprt *sz = &operands[0].op1();
        while (sz->id() == "typecast" && sz->operands().size() == 1)
          sz = &sz->op0();
        if (sz->id() != "sizeof" || sz->operands().empty())
          return;
        const typet &elem = sz->op0().type();

        if (elem.id() == typet::t_signedbv || elem.id() == typet::t_unsignedbv)
        {
          width = elem.width().as_string();
          input_overflow_check_int(string2integer(width), limit, buf_overflow);
        }

        else if (elem.id() == typet::t_floatbv || elem.id() == typet::t_fixedbv)
        {
          // TODO
          break;
        }
        else
          return;
      }

      else
        return;
    }
    else
      log_status("Unsupported type {}, skip overflow checking", get_type_id(t));
  }

  if (buf_overflow)
  {
    goto_programt::targett t = new_code.add_instruction(ASSERT);
    t->guard = gen_false_expr();
    t->location = loc;
    t->location.user_provided(true);
    t->location.property("overflow");
    t->location.comment(
      "buffer overflow on " + from_expr(ns, "", func_call.function));
  }
}

void goto_checkt::shift_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  overflow_check(expr, guard, loc);

  // Negative shift distance and distance >= width are UB per C11 §6.5.7p3
  // and C++ [expr.shift]/1. Run the UB-distance assertions whenever the user
  // asked for shift UB checks or for general overflow checking. Solidity
  // defines a shift by any count (Solidity docs, Types, "Shifts").
  if (
    (!enable_ub_shift_check && !enable_overflow_check &&
     !enable_unsigned_overflow_check) ||
    config.language.lid == language_idt::SOLIDITY)
    return;

  assert(is_lshr2t(expr) || is_ashr2t(expr) || is_shl2t(expr));

  auto right_op = (*expr->get_sub_expr(1));
  auto right_op_type = right_op->type;

  expr2tc zero = gen_zero(right_op_type);
  assert(!is_nil_expr(zero));

  expr2tc right_op_non_negative = greaterthanequal2tc(right_op, zero);

  auto left_op = (*expr->get_sub_expr(0));
  auto left_op_type = left_op->type;
  // Use right_op_type as the type of the expression, because otherwise we could
  // get a signedness mismatch in the lessthan2tc below
  expr2tc left_op_type_size =
    constant_int2tc(right_op_type, BigInt(left_op_type->get_width()));

  expr2tc right_op_size_check = lessthan2tc(right_op, left_op_type_size);

  expr2tc ub_check = and2tc(right_op_non_negative, right_op_size_check);

  // Under C++20+ [expr.shift]/2 (P0907R4/P1236R1), negative E1 left-shift is
  // defined as wrapping. Only the pre-C++20 standard treats it as UB.
  if (
    is_shl2t(expr) && is_signedbv_type(left_op) &&
    config.language.cpp_std < cxx_stdt::cpp20)
  {
    zero = gen_zero(left_op->type);
    expr2tc left_op_non_negative = greaterthanequal2tc(left_op, zero);
    ub_check = and2tc(ub_check, left_op_non_negative);
  }

  add_guarded_claim(
    ub_check,
    "undefined behavior on shift operation " + get_expr_id(expr),
    "undef-behavior",
    loc,
    guard);
}

void goto_checkt::nan_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  if (!enable_nan_check)
    return;

  // First, check type.
  const type2tc &type = ns.follow(expr->type);
  if (!is_floatbv_type(type))
    return;

  // add nan subgoal
  expr2tc isnan = isnan2tc(expr);
  make_not(isnan);

  add_guarded_claim(isnan, "NaN on " + get_expr_id(expr), "NaN", loc, guard);
}

void goto_checkt::is_instance_check(
  goto_programt::targett target,
  goto_programt &goto_program,
  const expr2tc &lhs,
  const expr2tc &rhs,
  const locationt &loc)
{
  if (!enable_is_instance_check)
    return;

  if (!is_symbol2t(lhs))
    return;

  const auto &identifier = to_symbol2t(lhs).thename;
  const symbolt *symbol = ns.lookup(identifier);
  if (symbol == nullptr || symbol->python_annotation_types.empty())
    return;

  expr2tc assertion = build_python_type_assertion(rhs, *symbol);
  if (is_nil_expr(assertion))
    return;

  goto_programt::targett insert_pos = target;
  ++insert_pos;
  goto_programt::targett new_inst = goto_program.insert(insert_pos);
  new_inst->make_assertion(assertion);
  new_inst->location = loc;

  const std::string var_name =
    symbol->name.empty() ? symbol->id.as_string() : symbol->name.as_string();
  new_inst->location.comment("Type annotation check for '" + var_name + "'");
  new_inst->location.property("is-instance-check");
}

expr2tc goto_checkt::build_python_type_assertion(
  const expr2tc &value_expr,
  const symbolt &symbol) const
{
  // An Optional[T] holds its T in `value`; the struct itself is no T.
  const expr2tc optional = python_optional_struct(value_expr, ns);
  expr2tc held = value_expr;
  if (!is_nil_expr(optional))
  {
    const type2tc followed = ns.follow(optional->type);
    const unsigned value =
      *struct_union_get_component_number(followed, "value");
    held =
      member2tc(to_struct_type(followed).members[value], optional, "value");
    // A literal casts its value to T; check the value as written.
    if (is_constant_struct2t(optional))
      held = to_constant_struct2t(optional).datatype_members[value];
    if (is_constant_struct2t(optional) && is_typecast2t(held))
      held = to_typecast2t(held).from;
  }

  std::vector<expr2tc> checks;
  bool allow_none = false;
  const type2tc none = migrate_type(none_type());
  for (const type2tc &annot_type : symbol.python_annotation_types)
  {
    if (annot_type == none)
    {
      allow_none = true;
      continue;
    }

    expr2tc check = build_python_isinstance_check(held, annot_type);
    if (!is_nil_expr(check))
      checks.push_back(check);
  }

  if (allow_none)
  {
    expr2tc none_check = python_none_check(value_expr, ns);
    if (!is_nil_expr(none_check))
      checks.push_back(none_check);
  }

  if (checks.empty())
    return expr2tc();

  expr2tc assertion = checks.front();
  for (std::size_t i = 1; i < checks.size(); ++i)
    assertion = or2tc(assertion, checks[i]);
  return assertion;
}

expr2tc goto_checkt::build_python_isinstance_check(
  const expr2tc &value_expr,
  const type2tc &annotated_type) const
{
  if (should_skip_type_assertion(annotated_type))
    return expr2tc();

  // A list or an instance is annotated by a pointer to its struct.
  type2tc effective = ns.follow(annotated_type);
  if (is_pointer_type(effective))
  {
    const type2tc pointee = ns.follow(to_pointer_type(effective).subtype);
    if (is_struct_type(pointee))
      effective = pointee;
  }

  return is_empty_type(effective)
           ? expr2tc()
           : isinstance2tc(value_expr, gen_zero(effective));
}

void goto_checkt::pointer_rel_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc)
{
  if (disable_pointer_check || disable_pointer_relation_check)
    return;

  assert(expr->get_num_sub_exprs() == 2);

  if (
    is_pointer_type(*expr->get_sub_expr(0)) &&
    is_pointer_type(*expr->get_sub_expr(1)))
  {
    // Relational comparison is only well-defined when both operands point
    // into the same array object (or one past its end); otherwise it is
    // undefined behaviour (C11 6.5.8p5).
    expr2tc side_1 = *expr->get_sub_expr(0);
    expr2tc side_2 = *expr->get_sub_expr(1);

    expr2tc same_object = same_object2tc(side_1, side_2);
    add_guarded_claim(
      same_object,
      "Relational comparison between pointers is only valid for pointers "
      "to the same object",
      "pointer",
      loc,
      guard);
  }
}

// Trailing padding is appended after the declared members (padding.cpp, the
// `pad(components, components.end(), ...)` calls), so the last declared member
// is the last non-`anon_pad#` entry. That one name is enough: of the four pad
// kinds add_padding mints, `anon_bit_field_pad#` is only appended to a struct
// that *ends* in bit-fields, `ext_int_pad#` only ever follows an _ExtInt
// member, and the union pad is union-only -- none of them can follow a trailing
// array. The `char qux[1]` case in regression/esbmc/github_6508_safe pins this.
static bool is_trailing_member(const type2tc &t, const irep_idt &name)
{
  const std::vector<irep_idt> names = struct_union_member_names(t);

  auto it = names.rbegin();
  while (it != names.rend() && has_prefix(*it, pad_prefix))
    ++it;

  return it != names.rend() && *it == name;
}

// True when `expr` may designate storage extending past its declared type,
// i.e. a trailing member reached through a pointer. That is the struct-hack
// idiom -- `struct { int n; T qux[1]; }` allocated with room for more than one
// `qux` -- where the declared array bound does not govern the object actually
// allocated (see 82b5ce54f7). An interior member array cannot be over-allocated
// that way, so its declared bound does apply (C11 6.5.6p8).
static bool may_be_over_allocated(const expr2tc &expr, const namespacet &ns)
{
  if (is_dereference2t(expr))
    return true;

  if (is_index2t(expr))
    // An index into a pointer is a dereference; an index into a real array
    // selects a fixed-size element, which cannot be over-allocated.
    return is_pointer_type(to_index2t(expr).source_value);

  if (is_typecast2t(expr))
    return may_be_over_allocated(to_typecast2t(expr).from, ns);

  if (is_bitcast2t(expr))
    return may_be_over_allocated(to_bitcast2t(expr).from, ns);

  if (is_member2t(expr))
  {
    const member2t &memb = to_member2t(expr);
    const type2tc &t = ns.follow(memb.source_value->type);
    // A union's storage is deliberately shared, so reaching a larger sibling
    // member through a smaller one is legitimate rather than an overflow.
    return (is_union_type(t) || is_trailing_member(t, memb.member)) &&
           may_be_over_allocated(memb.source_value, ns);
  }

  return false;
}

// An unsigned index widened to a signed type cannot be negative; --ir does
// not know that (#9225).
static bool is_widened_unsigned(const expr2tc &index)
{
  return is_typecast2t(index) &&
         is_unsignedbv_type(to_typecast2t(index).from) &&
         to_typecast2t(index).from->type->get_width() <
           index->type->get_width();
}

// A VLA's size may not fit the index type (#8048), so compare in a type that
// holds both.
static expr2tc
address_upper_bound(const expr2tc &index, const expr2tc &size, bool one_past)
{
  type2tc wide = get_int_type(
    std::max(index->type->get_width(), size->type->get_width()) + 1);
  expr2tc i = typecast2tc(wide, index);
  expr2tc n = typecast2tc(wide, size);
  return one_past ? lessthanequal2tc(i, n) : lessthan2tc(i, n);
}

void goto_checkt::add_index_claims(
  const index2t &ind,
  const type2tc &t,
  const guard2tc &guard,
  const locationt &loc,
  bool address,
  bool one_past)
{
  std::string name = (address ? "pointer arithmetic out of bounds: "
                              : "array bounds violated: ") +
                     array_name(ns, ind.source_value);
  const std::string property = address ? "pointer arithmetic" : "array bounds";
  const expr2tc &the_index = ind.index;

  // Lower bound: index must be non-negative (>= 0)
  expr2tc zero = gen_zero(the_index->type);
  assert(!is_nil_expr(zero));

  if (!(address && is_widened_unsigned(the_index)))
  {
    expr2tc lower = greaterthanequal2tc(the_index, zero);
    add_guarded_claim(lower, name + " lower bound", property, loc, guard);
  }

  assert(is_array_type(t) || is_vector_type(t));

  const expr2tc &array_size = is_array_type(t) ? to_array_type(t).array_size
                                               : to_vector_type(t).array_size;

  const expr2tc upper =
    address ? address_upper_bound(the_index, array_size, one_past)
            : lessthan2tc(the_index, typecast2tc(the_index->type, array_size));
  add_guarded_claim(upper, name + " upper bound", property, loc, guard);
}

void goto_checkt::bounds_check(
  const expr2tc &expr,
  const guard2tc &guard,
  const locationt &loc,
  bool address,
  bool one_past)
{
  if (disable_bounds_check || (address && disable_pointer_arith_check))
    return;

  if (!is_index2t(expr))
    return;

  index2t ind = to_index2t(expr);

  // Don't bounds check accesses into ESBMC's own main-arg backing symbols.
  // argv' / envp' and the per-argv string backings are only indexed by the
  // init code in clang_c_main, which bounds every index via assumes (and
  // wraps conditional writes with an `ai < argc` guard).  User code touches
  // argv/envp through pointer parameters, which take the pointer path below.
  // These claims are therefore redundant — they survive slicing (slicing
  // keeps assertions) and show up as VC overhead on benchmarks that never
  // dereference argv.
  if (is_symbol2t(ind.source_value))
  {
    const std::string name = to_symbol2t(ind.source_value).thename.as_string();
    if (
      name == "argv'" || name == "envp'" ||
      name.starts_with("__ESBMC_argv_str_"))
      return;
  }

  const type2tc &t = ns.follow(ind.source_value->type);
  if (is_pointer_type(t))
    return; // done by the pointer code

  // Otherwise, if the object really being accessed may be larger than its
  // declared type, defer to the symex-time dereferencing code, which bounds
  // the allocation rather than the type. That only happens for a trailing
  // member reached through a pointer; for an interior one the declared bound
  // governs, and the symex-time check misses the overflow entirely because it
  // still lands inside the enclosing object (issue #6508).
  if (may_be_over_allocated(ind.source_value, ns))
    return;

  // We can't check bounds of an infinite sized array
  if (is_array_type(t) && to_array_type(t).size_is_infinite)
    return;

  add_index_claims(ind, t, guard, loc, address, one_past);
}

void goto_checkt::add_guarded_claim(
  const expr2tc &expr,
  const std::string &comment,
  const std::string &property,
  const locationt &location,
  const guard2tc &guard)
{
  expr2tc e = expr;

  // first try simplifier on it
  base_type(e, ns);
  simplify(e);

  if (!options.get_bool_option("all-claims") && is_true(e))
    return;

  // add the guard
  expr2tc new_expr = guard.is_true() ? e : implies2tc(guard.as_expr(), e);

  // Check if we're not adding the same assertion twice
  if (assertions.insert(new_expr).second)
  {
    goto_programt::targett t = new_code.add_instruction(ASSERT);
    t->guard = new_expr;
    t->location = location;
    t->location.comment(comment);
    t->location.property(property);
  }
}

void goto_checkt::check_index_address(
  const expr2tc &index,
  guard2tc &guard,
  const locationt &loc,
  bool one_past)
{
  check_rec(to_index2t(index).source_value, guard, loc, true);
  check_rec(to_index2t(index).index, guard, loc, false);
  bounds_check(index, guard, loc, true, one_past);
}

void goto_checkt::check_rec(
  const expr2tc &expr,
  guard2tc &guard,
  const locationt &loc,
  bool address)
{
  if (is_nil_expr(expr))
    return;

  if (address)
  {
    switch (expr->expr_id)
    {
    case expr2t::dereference_id:
      check_rec(to_dereference2t(expr).value, guard, loc, false);
      break;

    case expr2t::index_id:
      // The element is designated, not read: &a[i].f needs i < size.
      check_index_address(expr, guard, loc, false);
      break;

    default:
      expr->foreach_operand([this, &guard, &loc](const expr2tc &e) {
        check_rec(e, guard, loc, true);
      });
    }

    return;
  }

  switch (expr->expr_id)
  {
  case expr2t::address_of_id:
  {
    expr2tc obj = to_address_of2t(expr).ptr_obj;
    // The frontend writes &a[i] of array type as &a[i][0]; the zero indexes add
    // no offset, so a[i] keeps the one-past allowance below.
    while (is_index2t(obj) && is_index2t(to_index2t(obj).source_value) &&
           is_constant_int2t(to_index2t(obj).index) &&
           to_constant_int2t(to_index2t(obj).index).value.is_zero())
      obj = to_index2t(obj).source_value;
    if (!is_index2t(obj))
    {
      check_rec(obj, guard, loc, true);
      return;
    }
    // &a[i] is a + i, which may point one past the end (C11 6.5.6p8).
    check_index_address(obj, guard, loc, true);
    return;
  }

  case expr2t::and_id:
  case expr2t::or_id:
  // `a => b` evaluates b only under a, as `a && b` does (#10941).
  case expr2t::implies_id:
  {
    assert(is_bool_type(expr));

    guard2tc old_guards(guard);

    bool is_or = is_or2t(expr);
    expr->foreach_operand([this, &is_or, &guard, &loc](const expr2tc &e) {
      assert(is_bool_type(e));
      check_rec(e, guard, loc, false);

      if (is_or)
      {
        expr2tc tmp = e;
        make_not(tmp);
        guard.add(tmp);
      }
      else
        guard.add(e);
    });

    guard = std::move(old_guards);
    return;
  }

  case expr2t::if_id:
  {
    auto i = to_if2t(expr);
    assert(is_bool_type(i.cond));

    // Check cond
    check_rec(i.cond, guard, loc, false);

    // Check true path
    {
      guard2tc old_guards(guard);
      guard.add(i.cond);
      check_rec(i.true_value, guard, loc, false);
      guard = std::move(old_guards);
    }

    // Check false path, the guard is negated
    {
      guard2tc old_guards(guard);
      expr2tc tmp = i.cond;
      make_not(tmp);
      guard.add(tmp);
      check_rec(i.false_value, guard, loc, false);
      guard = std::move(old_guards);
    }

    return;
  }

  case expr2t::forall_id:
  case expr2t::exists_id:
  case expr2t::array_lambda_id:
    // A quantifier binds a fresh logical variable ranging over its whole type;
    // its body is a pure predicate, not executed code. Runtime safety checks
    // (bounds, overflow, div-by-zero) over the bound variable are meaningless
    // -- e.g. a[i] inside `forall i . (0 <= i < n) ==> a[i] == 0` is not a real
    // out-of-bounds access, since i is universally quantified, not a concrete
    // index. CBMC likewise emits no such checks inside a quantifier body. Skip
    // the whole node so the array theory (not goto_check) models the body.
    return;

  case expr2t::overflow_id:
    // overflow(a * b) only asks whether a * b would overflow: a and b are
    // evaluated, the product is not.
    to_overflow2t(expr).operand->foreach_operand(
      [this, &guard, &loc](const expr2tc &e) {
        check_rec(e, guard, loc, false);
      });
    return;

  default:
    break;
  }

  expr->foreach_operand([this, &guard, &loc](const expr2tc &e) {
    check_rec(e, guard, loc, false);
  });

  switch (expr->expr_id)
  {
  case expr2t::index_id:
    bounds_check(expr, guard, loc);
    return;

  case expr2t::shl_id:
  case expr2t::ashr_id:
  case expr2t::lshr_id:
    shift_check(expr, guard, loc);
    break;

  case expr2t::div_id:
  case expr2t::modulus_id:
    div_by_zero_check(expr, guard, loc);
    /* fallthrough */

  case expr2t::neg_id:
  case expr2t::abs_id:
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  {
    overflow_check(expr, guard, loc);
    break;
  }

  case expr2t::typecast_id:
  {
    cast_overflow_check(expr, guard, loc);
    break;
  }

  case expr2t::ieee_add_id:
  case expr2t::ieee_sub_id:
  case expr2t::ieee_mul_id:
  case expr2t::ieee_div_id:
  {
    // No division by zero for ieee_div, as it's defined behavior
    float_overflow_check(expr, guard, loc);
    nan_check(expr, guard, loc);
    break;
  }

  case expr2t::lessthan_id:
  case expr2t::lessthanequal_id:
  case expr2t::greaterthan_id:
  case expr2t::greaterthanequal_id:
    pointer_rel_check(expr, guard, loc);
    break;

  default:
    break;
  }
}

void goto_checkt::check(const expr2tc &expr, const locationt &loc)
{
  guard2tc guard;
  check_rec(expr, guard, loc, false);
}

void goto_checkt::clz_zero_check(const expr2tc &code, const locationt &loc)
{
  const code_function_call2t &call = to_code_function_call2t(code);
  if (!is_symbol2t(call.function))
    return;

  // A zero argument is undefined for __builtin_clz*/ctz* (GCC); assert it is
  // non-zero. The two-argument clzg/ctzg name their own result at zero, so the
  // arity test below leaves them alone, and ffs and clrsb are defined there
  // outright.
  const std::string name = to_symbol2t(call.function).thename.as_string();
  const bit_scan_endt kind = bit_scan_builtin(name);
  if (kind != bit_scan_endt::leading && kind != bit_scan_endt::trailing)
    return;

  if (call.operands.size() != 1)
    return;

  const expr2tc &arg = call.operands[0];
  expr2tc nonzero = notequal2tc(arg, gen_zero(arg->type));
  guard2tc guard;
  add_guarded_claim(
    nonzero,
    "__builtin_clz/ctz of zero is undefined",
    "undef-behavior",
    loc,
    guard);
}

static bool has_checked_operand(const expr2tc &code)
{
  return is_code_expression2t(code) || is_code_free2t(code) ||
         is_code_cpp_delete2t(code) || is_code_cpp_del_array2t(code);
}

/// The first instruction from @p it that k-induction did not add. Its havocs
/// and entry-condition ASSUME restate expressions the program evaluates, and
/// checks, elsewhere; a check placed on them would run in the base case too,
/// on the state before the loop.
static goto_programt::instructionst::iterator skip_inductive_step(
  goto_programt::instructionst::iterator it,
  goto_programt::instructionst::iterator end)
{
  while (it != end && it->inductive_step_instruction)
    ++it;
  return it;
}

using incoming_jumpst = std::unordered_map<
  const goto_programt::instructiont *,
  std::vector<const goto_programt::instructiont *>>;

/// The jumps into each instruction of a Python @p program; none otherwise.
static incoming_jumpst incoming_jumps(const goto_programt &program)
{
  incoming_jumpst jumps;
  if (config.language.lid != language_idt::PYTHON)
    return jumps;
  for (const goto_programt::instructiont &i : program.instructions)
    if (i.is_goto())
      for (const goto_programt::targett &t : i.targets)
        jumps[&*t].push_back(&i);
  return jumps;
}

/// `d` of a jump guard `!(d == 0)` or `d != 0`, or nil.
static expr2tc nonzero_operand(const expr2tc &guard)
{
  expr2tc side_1;
  expr2tc side_2;
  if (is_notequal2t(guard))
  {
    side_1 = to_notequal2t(guard).side_1;
    side_2 = to_notequal2t(guard).side_2;
  }
  else if (is_not2t(guard) && is_equality2t(to_not2t(guard).value))
  {
    side_1 = to_equality2t(to_not2t(guard).value).side_1;
    side_2 = to_equality2t(to_not2t(guard).value).side_2;
  }
  else
    return expr2tc();
  if (is_false(side_2))
    return side_1;
  return is_false(side_1) ? side_2 : expr2tc();
}

/// The divisor that every jump into @p it tests nonzero, when nothing falls
/// through into it, or nil. The Python frontend lowers a division to
/// `IF !(d == 0) THEN GOTO it`, a ZeroDivisionError raise ending in a jump, and
/// the division at `it`; its C division-by-zero claim cannot fail (#10455).
static expr2tc guarded_divisor(
  goto_programt::const_targett it,
  const goto_programt &program,
  const incoming_jumpst &jumps)
{
  const auto found = jumps.find(&*it);
  if (found == jumps.end() || it == program.instructions.begin())
    return expr2tc();
  const goto_programt::instructiont &previous = *std::prev(it);
  if (!previous.is_goto() || !is_true(previous.guard))
    return expr2tc();
  expr2tc divisor;
  for (const goto_programt::instructiont *jump : found->second)
  {
    // A jump that claims were inserted before has moved; its node holds them.
    if (!jump->is_goto())
      return expr2tc();
    const expr2tc tested = nonzero_operand(jump->guard);
    if (is_nil_expr(tested) || (!is_nil_expr(divisor) && tested != divisor))
      return expr2tc();
    divisor = tested;
  }
  return divisor;
}

void goto_checkt::goto_check(goto_programt &goto_program)
{
  const incoming_jumpst jumps = incoming_jumps(goto_program);
  const goto_programt::instructionst::iterator end =
    goto_program.instructions.end();
  // Not a ranged loop because we need it to be an iterator :/
  for (goto_programt::instructionst::iterator it =
         skip_inductive_step(goto_program.instructions.begin(), end);
       it != end;
       it = skip_inductive_step(std::next(it), end))
  {
    goto_programt::instructiont &i = *it;
    const locationt &loc = i.location;

    // goto_check_uninit_vars repeats the index of an access that gets its own
    // claims (#14662). An ASSUME can cut the path before those are reached.
    if (loc.property() == "uninitialised-variable" && !i.is_assume())
      continue;

    new_code.clear();
    assertions.clear();
    nonzero_divisor = guarded_divisor(it, goto_program, jumps);

    check(i.guard, loc);

    if (i.is_other())
    {
      if (has_checked_operand(i.code))
      {
        check(i.code, loc);
      }
      else if (is_code_printf2t(i.code))
      {
        i.code->foreach_operand(
          [this, &loc](const expr2tc &e) { check(e, loc); });
      }
    }
    else if (i.is_assign())
    {
      const code_assign2t &assign = to_code_assign2t(i.code);
      if (!is_dynamic_size2t(assign.target))
      {
        check(assign.target, loc);
        check(assign.source, loc);
        is_instance_check(it, goto_program, assign.target, assign.source, loc);

        // Solidity: detect implicit narrowing in assignments like
        // (signed int)x = (signed int)x + 10  where x is uint8.
        // The target may be a typecast wrapping a narrower variable.
        if (
          config.language.lid == language_idt::SOLIDITY &&
          (enable_overflow_check || enable_unsigned_overflow_check) &&
          loc.get("#sol_unchecked") != "1")
        {
          // Check if the target is a typecast wrapping a narrower variable
          if (
            loc.get_file().as_string().ends_with(".sol") &&
            is_typecast2t(assign.target))
          {
            const typecast2t &tc = to_typecast2t(assign.target);
            const type2tc &inner_type = ns.follow(tc.from->type);
            const type2tc &outer_type = ns.follow(assign.target->type);
            if (
              is_bv_type(inner_type) &&
              inner_type->get_width() < outer_type->get_width())
            {
              expr2tc cast_overflow =
                narrowing_overflow(assign.source, inner_type);
              make_not(cast_overflow);
              guard2tc guard;
              add_guarded_claim(
                cast_overflow,
                "Narrowing assignment overflow",
                "overflow",
                loc,
                guard);
            }
          }
        }
      }
    }
    else if (i.is_function_call())
    {
      i.code->foreach_operand(
        [this, &loc](const expr2tc &e) { check(e, loc); });

      if (enable_overflow_check)
        input_overflow_check(i.code, loc);

      if (enable_clz_zero_check)
        clz_zero_check(i.code, loc);
    }
    else if (i.is_return())
    {
      const code_return2t &ret = to_code_return2t(i.code);
      check(ret.operand, loc);
    }

    // insert new instructions -- make sure targets are not moved
    while (!new_code.instructions.empty())
    {
      // A check can become a function's first instruction, which the
      // value-set analysis uses to look up the callee.
      new_code.instructions.front().function = it->function;
      goto_program.insert_swap(it, new_code.instructions.front());
      new_code.instructions.pop_front();
      ++it;
    }
  }
}

void goto_check(
  const namespacet &ns,
  optionst &options,
  goto_programt &goto_program)
{
  goto_checkt goto_check(ns, options);
  goto_check.goto_check(goto_program);
}

void goto_check(
  const namespacet &ns,
  optionst &options,
  goto_functionst &goto_functions)
{
  goto_checkt goto_check(ns, options);

  for (auto &it : goto_functions.function_map)
  {
    if (!it.second.body.empty())
      goto_check.goto_check(it.second.body);
  }
}
