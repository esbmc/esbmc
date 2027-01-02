#include <solvers/smt/fp/ir_ieee_conv.h>
#include <solvers/smt/smt_solver.h>
#include <solvers/smt/smt_fp_rounding_utils.h>
#include <irep2/irep2_type.h>
#include <util/arith/ieee_float.h>
#include <util/arith/arith_tools.h>
#include <util/expr/type_byte_size.h>
#include <irep2/irep2_utils.h>
#include <map>

ir_ieee_convt::ir_ieee_convt(smt_solver_baset *ctx) : ctx(ctx)
{
}

void ir_ieee_convt::propagate_interval(smt_astt lhs, smt_astt rhs)
{
  auto it = ir_ra_interval_map.find(rhs);
  if (it != ir_ra_interval_map.end())
    ir_ra_interval_map[lhs] = it->second;
}

void ir_ieee_convt::record_rounding(
  smt_astt result,
  smt_astt exact,
  smt_astt defined,
  smt_astt side1,
  smt_astt side2,
  const floatbv_type2t &fbv_type)
{
  smt_astt finite = ctx->mk_and(
    is_finite_real(side1, fbv_type), is_finite_real(side2, fbv_type));
  rounded_from[result] = {
    exact, ctx->mk_and(defined, finite), fbv_type.fraction, ctx->ctx_level};
}

void ir_ieee_convt::propagate_rounding(smt_astt lhs, smt_astt rhs)
{
  auto it = rounded_from.find(payload(rhs));
  if (it == rounded_from.end())
    return;
  roundingt rounding = it->second;
  rounding.level = ctx->ctx_level;
  rounded_from[lhs] = rounding;
}

bool ir_ieee_convt::has_ranged_values(const type2tc &type) const
{
  return ctx->ir_ieee && ctx->int_encoding && is_bv_type(type) &&
         type->get_width() < 32;
}

/// Smallest and largest value of the bit-vector type @p type.
static std::pair<BigInt, BigInt> type_range(const type2tc &type)
{
  const unsigned w = type->get_width();
  if (is_signedbv_type(type))
    return {-BigInt::power2(w - 1), BigInt::power2(w - 1) - 1};
  return {BigInt(0), BigInt::power2(w) - 1};
}

smt_astt ir_ieee_convt::wrap_narrow_int(const expr2tc &expr, smt_astt a)
{
  if (!has_ranged_values(expr->type))
    return a;

  const auto [lo, hi] = type_range(expr->type);
  const BigInt modulus = hi - lo + 1;
  switch (expr->expr_id)
  {
  case expr2t::constant_int_id:
  {
    const BigInt &value = to_constant_int2t(expr).value;
    if (lo <= value && value <= hi)
      return a;
    break;
  }
  case expr2t::typecast_id:
  {
    const type2tc &from = to_typecast2t(expr).from->type;
    if (is_bool_type(from))
      return a;
    if (has_ranged_values(from))
    {
      const auto [from_lo, from_hi] = type_range(from);
      if (lo <= from_lo && from_hi <= hi)
        return a;
    }
    break;
  }
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  case expr2t::div_id:
  case expr2t::neg_id:
  case expr2t::shl_id:
  case expr2t::bitnot_id:
  case expr2t::byte_update_id:
    break;
  default:
    return a;
  }

  smt_astt lo_i = ctx->mk_smt_int(lo);
  smt_astt hi_i = ctx->mk_smt_int(hi);
  smt_astt modulus_i = ctx->mk_smt_int(modulus);
  smt_astt wrapped = ctx->mk_mod(a, modulus_i);
  if (is_signedbv_type(expr->type))
    wrapped = ctx->mk_ite(
      ctx->mk_le(wrapped, hi_i), wrapped, ctx->mk_sub(wrapped, modulus_i));
  return ctx->mk_ite(
    ctx->mk_and(ctx->mk_le(lo_i, a), ctx->mk_le(a, hi_i)), a, wrapped);
}

void ir_ieee_convt::assert_symbol_range(
  const std::string &name,
  smt_astt sym_ast,
  const symbol2t &sym)
{
  if (!has_ranged_values(sym.type) || !ir_ieee_ranged_syms.insert(name).second)
    return;

  const auto [lo, hi] = type_range(sym.type);
  ctx->assert_ast(ctx->mk_le(ctx->mk_smt_int(lo), sym_ast));
  ctx->assert_ast(ctx->mk_le(sym_ast, ctx->mk_smt_int(hi)));
}

void ir_ieee_convt::assert_representable_magnitude(
  smt_astt sym_ast,
  const floatbv_type2t &fbv_type)
{
  smt_astt abs_sym = abs_real(sym_ast);
  // The double sentinel represents infinity for every float width, matching
  // the constant_floatbv encoding in smt_solver.cpp.
  ctx->assert_ast(ctx->mk_or(
    ctx->mk_le(abs_sym, get_max_normal_real(fbv_type)),
    ctx->mk_eq(abs_sym, ctx->get_double_inf_sentinel())));
}

ir_ieee_convt::ra_interval_t ir_ieee_convt::get_interval(smt_astt t) const
{
  auto it = ir_ra_interval_map.find(t);
  return it != ir_ra_interval_map.end() ? it->second : ra_interval_t{t, t};
}

void ir_ieee_convt::store_interval(smt_astt t, smt_astt lo, smt_astt hi)
{
  ir_ra_interval_map[t] = {lo, hi};
}

void ir_ieee_convt::store_nan_pred(smt_astt t, smt_astt nan_pred)
{
  ir_ieee_nan_map[t] = nan_pred;
}

smt_astt ir_ieee_convt::get_nan_pred(smt_astt t) const
{
  auto it = ir_ieee_nan_map.find(t);
  return it != ir_ieee_nan_map.end() ? it->second : nullptr;
}

void ir_ieee_convt::propagate_nan_pred(smt_astt lhs, smt_astt rhs)
{
  auto it = ir_ieee_nan_map.find(rhs);
  if (it != ir_ieee_nan_map.end())
    ir_ieee_nan_map[lhs] = it->second;
}

// Six times the infinity sentinel: both markers are a third away from twice
// it.
static const BigInt six_inf_sentinel =
  ((power(2, 53) - 1) * power(2, 971) + 1) * 6;

smt_astt ir_ieee_convt::nan_sentinel() const
{
  static const std::string val = integer2string(six_inf_sentinel + 1) + "/3";
  return ctx->mk_smt_real(val);
}

smt_astt ir_ieee_convt::neg_zero_sentinel() const
{
  static const std::string val =
    "-" + integer2string(six_inf_sentinel + 2) + "/3";
  return ctx->mk_smt_real(val);
}

smt_astt ir_ieee_convt::carry_nan_in_value(const expr2tc &expr, smt_astt a)
{
  if (!ctx->ir_ieee || !is_floatbv_type(expr->type) || nan_payload.contains(a))
    return a;

  smt_astt nan_p = get_nan_pred(a);
  if (!nan_p)
  {
    if (!is_symbol2t(expr) && !is_member2t(expr) && !is_index2t(expr))
      return a;
    smt_astt n = nan_sentinel();
    smt_astt zero = ctx->get_zero_real();
    smt_astt is_nan =
      ctx->mk_or(ctx->mk_eq(a, n), ctx->mk_eq(a, ctx->mk_sub(zero, n)));
    if (is_symbol2t(expr))
    {
      store_nan_pred(a, is_nan);
      return a;
    }
    smt_astt is_neg_zero = ctx->mk_eq(a, neg_zero_sentinel());
    smt_astt read = ctx->mk_ite(is_neg_zero, zero, a);
    store_nan_pred(read, is_nan);
    store_neg_zero_pred(read, is_neg_zero);
    return read;
  }

  smt_astt n = nan_sentinel();
  smt_astt carried = ctx->mk_ite(nan_p, n, a);
  auto [lo, hi] = get_interval(a);
  store_interval(carried, ctx->mk_ite(nan_p, n, lo), ctx->mk_ite(nan_p, n, hi));
  store_nan_pred(carried, nan_p);
  if (smt_astt neg_zero = get_neg_zero_pred(a))
    store_neg_zero_pred(carried, ctx->mk_and(ctx->mk_not(nan_p), neg_zero));
  nan_payload.emplace(carried, std::make_pair(a, ctx->ctx_level));
  return carried;
}

smt_astt ir_ieee_convt::payload(smt_astt a) const
{
  auto it = nan_payload.find(a);
  return it == nan_payload.end() ? a : it->second.first;
}

smt_astt ir_ieee_convt::arith_operand(const expr2tc &e)
{
  return payload(ctx->convert_ast(e));
}

smt_astt ir_ieee_convt::stored(const expr2tc &e)
{
  smt_astt a = ctx->convert_ast(e);
  if (!ctx->ir_ieee || !is_floatbv_type(e->type))
    return a;
  smt_astt neg_zero = get_neg_zero_pred(a);
  return neg_zero ? ctx->mk_ite(neg_zero, neg_zero_sentinel(), a) : a;
}

void ir_ieee_convt::merge_preds(
  smt_astt a,
  smt_astt cond,
  smt_astt t,
  smt_astt f)
{
  auto or_false = [this](smt_astt p) {
    return p ? p : ctx->mk_smt_bool(false);
  };
  smt_astt nan_t = get_nan_pred(t);
  smt_astt nan_f = get_nan_pred(f);
  if (nan_t || nan_f)
    store_nan_pred(a, ctx->mk_ite(cond, or_false(nan_t), or_false(nan_f)));
  smt_astt nz_t = get_neg_zero_pred(t);
  smt_astt nz_f = get_neg_zero_pred(f);
  if (nz_t || nz_f)
    store_neg_zero_pred(a, ctx->mk_ite(cond, or_false(nz_t), or_false(nz_f)));
}

void ir_ieee_convt::pop_nan_payloads(unsigned level)
{
  std::erase_if(
    nan_payload, [level](const auto &kv) { return kv.second.second >= level; });
  std::erase_if(
    rounded_from, [level](const auto &kv) { return kv.second.level >= level; });
}

void ir_ieee_convt::uncarry_compared(
  const expr2tc &expr,
  std::vector<smt_astt> &args) const
{
  if (
    ctx->ir_ieee && is_comparison_expr(expr) &&
    is_floatbv_type(*expr->get_sub_expr(0)))
    for (smt_astt &arg : args)
      arg = payload(arg);
}

void ir_ieee_convt::assert_monotone_rounding(
  const expr2tc &expr,
  const std::vector<smt_astt> &args)
{
  // On == and != the bounds rarely decide anything and slow Z3 down.
  switch (expr->expr_id)
  {
  case expr2t::lessthan_id:
  case expr2t::lessthanequal_id:
  case expr2t::greaterthan_id:
  case expr2t::greaterthanequal_id:
    break;
  default:
    return;
  }
  const type2tc &type = (*expr->get_sub_expr(0))->type;
  if (!is_floatbv_type(type) || type != (*expr->get_sub_expr(1))->type)
    return;
  const floatbv_type2t &fbv_type = to_floatbv_type(type);

  auto bound = [&](smt_astt result, smt_astt other, const expr2tc &other_expr) {
    auto it = rounded_from.find(result);
    // A float widened to double keeps its AST, but a double need not be a
    // fixed point of rounding to float.
    if (it == rounded_from.end() || it->second.fraction != fbv_type.fraction)
      return;
    const auto &[exact, defined, fraction, level] = it->second;
    // The infinity sentinel is not a fixed point of rounding: max_normal + 1
    // rounds to max_normal. Z3 is faster without the test on a constant.
    const bool finite_constant =
      is_constant_floatbv2t(other_expr) &&
      to_constant_floatbv2t(other_expr).value.is_finite();
    smt_astt guard = finite_constant
                       ? defined
                       : ctx->mk_and(defined, is_finite_real(other, fbv_type));
    ctx->assert_ast(ctx->mk_implies(
      guard,
      ctx->mk_and(
        ctx->mk_implies(ctx->mk_le(exact, other), ctx->mk_le(result, other)),
        ctx->mk_implies(ctx->mk_ge(exact, other), ctx->mk_ge(result, other)))));
  };
  bound(args[0], args[1], *expr->get_sub_expr(1));
  bound(args[1], args[0], *expr->get_sub_expr(0));
}

void ir_ieee_convt::store_neg_zero_pred(smt_astt t, smt_astt neg_zero_pred)
{
  ir_ieee_neg_zero_map[t] = neg_zero_pred;
}

smt_astt ir_ieee_convt::get_neg_zero_pred(smt_astt t) const
{
  auto it = ir_ieee_neg_zero_map.find(t);
  return it != ir_ieee_neg_zero_map.end() ? it->second : nullptr;
}

smt_astt ir_ieee_convt::is_negative(smt_astt t) const
{
  smt_astt negative = ctx->mk_lt(t, ctx->mk_smt_real("0"));
  smt_astt neg_zero = get_neg_zero_pred(t);
  return neg_zero ? ctx->mk_or(negative, neg_zero) : negative;
}

void ir_ieee_convt::store_zero_sign(
  smt_astt result,
  smt_astt operand,
  bool flip)
{
  smt_astt negative = is_negative(operand);
  store_neg_zero_pred(
    result,
    ctx->mk_and(
      ctx->mk_eq(result, ctx->get_zero_real()),
      flip ? ctx->mk_not(negative) : negative));
}

void ir_ieee_convt::assert_absorbed_sum(
  smt_astt result,
  smt_astt a,
  smt_astt b,
  bool negate_b,
  const floatbv_type2t &fbv_type,
  const expr2tc &rounding_mode)
{
  // |y| < |x| * 2^-(f+2) is below half an ulp of x, so a round-to-nearest sum
  // is x itself.
  smt_astt nearest = ctx->mk_or(
    ctx->rounding_mode_is(rounding_mode, ieee_floatt::ROUND_TO_EVEN),
    ctx->rounding_mode_is(rounding_mode, ieee_floatt::ROUND_TO_AWAY));
  smt_astt zero = ctx->get_zero_real();
  smt_astt scale =
    ctx->mk_smt_real(integer2string(power(2, fbv_type.fraction + 2)));
  auto absorbs = [&](smt_astt big, smt_astt big_value, smt_astt small) {
    smt_astt cond = ctx->mk_and(
      ctx->mk_lt(ctx->mk_mul(abs_real(small), scale), abs_real(big)),
      ctx->mk_not(is_inf_real(big, fbv_type)));
    if (smt_astt nan = get_nan_pred(big))
      cond = ctx->mk_and(cond, ctx->mk_not(nan));
    ctx->assert_ast(ctx->mk_implies(
      ctx->mk_and(nearest, cond), ctx->mk_eq(result, big_value)));
  };
  absorbs(a, a, b);
  absorbs(b, negate_b ? ctx->mk_sub(zero, b) : b, a);
}

void ir_ieee_convt::assert_sum_monotone(
  smt_astt result,
  smt_astt exact,
  smt_astt a,
  smt_astt b,
  bool negate_b,
  const floatbv_type2t &fbv_type,
  smt_astt guard)
{
  smt_astt zero = ctx->get_zero_real();
  smt_astt addend = negate_b ? ctx->mk_sub(zero, b) : b;
  auto monotone = [&](smt_astt base, smt_astt other) {
    ctx->assert_ast(ctx->mk_implies(
      ctx->mk_and(guard, ctx->mk_ge(other, zero)), ctx->mk_ge(result, base)));
    ctx->assert_ast(ctx->mk_implies(
      ctx->mk_and(guard, ctx->mk_le(other, zero)), ctx->mk_le(result, base)));
  };
  monotone(a, addend);
  monotone(addend, a);

  // x + x and x - x are exact, and the bounds below slow Z3 down on them.
  if (a == b)
    return;

  // 2 * min(a, b) <= a + b <= 2 * max(a, b), and doubling is exact. Past the
  // largest value a directed mode returns that value, which may break this.
  smt_astt ordered = ctx->mk_le(a, addend);
  smt_astt min = ctx->mk_ite(ordered, a, addend);
  smt_astt max = ctx->mk_ite(ordered, addend, a);
  ctx->assert_ast(ctx->mk_implies(
    ctx->mk_and(guard, is_finite_real(exact, fbv_type)),
    ctx->mk_and(
      ctx->mk_le(ctx->mk_add(min, min), result),
      ctx->mk_le(result, ctx->mk_add(max, max)))));
}

void ir_ieee_convt::store_zero_sum_sign(
  smt_astt result,
  smt_astt exact,
  smt_astt a_neg,
  smt_astt b_neg,
  const expr2tc &rounding_mode)
{
  smt_astt rdn =
    ctx->rounding_mode_is(rounding_mode, ieee_floatt::ROUND_TO_MINUS_INF);
  smt_astt neg_zero = ctx->mk_and(
    ctx->mk_eq(exact, ctx->mk_smt_real("0")),
    ctx->mk_or(
      ctx->mk_and(a_neg, b_neg), ctx->mk_and(rdn, ctx->mk_xor(a_neg, b_neg))));
  store_neg_zero_pred(
    result, combine_nan_preds(get_neg_zero_pred(result), neg_zero));
}

void ir_ieee_convt::propagate_neg_zero_pred(smt_astt lhs, smt_astt rhs)
{
  auto it = ir_ieee_neg_zero_map.find(rhs);
  if (it != ir_ieee_neg_zero_map.end())
    ir_ieee_neg_zero_map[lhs] = it->second;
}

void ir_ieee_convt::propagate_neg_zero_through_ite(
  smt_astt outer,
  smt_astt inner,
  smt_astt guard)
{
  smt_astt inner_neg_zero = get_neg_zero_pred(inner);
  if (inner_neg_zero)
    store_neg_zero_pred(outer, ctx->mk_and(guard, inner_neg_zero));
}

smt_astt ir_ieee_convt::combine_nan_preds(smt_astt a, smt_astt b) const
{
  if (!a && !b)
    return nullptr;
  if (!a)
    return b;
  if (!b)
    return a;
  return ctx->mk_or(a, b);
}

smt_astt
ir_ieee_convt::get_min_normal_real(const floatbv_type2t &fbv_type) const
{
  const auto single_spec = ieee_float_spect::single_precision();
  return (fbv_type.exponent == single_spec.e &&
          fbv_type.fraction == single_spec.f)
           ? ctx->get_single_min_normal()
           : ctx->get_double_min_normal();
}

smt_astt
ir_ieee_convt::get_max_normal_real(const floatbv_type2t &fbv_type) const
{
  const auto single_spec = ieee_float_spect::single_precision();
  return (fbv_type.exponent == single_spec.e &&
          fbv_type.fraction == single_spec.f)
           ? ctx->get_single_max_normal()
           : ctx->get_double_max_normal();
}

smt_astt ir_ieee_convt::abs_real(smt_astt x) const
{
  smt_astt zero = ctx->get_zero_real();
  return ctx->mk_ite(ctx->mk_lt(x, zero), ctx->mk_sub(zero, x), x);
}

smt_astt
ir_ieee_convt::is_pos_inf_real(smt_astt x, const floatbv_type2t &fbv_type) const
{
  return ctx->mk_gt(x, get_max_normal_real(fbv_type));
}

smt_astt
ir_ieee_convt::is_neg_inf_real(smt_astt x, const floatbv_type2t &fbv_type) const
{
  smt_astt max_normal = get_max_normal_real(fbv_type);
  return ctx->mk_lt(x, ctx->mk_sub(ctx->get_zero_real(), max_normal));
}

smt_astt
ir_ieee_convt::is_inf_real(smt_astt x, const floatbv_type2t &fbv_type) const
{
  return ctx->mk_or(is_pos_inf_real(x, fbv_type), is_neg_inf_real(x, fbv_type));
}

smt_astt
ir_ieee_convt::is_finite_real(smt_astt x, const floatbv_type2t &fbv_type) const
{
  smt_astt finite = ctx->mk_not(is_inf_real(x, fbv_type));
  smt_astt nan = get_nan_pred(x);
  return nan ? ctx->mk_and(finite, ctx->mk_not(nan)) : finite;
}

smt_astt
ir_ieee_convt::apply_nan_cmp(smt_astt cmp, smt_astt a, smt_astt b, bool is_neq)
{
  smt_astt either_nan = combine_nan_preds(get_nan_pred(a), get_nan_pred(b));
  if (!either_nan)
    return cmp;
  return ctx->mk_ite(either_nan, ctx->mk_smt_bool(is_neq), cmp);
}

std::pair<smt_astt, smt_astt> ir_ieee_convt::apply_ieee754_nearest_enclosure(
  smt_astt real_result,
  smt_astt lo_r,
  smt_astt hi_r,
  const floatbv_type2t &fbv_type,
  const std::string &tag)
{
  const auto double_spec = ieee_float_spect::double_precision();
  const auto single_spec = ieee_float_spect::single_precision();
  smt_astt eps_rel = nullptr;
  smt_astt eps_abs = nullptr;
  if (fbv_type.exponent == double_spec.e && fbv_type.fraction == double_spec.f)
  {
    eps_rel = ctx->get_double_eps_rel();
    eps_abs = ctx->get_double_min_subnormal();
  }
  else if (
    fbv_type.exponent == single_spec.e && fbv_type.fraction == single_spec.f)
  {
    eps_rel = ctx->get_single_eps_rel();
    eps_abs = ctx->get_single_min_subnormal();
  }
  else
  {
    assert(!"apply_ieee754_nearest_enclosure: unsupported FP format");
    abort();
  }

  smt_sortt rs = ctx->mk_real_sort();
  smt_astt zero = ctx->mk_smt_real("0.0");

  smt_astt abs_lo =
    ctx->mk_ite(ctx->mk_lt(lo_r, zero), ctx->mk_sub(zero, lo_r), lo_r);
  smt_astt bound_lo = ctx->mk_add(ctx->mk_mul(eps_rel, abs_lo), eps_abs);

  smt_astt abs_hi =
    ctx->mk_ite(ctx->mk_lt(hi_r, zero), ctx->mk_sub(zero, hi_r), hi_r);
  smt_astt bound_hi = ctx->mk_add(ctx->mk_mul(eps_rel, abs_hi), eps_abs);

  smt_astt ra_lo_expr = ctx->mk_sub(lo_r, bound_lo);
  smt_astt ra_hi_expr = ctx->mk_add(hi_r, bound_hi);

  smt_astt ra_lo = ctx->mk_fresh(rs, "ra_lo" + tag + "::", nullptr);
  smt_astt ra_hi = ctx->mk_fresh(rs, "ra_hi" + tag + "::", nullptr);

  ctx->assert_ast(ctx->mk_le(ra_lo, ra_lo_expr));
  ctx->assert_ast(ctx->mk_le(ra_lo_expr, ra_lo));
  ctx->assert_ast(ctx->mk_le(ra_hi, ra_hi_expr));
  ctx->assert_ast(ctx->mk_le(ra_hi_expr, ra_hi));

  ctx->assert_ast(ctx->mk_le(ra_lo, real_result));
  ctx->assert_ast(ctx->mk_le(real_result, ra_hi));
  ctx->assert_ast(ctx->mk_le(ra_lo, ra_hi));

  return {ra_lo, ra_hi};
}

std::pair<smt_astt, smt_astt> ir_ieee_convt::apply_ieee754_rup_enclosure(
  smt_astt real_result,
  smt_astt lo_r,
  smt_astt hi_r,
  const floatbv_type2t &fbv_type)
{
  const auto double_spec = ieee_float_spect::double_precision();
  const auto single_spec = ieee_float_spect::single_precision();
  smt_astt eps_rel_dir = nullptr;
  smt_astt eps_abs = nullptr;
  if (fbv_type.exponent == double_spec.e && fbv_type.fraction == double_spec.f)
  {
    eps_rel_dir = ctx->get_double_eps_up();
    eps_abs = ctx->get_double_min_subnormal();
  }
  else if (
    fbv_type.exponent == single_spec.e && fbv_type.fraction == single_spec.f)
  {
    eps_rel_dir = ctx->get_single_eps_up();
    eps_abs = ctx->get_single_min_subnormal();
  }
  else
  {
    assert(!"apply_ieee754_rup_enclosure: unsupported FP format");
    abort();
  }

  smt_sortt rs = ctx->mk_real_sort();
  smt_astt zero = ctx->mk_smt_real("0.0");

  smt_astt abs_hi =
    ctx->mk_ite(ctx->mk_lt(hi_r, zero), ctx->mk_sub(zero, hi_r), hi_r);
  smt_astt bound_hi = ctx->mk_add(ctx->mk_mul(eps_rel_dir, abs_hi), eps_abs);
  smt_astt ra_hi_expr = ctx->mk_add(hi_r, bound_hi);

  smt_astt ra_lo = ctx->mk_fresh(rs, "ra_lo_up::", nullptr);
  smt_astt ra_hi = ctx->mk_fresh(rs, "ra_hi_up::", nullptr);

  ctx->assert_ast(ctx->mk_le(ra_lo, lo_r));
  ctx->assert_ast(ctx->mk_le(lo_r, ra_lo));

  ctx->assert_ast(ctx->mk_le(ra_hi, ra_hi_expr));
  ctx->assert_ast(ctx->mk_le(ra_hi_expr, ra_hi));

  ctx->assert_ast(ctx->mk_le(ra_lo, real_result));
  ctx->assert_ast(ctx->mk_le(real_result, ra_hi));
  ctx->assert_ast(ctx->mk_le(ra_lo, ra_hi));

  return {ra_lo, ra_hi};
}

std::pair<smt_astt, smt_astt> ir_ieee_convt::apply_ieee754_rdn_enclosure(
  smt_astt real_result,
  smt_astt lo_r,
  smt_astt hi_r,
  const floatbv_type2t &fbv_type)
{
  const auto double_spec = ieee_float_spect::double_precision();
  const auto single_spec = ieee_float_spect::single_precision();
  smt_astt eps_rel_dir = nullptr;
  smt_astt eps_abs = nullptr;
  if (fbv_type.exponent == double_spec.e && fbv_type.fraction == double_spec.f)
  {
    eps_rel_dir = ctx->get_double_eps_up();
    eps_abs = ctx->get_double_min_subnormal();
  }
  else if (
    fbv_type.exponent == single_spec.e && fbv_type.fraction == single_spec.f)
  {
    eps_rel_dir = ctx->get_single_eps_up();
    eps_abs = ctx->get_single_min_subnormal();
  }
  else
  {
    assert(!"apply_ieee754_rdn_enclosure: unsupported FP format");
    abort();
  }

  smt_sortt rs = ctx->mk_real_sort();
  smt_astt zero = ctx->mk_smt_real("0.0");

  smt_astt abs_lo =
    ctx->mk_ite(ctx->mk_lt(lo_r, zero), ctx->mk_sub(zero, lo_r), lo_r);
  smt_astt bound_lo = ctx->mk_add(ctx->mk_mul(eps_rel_dir, abs_lo), eps_abs);
  smt_astt ra_lo_expr = ctx->mk_sub(lo_r, bound_lo);

  smt_astt ra_lo = ctx->mk_fresh(rs, "ra_lo_dn::", nullptr);
  smt_astt ra_hi = ctx->mk_fresh(rs, "ra_hi_dn::", nullptr);

  ctx->assert_ast(ctx->mk_le(ra_lo, ra_lo_expr));
  ctx->assert_ast(ctx->mk_le(ra_lo_expr, ra_lo));

  ctx->assert_ast(ctx->mk_le(ra_hi, hi_r));
  ctx->assert_ast(ctx->mk_le(hi_r, ra_hi));

  ctx->assert_ast(ctx->mk_le(ra_lo, real_result));
  ctx->assert_ast(ctx->mk_le(real_result, ra_hi));
  ctx->assert_ast(ctx->mk_le(ra_lo, ra_hi));

  return {ra_lo, ra_hi};
}

std::pair<smt_astt, smt_astt> ir_ieee_convt::apply_ieee754_rtz_enclosure(
  smt_astt real_result,
  smt_astt lo_r,
  smt_astt hi_r,
  const floatbv_type2t &fbv_type)
{
  const auto double_spec = ieee_float_spect::double_precision();
  const auto single_spec = ieee_float_spect::single_precision();
  smt_astt eps_rel_dir = nullptr;
  smt_astt eps_abs = nullptr;
  if (fbv_type.exponent == double_spec.e && fbv_type.fraction == double_spec.f)
  {
    eps_rel_dir = ctx->get_double_eps_up();
    eps_abs = ctx->get_double_min_subnormal();
  }
  else if (
    fbv_type.exponent == single_spec.e && fbv_type.fraction == single_spec.f)
  {
    eps_rel_dir = ctx->get_single_eps_up();
    eps_abs = ctx->get_single_min_subnormal();
  }
  else
  {
    assert(!"apply_ieee754_rtz_enclosure: unsupported FP format");
    abort();
  }

  smt_sortt rs = ctx->mk_real_sort();
  smt_astt zero = ctx->mk_smt_real("0.0");

  smt_astt abs_lo =
    ctx->mk_ite(ctx->mk_lt(lo_r, zero), ctx->mk_sub(zero, lo_r), lo_r);
  smt_astt abs_hi =
    ctx->mk_ite(ctx->mk_lt(hi_r, zero), ctx->mk_sub(zero, hi_r), hi_r);

  smt_astt bound_lo = ctx->mk_add(ctx->mk_mul(eps_rel_dir, abs_lo), eps_abs);
  smt_astt bound_hi = ctx->mk_add(ctx->mk_mul(eps_rel_dir, abs_hi), eps_abs);

  smt_astt abs_max = ctx->mk_ite(ctx->mk_le(abs_lo, abs_hi), abs_hi, abs_lo);
  smt_astt bound_max = ctx->mk_add(ctx->mk_mul(eps_rel_dir, abs_max), eps_abs);

  smt_astt lo_nonneg = ctx->mk_le(zero, lo_r);
  smt_astt hi_nonpos = ctx->mk_le(hi_r, zero);

  smt_astt ra_lo_expr = ctx->mk_ite(
    lo_nonneg,
    ctx->mk_sub(lo_r, bound_lo),
    ctx->mk_ite(hi_nonpos, lo_r, ctx->mk_sub(lo_r, bound_max)));

  smt_astt ra_hi_expr = ctx->mk_ite(
    lo_nonneg,
    hi_r,
    ctx->mk_ite(
      hi_nonpos, ctx->mk_add(hi_r, bound_hi), ctx->mk_add(hi_r, bound_max)));

  smt_astt ra_lo = ctx->mk_fresh(rs, "ra_lo_tz::", nullptr);
  smt_astt ra_hi = ctx->mk_fresh(rs, "ra_hi_tz::", nullptr);

  ctx->assert_ast(ctx->mk_le(ra_lo, ra_lo_expr));
  ctx->assert_ast(ctx->mk_le(ra_lo_expr, ra_lo));

  ctx->assert_ast(ctx->mk_le(ra_hi, ra_hi_expr));
  ctx->assert_ast(ctx->mk_le(ra_hi_expr, ra_hi));

  ctx->assert_ast(ctx->mk_le(ra_lo, real_result));
  ctx->assert_ast(ctx->mk_le(real_result, ra_hi));
  ctx->assert_ast(ctx->mk_le(ra_lo, ra_hi));

  return {ra_lo, ra_hi};
}

std::pair<smt_astt, smt_astt>
ir_ieee_convt::widen_to_result(smt_astt lo, smt_astt hi, smt_astt result)
{
  smt_astt zero_r = ctx->get_zero_real();
  for (smt_astt v : {zero_r, result})
  {
    lo = ctx->mk_ite(ctx->mk_lt(lo, v), lo, v);
    hi = ctx->mk_ite(ctx->mk_lt(v, hi), hi, v);
  }
  return {lo, hi};
}

std::pair<smt_astt, smt_astt> ir_ieee_convt::apply_enclosure(
  smt_astt real_result,
  smt_astt lo_r,
  smt_astt hi_r,
  const floatbv_type2t &fbv_type,
  const expr2tc &rounding_mode)
{
  if (smt_fp_rounding_utils::is_nearest_rounding_mode(rounding_mode))
    return apply_ieee754_nearest_enclosure(
      real_result, lo_r, hi_r, fbv_type, "");
  if (smt_fp_rounding_utils::is_round_to_away(rounding_mode))
    return apply_ieee754_nearest_enclosure(
      real_result, lo_r, hi_r, fbv_type, "_aw");
  if (smt_fp_rounding_utils::is_round_to_plus_inf(rounding_mode))
    return apply_ieee754_rup_enclosure(real_result, lo_r, hi_r, fbv_type);
  if (smt_fp_rounding_utils::is_round_to_minus_inf(rounding_mode))
    return apply_ieee754_rdn_enclosure(real_result, lo_r, hi_r, fbv_type);
  if (smt_fp_rounding_utils::is_round_to_zero(rounding_mode))
    return apply_ieee754_rtz_enclosure(real_result, lo_r, hi_r, fbv_type);
  // A symbolic mode rounds either way (#11956).
  return {
    apply_ieee754_rdn_enclosure(real_result, lo_r, hi_r, fbv_type).first,
    apply_ieee754_rup_enclosure(real_result, lo_r, hi_r, fbv_type).second};
}

smt_astt ir_ieee_convt::round_to_format(
  smt_astt exact,
  smt_astt exact_is_int,
  std::initializer_list<smt_astt> operands,
  const floatbv_type2t &fbv_type,
  const expr2tc &rounding_mode,
  smt_astt pos_inf,
  smt_astt neg_inf,
  bool is_sum,
  bool pow2_scale)
{
  // A sum is a multiple of the smallest subnormal, so it never underflows.
  smt_astt flushed =
    is_sum ? exact : ctx->mk_subnormal_flush(exact, fbv_type, rounding_mode);
  // Returning the exact value would make every operation exact (#11807):
  // the result is any real in the rounding enclosure of the point interval.
  auto [lo, hi] =
    apply_enclosure(flushed, flushed, flushed, fbv_type, rounding_mode);
  // A concrete mode rounds equal reals to equal results, so x / 2 and
  // x * 0.5 agree; a symbolic mode keeps an independent result per use.
  // Z3 orders its search by symbol name: renaming these makes it time out on
  // some nonlinear products.
  static const std::map<BigInt, std::string> mode_names = {
    {ieee_floatt::ROUND_TO_EVEN, "rne"},
    {ieee_floatt::ROUND_TO_AWAY, "rna"},
    {ieee_floatt::ROUND_TO_PLUS_INF, "rup"},
    {ieee_floatt::ROUND_TO_MINUS_INF, "rdn"},
    {ieee_floatt::ROUND_TO_ZERO, "rtz"}};
  const auto mode =
    !is_nil_expr(rounding_mode) && is_constant_int2t(rounding_mode)
      ? mode_names.find(to_constant_int2t(rounding_mode).value)
      : mode_names.end();
  const bool concrete_mode = mode != mode_names.end();
  auto round = [&](smt_astt x) {
    return ctx->mk_smt_uninterpreted_function(
      fmt::format(
        "ra_round::{}::{}::{}",
        mode->second,
        fbv_type.exponent,
        fbv_type.fraction),
      {x},
      ctx->mk_real_sort());
  };
  smt_astt rounded =
    concrete_mode ? round(flushed)
                  : ctx->mk_fresh(ctx->mk_real_sort(), "ra_rounded::", nullptr);
  ctx->assert_ast(ctx->mk_le(lo, rounded));
  ctx->assert_ast(ctx->mk_le(rounded, hi));

  // Only underflow, modelled by the flush, rounds a nonzero value to zero.
  smt_astt zero = ctx->get_zero_real();
  ctx->assert_ast(
    ctx->mk_implies(ctx->mk_lt(zero, flushed), ctx->mk_lt(zero, rounded)));
  ctx->assert_ast(
    ctx->mk_implies(ctx->mk_lt(flushed, zero), ctx->mk_lt(rounded, zero)));

  // IEEE 754 returns a representable exact result unchanged. Recognise zero,
  // an integer within the significand range and the value of an operand.
  smt_astt representable = ctx->mk_eq(flushed, zero);
  if (exact_is_int)
  {
    smt_astt max_int =
      ctx->mk_smt_real(integer2string(power(2, fbv_type.fraction + 1)));
    representable = ctx->mk_or(
      representable,
      ctx->mk_and(
        exact_is_int,
        ctx->mk_and(
          ctx->mk_le(ctx->mk_sub(zero, max_int), flushed),
          ctx->mk_le(flushed, max_int))));
  }
  smt_astt abs_flushed = abs_real(flushed);
  // The infinity and NaN sentinels are not values of the format, so the rules
  // below, which start from representable operands, do not hold for them.
  smt_astt finite_operands = ctx->mk_smt_bool(true);
  for (smt_astt op : operands)
    finite_operands =
      ctx->mk_and(finite_operands, ctx->mk_not(is_inf_real(op, fbv_type)));
  if (is_sum)
  {
    constexpr unsigned grid_bits = 10;
    smt_astt scale = ctx->mk_smt_real(integer2string(power(2, grid_bits)));
    smt_astt bound = ctx->mk_smt_real(
      integer2string(power(2, fbv_type.fraction + 1 - grid_bits)));
    smt_astt on_grid = ctx->mk_and(
      ctx->mk_le(ctx->mk_sub(zero, bound), flushed),
      ctx->mk_le(flushed, bound));
    // A sum is a multiple of the smaller operand's ulp, so one no larger than
    // either operand fits the significand (Sterbenz), e.g. 1.5 - 1.1.
    smt_astt cancels = finite_operands;
    for (smt_astt op : operands)
    {
      on_grid = ctx->mk_and(on_grid, ctx->mk_isint(ctx->mk_mul(op, scale)));
      cancels = ctx->mk_and(cancels, ctx->mk_le(abs_flushed, abs_real(op)));
      // An operand rounds to itself, also where a later sum is equal to it:
      // d = a - b; d + b == a. Products gain little and solve slower.
      if (concrete_mode)
        ctx->assert_ast(
          ctx->mk_implies(finite_operands, ctx->mk_eq(round(op), op)));
    }
    representable = ctx->mk_or(representable, ctx->mk_or(on_grid, cancels));
  }
  // Scaling by 2^k keeps the significand, so a normal-range result is exact.
  representable = ctx->mk_or(
    representable,
    ctx->mk_and(
      pow2_scale ? finite_operands : ctx->mk_smt_bool(false),
      ctx->mk_and(
        ctx->mk_le(get_min_normal_real(fbv_type), abs_flushed),
        ctx->mk_le(abs_flushed, get_max_normal_real(fbv_type)))));
  for (smt_astt op : operands)
    representable = ctx->mk_or(
      representable,
      ctx->mk_or(
        ctx->mk_eq(flushed, op), ctx->mk_eq(flushed, ctx->mk_sub(zero, op))));
  ctx->assert_ast(ctx->mk_implies(representable, ctx->mk_eq(rounded, flushed)));

  // Infinity is the sentinel, which arithmetic does not preserve: an infinite
  // operand gives an infinite result through pos_inf/neg_inf, not through
  // `exact`.
  smt_astt result = saturate(
    flushed,
    rounded,
    fbv_type,
    rounding_mode,
    pos_inf ? pos_inf : ctx->mk_smt_bool(false),
    neg_inf ? neg_inf : ctx->mk_smt_bool(false));
  if (smt_astt neg_zero = get_neg_zero_pred(flushed))
    store_neg_zero_pred(result, neg_zero);
  return result;
}

static bool is_pow2_constant(const expr2tc &e)
{
  if (!is_constant_floatbv2t(e))
    return false;
  const ieee_floatt &v = to_constant_floatbv2t(e).value;
  return v.is_normal() && v.get_fraction() == power(2, v.spec.f);
}

static bool is_single_or_double(const floatbv_type2t &fbv_type)
{
  const auto double_spec = ieee_float_spect::double_precision();
  const auto single_spec = ieee_float_spect::single_precision();
  return (fbv_type.exponent == double_spec.e &&
          fbv_type.fraction == double_spec.f) ||
         (fbv_type.exponent == single_spec.e &&
          fbv_type.fraction == single_spec.f);
}

smt_astt ir_ieee_convt::saturate(
  smt_astt exact,
  smt_astt rounded,
  const floatbv_type2t &to,
  const expr2tc &rm,
  smt_astt to_pos_inf,
  smt_astt to_neg_inf)
{
  // Overflow, IEEE 754-2019 7.4: the nearest modes round to infinity from
  // max_normal + ulp/2 on, a directed mode only away from zero.
  smt_astt zero = ctx->get_zero_real();
  smt_astt max = get_max_normal_real(to);
  smt_astt neg_max = ctx->mk_sub(zero, max);
  smt_astt inf = ctx->get_double_inf_sentinel();
  const BigInt bias = power(2, to.exponent - 1) - 1;
  smt_astt half_way = ctx->mk_smt_real(
    integer2string(power(2, bias + 1) - power(2, bias - to.fraction - 1)));
  if (
    smt_fp_rounding_utils::is_nearest_rounding_mode(rm) ||
    smt_fp_rounding_utils::is_round_to_away(rm))
  {
    to_pos_inf = ctx->mk_or(to_pos_inf, ctx->mk_le(half_way, exact));
    to_neg_inf =
      ctx->mk_or(to_neg_inf, ctx->mk_le(exact, ctx->mk_sub(zero, half_way)));
  }
  else if (smt_fp_rounding_utils::is_round_to_plus_inf(rm))
    to_pos_inf = ctx->mk_or(to_pos_inf, ctx->mk_lt(max, exact));
  else if (smt_fp_rounding_utils::is_round_to_minus_inf(rm))
    to_neg_inf = ctx->mk_or(to_neg_inf, ctx->mk_lt(exact, neg_max));
  else if (!smt_fp_rounding_utils::is_round_to_zero(rm))
  {
    // A symbolic mode takes an overflow to infinity or to the largest value.
    smt_astt to_inf = ctx->mk_fresh(ctx->mk_bool_sort(), "ra_ovf_inf::");
    to_pos_inf =
      ctx->mk_or(to_pos_inf, ctx->mk_and(to_inf, ctx->mk_lt(max, exact)));
    to_neg_inf =
      ctx->mk_or(to_neg_inf, ctx->mk_and(to_inf, ctx->mk_lt(exact, neg_max)));
  }

  return ctx->mk_ite(
    to_pos_inf,
    inf,
    ctx->mk_ite(
      to_neg_inf,
      ctx->mk_sub(zero, inf),
      ctx->mk_ite(
        ctx->mk_lt(max, exact),
        max,
        ctx->mk_ite(ctx->mk_lt(exact, neg_max), neg_max, rounded))));
}

/// The integer that the float expression `e` was cast from, or nil.
static expr2tc integer_source(const expr2tc &e)
{
  if (is_typecast2t(e) && is_bv_type(to_typecast2t(e).from))
    return to_typecast2t(e).from;
  if (!is_constant_floatbv2t(e))
    return expr2tc();

  const ieee_floatt &value = to_constant_floatbv2t(e).value;
  if (!value.is_finite() || (value.is_zero() && value.get_sign()))
    return expr2tc();
  const BigInt integer = value.to_integer();
  ieee_floatt round_trip(value.spec);
  round_trip.from_integer(integer);
  if (value != round_trip)
    return expr2tc();
  unsigned width = 8;
  while (integer < -BigInt::power2(width - 1) ||
         integer >= BigInt::power2(width - 1))
    width *= 2;
  return constant_int2tc(get_int_type(width), integer);
}

std::optional<std::pair<expr2tc, expr2tc>>
ir_ieee_convt::int_quotient(const expr2tc &expr)
{
  if (!is_typecast2t(expr) || !is_ieee_div2t(to_typecast2t(expr).from))
    return std::nullopt;
  const ieee_div2t &div = to_ieee_div2t(to_typecast2t(expr).from);
  if (
    !is_floatbv_type(expr->type) || !is_floatbv_type(div.type) ||
    !is_single_or_double(to_floatbv_type(expr->type)) ||
    div.rounding_mode != to_typecast2t(expr).rounding_mode)
    return std::nullopt;
  const expr2tc a = integer_source(div.side_1);
  const expr2tc b = integer_source(div.side_2);
  if (is_nil_expr(a) || is_nil_expr(b))
    return std::nullopt;

  // For |a|, |b| <= 2^w, a/b differs from every breakpoint of the target (a
  // value or a midpoint, so f + 2 bits) that it is not equal to by a relative
  // 2^-(w + f + 2) or more. Rounding to `wide` cannot cross or reach it. A
  // Python int past its width is also rounded once; a C int never is past it.
  const floatbv_type2t &wide = to_floatbv_type(div.type);
  const unsigned w = std::max(a->type->get_width(), b->type->get_width());
  if (
    wide.fraction < w + to_floatbv_type(expr->type).fraction + 4 ||
    BigInt::power2(wide.exponent - 1) <= BigInt(w + 1))
    return std::nullopt;
  return std::make_pair(a, b);
}

smt_astt ir_ieee_convt::encode_int_quotient(
  const expr2tc &a,
  const expr2tc &b,
  const typecast2t &cast)
{
  const floatbv_type2t &to = to_floatbv_type(cast.type);
  const expr2tc &rm = cast.rounding_mode;
  smt_astt zero = ctx->get_zero_real();
  smt_astt dividend = ctx->mk_int2real(ctx->convert_ast(a));
  smt_astt divisor = ctx->mk_int2real(ctx->convert_ast(b));
  smt_astt by_zero = ctx->mk_eq(divisor, zero);
  smt_astt exact = ctx->mk_div(dividend, divisor);
  // The operands need not be values of `to`, so they are not passed on.
  smt_astt rounded = round_to_format(exact, ctx->mk_isint(exact), {}, to, rm);

  const BigInt known = is_constant_int2t(b) ? to_constant_int2t(b).value : 0;
  const BigInt scale = known < 0 ? -known : known;
  const unsigned bias = (1u << (to.exponent - 1)) - 1;
  if (is_power_of_two(scale) && scale < BigInt::power2(bias))
  {
    // Scaling by 2^-k commutes with rounding: for |a| >= 1 the quotient is not
    // subnormal. A negation does too, except when rounding up or down.
    smt_astt commutes = ctx->mk_smt_bool(known > 0);
    for (const auto mode :
         {ieee_floatt::ROUND_TO_EVEN,
          ieee_floatt::ROUND_TO_AWAY,
          ieee_floatt::ROUND_TO_ZERO})
      commutes = ctx->mk_or(commutes, ctx->rounding_mode_is(rm, mode));
    smt_astt rounded_a = ctx->convert_ast(typecast2tc(cast.type, a, rm));
    ctx->assert_ast(ctx->mk_implies(
      ctx->mk_and(commutes, is_finite_real(rounded_a, to)),
      ctx->mk_eq(rounded, ctx->mk_div(rounded_a, divisor))));
  }

  smt_astt inf = ctx->get_double_inf_sentinel();
  smt_astt result = ctx->mk_ite(
    by_zero,
    ctx->mk_ite(ctx->mk_lt(dividend, zero), ctx->mk_sub(zero, inf), inf),
    rounded);
  record_rounding(result, exact, ctx->mk_not(by_zero), dividend, divisor, to);
  smt_astt zero_dividend = ctx->mk_eq(dividend, zero);
  store_nan_pred(result, ctx->mk_and(zero_dividend, by_zero));
  // An integer zero is +0.0, so 0 / b is -0.0 for a negative b.
  smt_astt neg_zero = ctx->mk_and(zero_dividend, ctx->mk_lt(divisor, zero));
  store_neg_zero_pred(
    result,
    ctx->mk_and(
      ctx->mk_not(by_zero),
      combine_nan_preds(neg_zero, get_neg_zero_pred(rounded))));
  return result;
}

smt_astt ir_ieee_convt::encode_fp_narrowing(const expr2tc &expr)
{
  const typecast2t &cast = to_typecast2t(expr);
  const floatbv_type2t &to = to_floatbv_type(cast.type);
  const floatbv_type2t &from = to_floatbv_type(cast.from->type);
  const expr2tc &rm = cast.rounding_mode;
  if (
    !ctx->ir_ieee ||
    (to.fraction >= from.fraction && to.exponent >= from.exponent))
    return nullptr;
  if (const auto quotient = int_quotient(expr))
    return encode_int_quotient(quotient->first, quotient->second, cast);

  smt_astt value = ctx->convert_ast(cast.from);
  smt_astt zero = ctx->get_zero_real();
  smt_astt max_int =
    ctx->mk_smt_real(integer2string(power(2, to.fraction + 1)));
  smt_astt small_int = ctx->mk_and(
    ctx->mk_isint(value),
    ctx->mk_and(
      ctx->mk_le(ctx->mk_sub(zero, max_int), value),
      ctx->mk_le(value, max_int)));

  // Long double holds finite values past the sentinel, and its arithmetic does
  // not keep an infinity on the sentinel, so a value there may be either.
  smt_astt inf = ctx->get_double_inf_sentinel();
  smt_astt maybe_inf = ctx->mk_fresh(ctx->mk_bool_sort(), "ra_narrow_inf::");
  smt_astt from_pos_inf = ctx->mk_or(
    ctx->mk_eq(value, inf),
    ctx->mk_and(maybe_inf, is_pos_inf_real(value, from)));
  smt_astt from_neg_inf = ctx->mk_or(
    ctx->mk_eq(value, ctx->mk_sub(zero, inf)),
    ctx->mk_and(maybe_inf, is_neg_inf_real(value, from)));

  if (!is_single_or_double(to))
  {
    smt_astt rounded = ctx->apply_ieee754_semantics(value, to, nullptr, rm);
    smt_astt result = ctx->mk_ite(
      from_pos_inf,
      inf,
      ctx->mk_ite(
        from_neg_inf,
        ctx->mk_sub(zero, inf),
        ctx->mk_ite(small_int, value, rounded)));
    propagate_nan_pred(result, value);
    store_zero_sign(result, value, false);
    return result;
  }

  // A finite value: any real in the rounding enclosure, of the same sign, and
  // the value itself when it is zero or an integer within the significand.
  smt_astt flushed = ctx->mk_subnormal_flush(value, to, rm);
  auto [lo, hi] = apply_enclosure(flushed, flushed, flushed, to, rm);
  smt_astt rounded =
    ctx->mk_fresh(ctx->mk_real_sort(), "ir_ieee::narrowed::", nullptr);
  ctx->assert_ast(ctx->mk_le(lo, rounded));
  ctx->assert_ast(ctx->mk_le(rounded, hi));
  ctx->assert_ast(
    ctx->mk_implies(ctx->mk_lt(zero, flushed), ctx->mk_lt(zero, rounded)));
  ctx->assert_ast(
    ctx->mk_implies(ctx->mk_lt(flushed, zero), ctx->mk_lt(rounded, zero)));
  ctx->assert_ast(ctx->mk_implies(
    ctx->mk_or(ctx->mk_eq(flushed, zero), small_int),
    ctx->mk_eq(rounded, flushed)));

  smt_astt result =
    saturate(value, rounded, to, rm, from_pos_inf, from_neg_inf);

  propagate_nan_pred(result, value);
  smt_astt neg_zero =
    combine_nan_preds(get_neg_zero_pred(value), get_neg_zero_pred(flushed));
  if (neg_zero)
    store_neg_zero_pred(result, neg_zero);
  return result;
}

smt_astt ir_ieee_convt::encode_ieee_add(const expr2tc &expr)
{
  smt_astt side1 = arith_operand(to_ieee_add2t(expr).side_1);
  smt_astt side2 = arith_operand(to_ieee_add2t(expr).side_2);
  smt_astt real_result = ctx->mk_add(side1, side2);
  const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);
  const expr2tc &rounding_mode = to_ieee_add2t(expr).rounding_mode;

  if (ctx->options.get_bool_option("ir-ieee") && is_single_or_double(fbv_type))
  {
    ra_interval_t iv1 = get_interval(side1);
    ra_interval_t iv2 = get_interval(side2);
    smt_astt lo_r = ctx->mk_add(iv1.lo, iv2.lo);
    smt_astt hi_r = ctx->mk_add(iv1.hi, iv2.hi);
    auto bounds =
      apply_enclosure(real_result, lo_r, hi_r, fbv_type, rounding_mode);

    smt_astt pos1 = is_pos_inf_real(side1, fbv_type);
    smt_astt pos2 = is_pos_inf_real(side2, fbv_type);
    smt_astt neg1 = is_neg_inf_real(side1, fbv_type);
    smt_astt neg2 = is_neg_inf_real(side2, fbv_type);
    // +∞ + (−∞) and (−∞) + (+∞) are invalid operations that produce NaN.
    smt_astt invalid_op_nan =
      ctx->mk_or(ctx->mk_and(pos1, neg2), ctx->mk_and(neg1, pos2));
    smt_astt nan_p = combine_nan_preds(
      combine_nan_preds(get_nan_pred(side1), get_nan_pred(side2)),
      invalid_op_nan);
    smt_astt valid = ctx->mk_not(invalid_op_nan);
    smt_astt flushed = round_to_format(
      real_result,
      ctx->mk_and(ctx->mk_isint(side1), ctx->mk_isint(side2)),
      {side1, side2},
      fbv_type,
      rounding_mode,
      ctx->mk_and(valid, ctx->mk_or(pos1, pos2)),
      ctx->mk_and(valid, ctx->mk_or(neg1, neg2)),
      true,
      to_ieee_add2t(expr).side_1 == to_ieee_add2t(expr).side_2);
    auto [lo_w, hi_w] = widen_to_result(bounds.first, bounds.second, flushed);
    record_rounding(flushed, real_result, valid, side1, side2, fbv_type);
    store_interval(flushed, lo_w, hi_w);
    if (nan_p)
      store_nan_pred(flushed, nan_p);
    store_zero_sum_sign(
      flushed,
      real_result,
      is_negative(side1),
      is_negative(side2),
      rounding_mode);
    assert_absorbed_sum(flushed, side1, side2, false, fbv_type, rounding_mode);
    smt_astt operands_ordinary = valid;
    for (smt_astt side : {side1, side2})
      if (smt_astt nan = get_nan_pred(side))
        operands_ordinary = ctx->mk_and(operands_ordinary, ctx->mk_not(nan));
    assert_sum_monotone(
      flushed, real_result, side1, side2, false, fbv_type, operands_ordinary);
    return flushed;
  }
  return ctx->apply_ieee754_semantics(
    real_result, fbv_type, nullptr, rounding_mode);
}

smt_astt ir_ieee_convt::encode_ieee_sub(const expr2tc &expr)
{
  smt_astt side1 = arith_operand(to_ieee_sub2t(expr).side_1);
  smt_astt side2 = arith_operand(to_ieee_sub2t(expr).side_2);
  smt_astt real_result = ctx->mk_sub(side1, side2);
  const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);
  const expr2tc &rounding_mode = to_ieee_sub2t(expr).rounding_mode;

  if (ctx->options.get_bool_option("ir-ieee") && is_single_or_double(fbv_type))
  {
    ra_interval_t iv1 = get_interval(side1);
    ra_interval_t iv2 = get_interval(side2);
    smt_astt lo_r = ctx->mk_sub(iv1.lo, iv2.hi);
    smt_astt hi_r = ctx->mk_sub(iv1.hi, iv2.lo);
    auto bounds =
      apply_enclosure(real_result, lo_r, hi_r, fbv_type, rounding_mode);

    smt_astt pos1 = is_pos_inf_real(side1, fbv_type);
    smt_astt pos2 = is_pos_inf_real(side2, fbv_type);
    smt_astt neg1 = is_neg_inf_real(side1, fbv_type);
    smt_astt neg2 = is_neg_inf_real(side2, fbv_type);
    // +∞ − (+∞) and (−∞) − (−∞) are invalid operations that produce NaN.
    smt_astt invalid_op_nan =
      ctx->mk_or(ctx->mk_and(pos1, pos2), ctx->mk_and(neg1, neg2));
    smt_astt nan_p = combine_nan_preds(
      combine_nan_preds(get_nan_pred(side1), get_nan_pred(side2)),
      invalid_op_nan);
    smt_astt valid = ctx->mk_not(invalid_op_nan);
    smt_astt flushed = round_to_format(
      real_result,
      ctx->mk_and(ctx->mk_isint(side1), ctx->mk_isint(side2)),
      {side1, side2},
      fbv_type,
      rounding_mode,
      ctx->mk_and(valid, ctx->mk_or(pos1, neg2)),
      ctx->mk_and(valid, ctx->mk_or(neg1, pos2)),
      true);
    auto [lo_w, hi_w] = widen_to_result(bounds.first, bounds.second, flushed);
    record_rounding(flushed, real_result, valid, side1, side2, fbv_type);
    store_interval(flushed, lo_w, hi_w);
    if (nan_p)
      store_nan_pred(flushed, nan_p);
    store_zero_sum_sign(
      flushed,
      real_result,
      is_negative(side1),
      ctx->mk_not(is_negative(side2)),
      rounding_mode);
    assert_absorbed_sum(flushed, side1, side2, true, fbv_type, rounding_mode);
    smt_astt operands_ordinary = valid;
    for (smt_astt side : {side1, side2})
      if (smt_astt nan = get_nan_pred(side))
        operands_ordinary = ctx->mk_and(operands_ordinary, ctx->mk_not(nan));
    assert_sum_monotone(
      flushed, real_result, side1, side2, true, fbv_type, operands_ordinary);
    return flushed;
  }
  return ctx->apply_ieee754_semantics(
    real_result, fbv_type, nullptr, rounding_mode);
}

smt_astt ir_ieee_convt::encode_ieee_mul(const expr2tc &expr)
{
  smt_astt side1 = arith_operand(to_ieee_mul2t(expr).side_1);
  smt_astt side2 = arith_operand(to_ieee_mul2t(expr).side_2);
  smt_astt real_result = ctx->mk_mul(side1, side2);
  smt_astt zero = ctx->mk_smt_real("0.0");
  smt_astt operand_is_zero =
    ctx->mk_or(ctx->mk_eq(side1, zero), ctx->mk_eq(side2, zero));
  const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);
  const expr2tc &rounding_mode = to_ieee_mul2t(expr).rounding_mode;

  if (ctx->options.get_bool_option("ir-ieee") && is_single_or_double(fbv_type))
  {
    ra_interval_t iv1 = get_interval(side1);
    ra_interval_t iv2 = get_interval(side2);
    smt_astt p1 = ctx->mk_mul(iv1.lo, iv2.lo);
    smt_astt p2 = ctx->mk_mul(iv1.lo, iv2.hi);
    smt_astt p3 = ctx->mk_mul(iv1.hi, iv2.lo);
    smt_astt p4 = ctx->mk_mul(iv1.hi, iv2.hi);
    smt_astt lo_r = ctx->mk_ite(
      ctx->mk_le(p1, p2),
      ctx->mk_ite(
        ctx->mk_le(p1, p3),
        ctx->mk_ite(ctx->mk_le(p1, p4), p1, p4),
        ctx->mk_ite(ctx->mk_le(p3, p4), p3, p4)),
      ctx->mk_ite(
        ctx->mk_le(p2, p3),
        ctx->mk_ite(ctx->mk_le(p2, p4), p2, p4),
        ctx->mk_ite(ctx->mk_le(p3, p4), p3, p4)));
    smt_astt hi_r = ctx->mk_ite(
      ctx->mk_le(p2, p1),
      ctx->mk_ite(
        ctx->mk_le(p3, p1),
        ctx->mk_ite(ctx->mk_le(p4, p1), p1, p4),
        ctx->mk_ite(ctx->mk_le(p4, p3), p3, p4)),
      ctx->mk_ite(
        ctx->mk_le(p3, p2),
        ctx->mk_ite(ctx->mk_le(p4, p2), p2, p4),
        ctx->mk_ite(ctx->mk_le(p4, p3), p3, p4)));
    auto bounds =
      apply_enclosure(real_result, lo_r, hi_r, fbv_type, rounding_mode);

    // 0 × ±∞ and ±∞ × 0 are invalid operations that produce NaN.
    // When both operands are the same value it can be neither zero nor
    // infinite at once, so the term is unsatisfiable; skipping it also avoids
    // feeding the huge max-normal constant into Z3's nonlinear reasoning.
    smt_astt invalid_op_nan = nullptr;
    if (side1 != side2)
    {
      smt_astt s1_inf = is_inf_real(side1, fbv_type);
      smt_astt s2_inf = is_inf_real(side2, fbv_type);
      smt_astt s1_zero = ctx->mk_eq(side1, zero);
      smt_astt s2_zero = ctx->mk_eq(side2, zero);
      invalid_op_nan =
        ctx->mk_or(ctx->mk_and(s1_zero, s2_inf), ctx->mk_and(s1_inf, s2_zero));
    }
    smt_astt nan_p = combine_nan_preds(
      combine_nan_preds(get_nan_pred(side1), get_nan_pred(side2)),
      invalid_op_nan);
    // An infinite factor times a zero is the invalid case above.
    smt_astt inf_product = ctx->mk_and(
      ctx->mk_or(is_inf_real(side1, fbv_type), is_inf_real(side2, fbv_type)),
      ctx->mk_not(operand_is_zero));
    smt_astt negative = ctx->mk_xor(is_negative(side1), is_negative(side2));
    // An integer product within the significand range is representable even
    // when a factor is not an integer, e.g. 4 * 1.5.
    smt_astt flushed = round_to_format(
      real_result,
      ctx->mk_isint(real_result),
      {side1, side2},
      fbv_type,
      rounding_mode,
      ctx->mk_and(inf_product, ctx->mk_not(negative)),
      ctx->mk_and(inf_product, negative),
      false,
      is_pow2_constant(to_ieee_mul2t(expr).side_1) ||
        is_pow2_constant(to_ieee_mul2t(expr).side_2));
    auto [lo_w, hi_w] = widen_to_result(bounds.first, bounds.second, flushed);
    record_rounding(
      flushed, real_result, ctx->mk_smt_bool(true), side1, side2, fbv_type);
    store_interval(flushed, lo_w, hi_w);
    if (nan_p)
      store_nan_pred(flushed, nan_p);
    // IEEE 754 6.3: an exact zero product is negative iff exactly one operand
    // is, -0.0 included.
    smt_astt neg_zero = ctx->mk_and(operand_is_zero, negative);
    if (smt_astt flushed_neg = get_neg_zero_pred(flushed))
      neg_zero = ctx->mk_or(neg_zero, flushed_neg);
    store_neg_zero_pred(flushed, neg_zero);
    return flushed;
  }
  return ctx->apply_ieee754_semantics(
    real_result, fbv_type, operand_is_zero, rounding_mode);
}

smt_astt ir_ieee_convt::encode_ieee_div(const expr2tc &expr)
{
  smt_astt side1 = arith_operand(to_ieee_div2t(expr).side_1);
  smt_astt side2 = arith_operand(to_ieee_div2t(expr).side_2);
  smt_astt zero = ctx->get_zero_real();
  smt_astt div_by_zero = ctx->mk_eq(side2, zero);
  const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);
  const auto single_spec = ieee_float_spect::single_precision();
  const auto double_spec = ieee_float_spect::double_precision();
  const bool is_single =
    fbv_type.exponent == single_spec.e && fbv_type.fraction == single_spec.f;
  const bool is_double =
    fbv_type.exponent == double_spec.e && fbv_type.fraction == double_spec.f;

  if (!is_single && !is_double)
  {
    smt_astt real_result = ctx->mk_div(side1, side2);
    return ctx->apply_ieee754_semantics(
      real_result, fbv_type, nullptr, to_ieee_div2t(expr).rounding_mode);
  }

  smt_astt sentinel = ctx->get_double_inf_sentinel();
  // IEEE 754: the sign of x / +-0 is sign(x) XOR sign of the zero divisor.
  // side2 is a bare real zero here (div_by_zero requires side2 == zero),
  // which cannot carry its own sign, so the divisor's sign is recovered
  // from its tracked negative-zero predicate (set when side2 is the
  // result of flushing a negative subnormal-range value, or is itself a
  // literal -0.0 constant); absent that predicate, side2 is treated as
  // ordinary +0.0, matching prior behaviour.
  smt_astt side1_neg = ctx->mk_lt(side1, zero);
  smt_astt side2_neg_zero = get_neg_zero_pred(side2);
  smt_astt result_neg =
    side2_neg_zero ? ctx->mk_xor(side1_neg, side2_neg_zero) : side1_neg;
  smt_astt inf_result =
    ctx->mk_ite(result_neg, ctx->mk_sub(zero, sentinel), sentinel);
  smt_astt real_result = ctx->mk_div(side1, side2);
  const expr2tc &rounding_mode = to_ieee_div2t(expr).rounding_mode;

  if (ctx->options.get_bool_option("ir-ieee"))
  {
    ra_interval_t iv1 = get_interval(side1);
    ra_interval_t iv2 = get_interval(side2);

    smt_astt denom_admissible =
      ctx->mk_or(ctx->mk_lt(zero, iv2.lo), ctx->mk_lt(iv2.hi, zero));

    smt_astt q1 = ctx->mk_div(iv1.lo, iv2.lo);
    smt_astt q2 = ctx->mk_div(iv1.lo, iv2.hi);
    smt_astt q3 = ctx->mk_div(iv1.hi, iv2.lo);
    smt_astt q4 = ctx->mk_div(iv1.hi, iv2.hi);
    smt_astt lo_r_full = ctx->mk_ite(
      ctx->mk_le(q1, q2),
      ctx->mk_ite(
        ctx->mk_le(q1, q3),
        ctx->mk_ite(ctx->mk_le(q1, q4), q1, q4),
        ctx->mk_ite(ctx->mk_le(q3, q4), q3, q4)),
      ctx->mk_ite(
        ctx->mk_le(q2, q3),
        ctx->mk_ite(ctx->mk_le(q2, q4), q2, q4),
        ctx->mk_ite(ctx->mk_le(q3, q4), q3, q4)));
    smt_astt hi_r_full = ctx->mk_ite(
      ctx->mk_le(q2, q1),
      ctx->mk_ite(
        ctx->mk_le(q3, q1),
        ctx->mk_ite(ctx->mk_le(q4, q1), q1, q4),
        ctx->mk_ite(ctx->mk_le(q4, q3), q3, q4)),
      ctx->mk_ite(
        ctx->mk_le(q3, q2),
        ctx->mk_ite(ctx->mk_le(q4, q2), q2, q4),
        ctx->mk_ite(ctx->mk_le(q4, q3), q3, q4)));

    smt_astt d_lo = ctx->mk_div(iv1.lo, side2);
    smt_astt d_hi = ctx->mk_div(iv1.hi, side2);
    smt_astt lo_r_point = ctx->mk_ite(ctx->mk_le(d_lo, d_hi), d_lo, d_hi);
    smt_astt hi_r_point = ctx->mk_ite(ctx->mk_le(d_hi, d_lo), d_lo, d_hi);

    smt_astt lo_r = ctx->mk_ite(denom_admissible, lo_r_full, lo_r_point);
    smt_astt hi_r = ctx->mk_ite(denom_admissible, hi_r_full, hi_r_point);

    auto bounds =
      apply_enclosure(real_result, lo_r, hi_r, fbv_type, rounding_mode);
    // ±∞ / finite is infinite and finite / ±∞ is zero, signed as a quotient.
    smt_astt inf1 = is_inf_real(side1, fbv_type);
    smt_astt inf2 = is_inf_real(side2, fbv_type);
    smt_astt negative = ctx->mk_xor(is_negative(side1), is_negative(side2));
    smt_astt inf_quotient = ctx->mk_and(inf1, ctx->mk_not(inf2));
    smt_astt zero_quotient = ctx->mk_and(inf2, ctx->mk_not(inf1));
    // An integer quotient within the significand range is representable,
    // e.g. x / x or 6.0 / 3.0 for a symbolic x.
    smt_astt flushed = round_to_format(
      real_result,
      ctx->mk_isint(real_result),
      {side1, side2},
      fbv_type,
      rounding_mode,
      ctx->mk_and(inf_quotient, ctx->mk_not(negative)),
      ctx->mk_and(inf_quotient, negative),
      false,
      is_pow2_constant(to_ieee_div2t(expr).side_2));
    smt_astt a = ctx->mk_ite(
      div_by_zero, inf_result, ctx->mk_ite(zero_quotient, zero, flushed));
    record_rounding(
      a, real_result, ctx->mk_not(div_by_zero), side1, side2, fbv_type);
    // When div_by_zero fires (denominator flushed to zero), the result is
    // ±sentinel (infinity).  Widen to [−sentinel, sentinel] in that branch.
    auto [lo_w, hi_w] = widen_to_result(bounds.first, bounds.second, a);
    smt_astt lo_a = ctx->mk_ite(div_by_zero, ctx->mk_sub(zero, sentinel), lo_w);
    smt_astt hi_a = ctx->mk_ite(div_by_zero, sentinel, hi_w);
    store_interval(a, lo_a, hi_a);
    smt_astt zero_div_zero_nan =
      ctx->mk_and(ctx->mk_eq(side1, zero), div_by_zero);
    // ±∞ / ±∞ is an invalid operation that produces NaN.
    smt_astt inf_div_inf_nan = ctx->mk_and(inf1, inf2);
    store_nan_pred(
      a,
      combine_nan_preds(
        combine_nan_preds(get_nan_pred(side1), get_nan_pred(side2)),
        combine_nan_preds(zero_div_zero_nan, inf_div_inf_nan)));
    // `a` is a further ite over `flushed`, not `flushed` itself.
    propagate_neg_zero_through_ite(
      a,
      flushed,
      ctx->mk_and(ctx->mk_not(div_by_zero), ctx->mk_not(zero_quotient)));
    // IEEE 754-2019 6.3: a quotient is negative iff exactly one operand is.
    smt_astt exact_zero = ctx->mk_or(zero_quotient, ctx->mk_eq(side1, zero));
    smt_astt signed_zero =
      ctx->mk_and(ctx->mk_and(ctx->mk_not(div_by_zero), exact_zero), negative);
    store_neg_zero_pred(
      a, combine_nan_preds(get_neg_zero_pred(a), signed_zero));
    return a;
  }

  smt_astt ieee_result =
    ctx->apply_ieee754_semantics(real_result, fbv_type, nullptr, rounding_mode);
  smt_astt result = ctx->mk_ite(div_by_zero, inf_result, ieee_result);
  // `result` is a further ite over `ieee_result`, not `ieee_result` itself.
  propagate_neg_zero_through_ite(result, ieee_result, ctx->mk_not(div_by_zero));
  return result;
}

smt_astt ir_ieee_convt::encode_ieee_fma(const expr2tc &expr)
{
  smt_astt val1 = arith_operand(to_ieee_fma2t(expr).value_1);
  smt_astt val2 = arith_operand(to_ieee_fma2t(expr).value_2);
  smt_astt val3 = arith_operand(to_ieee_fma2t(expr).value_3);
  smt_astt intermediate = ctx->mk_mul(val1, val2);
  smt_astt real_result = ctx->mk_add(intermediate, val3);
  const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);
  const expr2tc &rounding_mode = to_ieee_fma2t(expr).rounding_mode;

  if (ctx->options.get_bool_option("ir-ieee") && is_single_or_double(fbv_type))
  {
    ra_interval_t iv1 = get_interval(val1);
    ra_interval_t iv2 = get_interval(val2);
    ra_interval_t iv3 = get_interval(val3);

    // Multiplication hull: min/max over the four endpoint products of x and y.
    smt_astt p1 = ctx->mk_mul(iv1.lo, iv2.lo);
    smt_astt p2 = ctx->mk_mul(iv1.lo, iv2.hi);
    smt_astt p3 = ctx->mk_mul(iv1.hi, iv2.lo);
    smt_astt p4 = ctx->mk_mul(iv1.hi, iv2.hi);
    smt_astt mul_lo = ctx->mk_ite(
      ctx->mk_le(p1, p2),
      ctx->mk_ite(
        ctx->mk_le(p1, p3),
        ctx->mk_ite(ctx->mk_le(p1, p4), p1, p4),
        ctx->mk_ite(ctx->mk_le(p3, p4), p3, p4)),
      ctx->mk_ite(
        ctx->mk_le(p2, p3),
        ctx->mk_ite(ctx->mk_le(p2, p4), p2, p4),
        ctx->mk_ite(ctx->mk_le(p3, p4), p3, p4)));
    smt_astt mul_hi = ctx->mk_ite(
      ctx->mk_le(p2, p1),
      ctx->mk_ite(
        ctx->mk_le(p3, p1),
        ctx->mk_ite(ctx->mk_le(p4, p1), p1, p4),
        ctx->mk_ite(ctx->mk_le(p4, p3), p3, p4)),
      ctx->mk_ite(
        ctx->mk_le(p3, p2),
        ctx->mk_ite(ctx->mk_le(p4, p2), p2, p4),
        ctx->mk_ite(ctx->mk_le(p4, p3), p3, p4)));

    // Fused add: extend the multiplication hull by the z interval.
    // r = x*y + z is a single rounding, so the enclosure is applied once.
    smt_astt lo_r = ctx->mk_add(mul_lo, iv3.lo);
    smt_astt hi_r = ctx->mk_add(mul_hi, iv3.hi);

    auto bounds =
      apply_enclosure(real_result, lo_r, hi_r, fbv_type, rounding_mode);

    // 0 × ±∞ in the multiply sub-step is an invalid operation.
    smt_astt zero = ctx->get_zero_real();
    smt_astt mul_nan = ctx->mk_or(
      ctx->mk_and(ctx->mk_eq(val1, zero), is_inf_real(val2, fbv_type)),
      ctx->mk_and(is_inf_real(val1, fbv_type), ctx->mk_eq(val2, zero)));

    // An infinite product combined with an opposite-signed infinite addend is
    // an invalid operation.  In IEEE 754 FMA the intermediate product is
    // computed at infinite precision, so it is infinite only when a factor is
    // infinite — a pair of large finite values whose product merely overflows
    // is NOT an invalid operation.  We therefore check factor infiniteness
    // rather than the magnitude of the intermediate product.
    smt_astt v1_pos = ctx->mk_gt(val1, zero);
    smt_astt v1_neg = ctx->mk_lt(val1, zero);
    smt_astt v2_pos = ctx->mk_gt(val2, zero);
    smt_astt v2_neg = ctx->mk_lt(val2, zero);
    smt_astt same_sign =
      ctx->mk_or(ctx->mk_and(v1_pos, v2_pos), ctx->mk_and(v1_neg, v2_neg));
    smt_astt opp_sign =
      ctx->mk_or(ctx->mk_and(v1_pos, v2_neg), ctx->mk_and(v1_neg, v2_pos));
    smt_astt either_factor_inf =
      ctx->mk_or(is_inf_real(val1, fbv_type), is_inf_real(val2, fbv_type));
    smt_astt add_nan = ctx->mk_and(
      either_factor_inf,
      ctx->mk_or(
        ctx->mk_and(same_sign, is_neg_inf_real(val3, fbv_type)),
        ctx->mk_and(opp_sign, is_pos_inf_real(val3, fbv_type))));

    smt_astt nan_p = combine_nan_preds(
      combine_nan_preds(get_nan_pred(val1), get_nan_pred(val2)),
      combine_nan_preds(
        get_nan_pred(val3), combine_nan_preds(mul_nan, add_nan)));
    smt_astt valid = ctx->mk_not(ctx->mk_or(mul_nan, add_nan));
    smt_astt flushed = round_to_format(
      real_result,
      ctx->mk_and(
        ctx->mk_isint(val1),
        ctx->mk_and(ctx->mk_isint(val2), ctx->mk_isint(val3))),
      {val1, val2, val3},
      fbv_type,
      rounding_mode,
      ctx->mk_and(
        valid,
        ctx->mk_or(
          ctx->mk_and(either_factor_inf, same_sign),
          is_pos_inf_real(val3, fbv_type))),
      ctx->mk_and(
        valid,
        ctx->mk_or(
          ctx->mk_and(either_factor_inf, opp_sign),
          is_neg_inf_real(val3, fbv_type))));
    auto [lo_w, hi_w] = widen_to_result(bounds.first, bounds.second, flushed);
    store_interval(flushed, lo_w, hi_w);
    if (nan_p)
      store_nan_pred(flushed, nan_p);
    store_zero_sum_sign(
      flushed,
      real_result,
      ctx->mk_xor(is_negative(val1), is_negative(val2)),
      is_negative(val3),
      rounding_mode);
    return flushed;
  }

  return ctx->apply_ieee754_semantics(
    real_result, fbv_type, nullptr, rounding_mode);
}

smt_astt ir_ieee_convt::encode_ieee_rem(const expr2tc &expr)
{
  smt_astt x = arith_operand(to_ieee_rem2t(expr).side_1);
  smt_astt y = arith_operand(to_ieee_rem2t(expr).side_2);
  smt_astt zero = ctx->get_zero_real();
  const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);

  /* IEEE 754 remainder: r = x - n*y with n the integer nearest x/y, even on
   * ties. r is exact for every representable pair, so nothing is rounded,
   * flushed or enclosed; instead of computing rne(x/y), r is pinned through
   * a fresh integer n.
   *
   * All constraints are gated on the operands being finite with y nonzero:
   * the remaining cases are either metadata (NaN) or passthrough (infinite
   * y), and an ungated magnitude bound would wrongly constrain x to zero
   * when y == 0. */
  smt_astt n_int = ctx->mk_fresh(ctx->mk_int_sort(), "ieee_rem_n::", nullptr);
  smt_astt k_int = ctx->mk_fresh(ctx->mk_int_sort(), "ieee_rem_k::", nullptr);
  smt_astt n = ctx->mk_int2real(n_int);
  smt_astt r = ctx->mk_sub(x, ctx->mk_mul(n, y));

  smt_astt x_inf =
    ctx->mk_or(is_pos_inf_real(x, fbv_type), is_neg_inf_real(x, fbv_type));
  smt_astt y_inf =
    ctx->mk_or(is_pos_inf_real(y, fbv_type), is_neg_inf_real(y, fbv_type));
  smt_astt y_zero = ctx->mk_eq(y, zero);
  smt_astt defined = ctx->mk_and(
    ctx->mk_not(x_inf), ctx->mk_and(ctx->mk_not(y_inf), ctx->mk_not(y_zero)));

  smt_astt abs_r = ctx->mk_ite(ctx->mk_lt(r, zero), ctx->mk_sub(zero, r), r);
  smt_astt abs_y = ctx->mk_ite(ctx->mk_lt(y, zero), ctx->mk_sub(zero, y), y);
  smt_astt two_abs_r = ctx->mk_add(abs_r, abs_r);

  /* |r| <= |y| / 2, written 2|r| <= |y| to stay constant-free. */
  ctx->assert_ast(
    ctx->mk_or(ctx->mk_not(defined), ctx->mk_le(two_abs_r, abs_y)));

  /* A tie (2|r| == |y|) must round n to even: force n = k + k there. k is
   * otherwise unconstrained, so non-tie models are unaffected. */
  smt_astt tie = ctx->mk_eq(two_abs_r, abs_y);
  ctx->assert_ast(ctx->mk_or(
    ctx->mk_not(ctx->mk_and(defined, tie)),
    ctx->mk_eq(n_int, ctx->mk_add(k_int, k_int))));

  /* Infinite y with finite x passes x through untouched. */
  smt_astt result = ctx->mk_ite(ctx->mk_and(y_inf, ctx->mk_not(x_inf)), x, r);

  /* NaN whenever an operand is NaN, x is infinite, or y is zero. */
  smt_astt invalid = ctx->mk_or(x_inf, y_zero);
  smt_astt nan_p = combine_nan_preds(
    combine_nan_preds(get_nan_pred(x), get_nan_pred(y)), invalid);
  if (nan_p)
    store_nan_pred(result, nan_p);
  // IEEE 754-2019 5.3.1: a zero remainder has the sign of x.
  store_zero_sign(result, x, false);
  return result;
}
