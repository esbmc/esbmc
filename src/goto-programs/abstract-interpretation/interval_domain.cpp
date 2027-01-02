/// \file
/// Interval Domain
// TODO: Ternary operators, lessthan into lessthanequal for integers
#include <algorithm>
#include <goto-programs/abstract-interpretation/interval_domain.h>
#include <goto-programs/abstract-interpretation/bitwise_bounds.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_typecast.h>
#include <util/irep/std_expr.h>
#include <util/base/prefix.h>
#include <optional>
#include <string_view>
#include <unordered_set>
#ifdef ENABLE_GOTO_CONTRACTOR
#  include <goto-programs/goto_contractor.h>
#endif
// Let's start with all templates specializations.

template <size_t Index, class Interval>
Interval interval_domaint::get_interval_from_variant(const symbol2t &sym) const
{
  const auto &it = intervals->find(sym.thename);
  // TODO: mix floats/integer
  if (it != intervals->end() && it->second.index() == Index)
  {
    return *std::get<Index>(it->second);
  }
  return Interval(sym.type);
}

template <>
interval_domaint::integer_intervalt
interval_domaint::get_interval_from_symbol(const symbol2t &sym) const
{
  return get_interval_from_variant<0, interval_domaint::integer_intervalt>(sym);
}

template <>
interval_domaint::real_intervalt
interval_domaint::get_interval_from_symbol(const symbol2t &sym) const
{
  return get_interval_from_variant<1, interval_domaint::real_intervalt>(sym);
}

template <>
wrapped_interval
interval_domaint::get_interval_from_symbol(const symbol2t &sym) const
{
  return get_interval_from_variant<2, wrapped_interval>(sym);
}

template <size_t Index, class Interval>
void interval_domaint::update_symbol_from_variant(
  const symbol2t &sym,
  const Interval &value)
{
  const auto &it = intervals->find(sym.thename);
  const bool is_new_value_top = value.is_top();

  // Are we actually changing it?
  if (
    (it == intervals->end() && is_new_value_top) ||
    (it != intervals->end() && *std::get<Index>(it->second) == value))
    return;

  copy_if_needed();
  if (is_new_value_top)
  {
    intervals->erase(sym.thename);
    return;
  }

  (*intervals)[sym.thename] = std::make_shared<Interval>(value);
}

template <>
void interval_domaint::update_symbol_interval(
  const symbol2t &sym,
  const interval_domaint::integer_intervalt &value)
{
  update_symbol_from_variant<0, interval_domaint::integer_intervalt>(
    sym, value);
}

template <>
void interval_domaint::update_symbol_interval(
  const symbol2t &sym,
  const interval_domaint::real_intervalt &value)
{
  update_symbol_from_variant<1, interval_domaint::real_intervalt>(sym, value);
}

template <>
void interval_domaint::update_symbol_interval(
  const symbol2t &sym,
  const wrapped_interval &value)
{
  update_symbol_from_variant<2, wrapped_interval>(sym, value);
}

template <class Interval>
void interval_domaint::apply_assume_symbol_truth(
  const symbol2t &sym,
  bool is_false)
{
  Interval interval = get_interval_from_symbol<Interval>(sym);
  // [0,0]
  if (is_false)
  {
    interval.set_upper(0);
    interval.set_lower(0);
  }

  // [1, infinity]
  else if (is_unsignedbv_type(sym.type))
    interval.make_ge_than(1);
  else if (is_signedbv_type(sym.type))
  {
    if (interval.lower && interval.get_lower() == 0)
      interval.make_ge_than(1);
    else if (interval.upper && interval.get_upper() == 0)
      interval.make_le_than(-1);
  }
  else if (is_bool_type(sym.type))
  {
    interval.make_ge_than(1);
    interval.make_le_than(1);
  }

  update_symbol_interval(sym, interval);
}

template <>
interval_domaint::integer_intervalt
interval_domaint::get_interval_from_const(const expr2tc &e) const
{
  interval_domaint::integer_intervalt result; // (-infinity, infinity)
  if (!is_constant_int2t(e))
    return result;
  auto value = to_constant_int2t(e).value;
  result.make_le_than(value);
  result.make_ge_than(value);
  return result;
}

template <>
interval_domaint::real_intervalt
interval_domaint::get_interval_from_const(const expr2tc &e) const
{
  interval_domaint::real_intervalt result; // (-infinity, infinity)
  if (!is_constant_floatbv2t(e))
    return result;

  auto real_value = to_constant_floatbv2t(e).value;

  // Zero is exactly representable as a double (#1037 was fixed in PR #1038);
  // the tightest sound interval for a zero constant is [0, 0].
  if (real_value.is_zero())
  {
    const double zero = real_value.to_double(); // exactly 0.0
    result.make_le_than(zero);
    result.make_ge_than(zero);
    return result;
  }

  // We can only derive a finite real interval from a normal, double-precision
  // constant. NaN/infinity, subnormals, or non-double specs stay at top.
  if (!real_value.is_normal())
    return result;

  auto value1 = to_constant_floatbv2t(e).value;
  auto value2 = to_constant_floatbv2t(e).value;
  value1.increment(true);
  value2.decrement(true);

  if (
    value1.is_NaN() || value1.is_infinity() || value2.is_NaN() ||
    value2.is_infinity())
  {
    assert(result.is_top() && !result.is_bottom());
    return result;
  }

  // [value2, value1]
  // a <= value1
  if (value1.is_double())
    result.make_le_than(value1.to_double());
  else
    log_debug(
      "interval", "Failed to convert value1: {}", value1.to_string_decimal(10));

  // a >= value2
  if (value2.is_double())
    result.make_ge_than(value2.to_double());
  else
    log_debug(
      "interval", "Failed to convert value2: {}", value2.to_string_decimal(10));

  assert(!result.is_bottom());
  return result;
}

template <>
wrapped_interval
interval_domaint::get_interval_from_const(const expr2tc &e) const
{
  wrapped_interval result(e->type); // [0, 2^(length(e->type)) - 1]
  if (!is_constant_int2t(e))
    return result;
  auto value = to_constant_int2t(e).value;
  result.set_lower(value);
  result.set_upper(value);
  assert(!result.is_bottom());
  return result;
}

template <>
interval_domaint::integer_intervalt interval_domaint::generate_modular_interval<
  interval_domaint::integer_intervalt>(const type2tc &t) const
{
  interval_domaint::integer_intervalt result;
  if (is_unsignedbv_type(t))
  {
    result.make_le_than(BigInt::power2m1(t->get_width()));
    result.make_ge_than(0);
  }
  else if (is_signedbv_type(t))
  {
    BigInt b = BigInt::power2(t->get_width() - 1);
    result.make_ge_than(-b);
    result.make_le_than(b - 1);
  }
  else
  {
    log_error("[interval] something bad happened");
    t->dump();
    abort();
  }
  return result;
}

template <>
interval_domaint::real_intervalt
interval_domaint::generate_modular_interval<interval_domaint::real_intervalt>(
  const type2tc &) const
{
  // TODO: Support this
  interval_domaint::real_intervalt t;
  assert(t.is_top() && !t.is_bottom());
  return t;
}

template <>
wrapped_interval interval_domaint::generate_modular_interval<wrapped_interval>(
  const type2tc &t) const
{
  // Wrapped intervals are modular by definition
  return wrapped_interval(t);
}

template <class Interval>
Interval
interval_domaint::wrap_to_type(const Interval &i, const type2tc &) const
{
  return i;
}

template <>
interval_domaint::integer_intervalt interval_domaint::wrap_to_type(
  const integer_intervalt &i,
  const type2tc &t) const
{
  if (!is_bv_type(t) || !i.lower || !i.upper)
    return integer_intervalt();

  // Shift both bounds by the multiple of 2^width that brings the lower bound
  // into range; if the upper bound then leaves it, the image is not an
  // interval.
  const BigInt lower = binary2integer(
    integer2binary(i.get_lower(), t->get_width()), is_signedbv_type(t));
  const BigInt upper = i.get_upper() + (lower - i.get_lower());
  if (!generate_modular_interval<integer_intervalt>(t).contains(upper))
    return integer_intervalt();

  integer_intervalt result;
  result.set_lower(lower);
  result.set_upper(upper);
  return result;
}

template <class T>
void interval_domaint::apply_assignment(
  const expr2tc &lhs,
  const expr2tc &rhs,
  bool recursive)
{
  assert(is_symbol2t(lhs));
  const symbol2t &sym = to_symbol2t(lhs);

  // a = b
  auto b = get_interval<T>(rhs);
  if (enable_modular_intervals)
  {
    auto a = generate_modular_interval<T>(sym.type);
    b.intersect_with(a);
  }

  if (recursive)
  {
    auto previous = get_interval_from_symbol<T>(sym);
    b.join(previous);
  }

  // TODO: add classic algorithm
  update_symbol_interval(sym, b);
}

template <class T>
T interval_domaint::extrapolate_intervals(const T &before, const T &after) const
{
  T result; // Full extrapolation
  bool lower_decreased = !after.lower || (before.lower && after.lower &&
                                          *after.lower < *before.lower);
  bool upper_increased = !after.upper || (before.upper && after.upper &&
                                          *after.upper > *before.upper);

  if ((lower_decreased || upper_increased) && !widening_under_approximate_bound)
    return result;

  // Set lower bound: if we didn't decrease then just update the interval
  if (!lower_decreased)
    result.lower = before.lower;

  // Set upper bound:
  if (!upper_increased)
    result.upper = before.upper;
  return result;
}

template <>
wrapped_interval interval_domaint::extrapolate_intervals(
  const wrapped_interval &before,
  const wrapped_interval &after) const
{
  return wrapped_interval::extrapolate_to(before, after);
}

template <class Interval>
Interval interval_domaint::get_top_interval_from_expr(const expr2tc &) const
{
  Interval result;
  return result;
}

template <>
wrapped_interval
interval_domaint::get_top_interval_from_expr(const expr2tc &e) const
{
  wrapped_interval result(e->type);
  return result;
}

interval_domaint::integer_intervalt interval_domaint::cast_integer_interval(
  const integer_intervalt &from,
  const typecast2t &cast) const
{
  if (is_bv_type(cast.from))
    return wrap_to_type(wrap_to_type(from, cast.from->type), cast.type);

  integer_intervalt truth_values;
  truth_values.set_lower(0);
  truth_values.set_upper(1);
  return is_bool_type(cast.from) && from.is_subseteq(truth_values)
           ? wrap_to_type(from, cast.type)
           : integer_intervalt();
}

template <class T>
T interval_domaint::get_interval_from_typecast(const typecast2t &cast, T result)
  const
{
  // Special case: boolean
  if (is_bool_type(cast.type))
  {
    tvt truth = eval_boolean_expression(cast.from, *this);
    result.set_lower(0);
    result.set_upper(1);

    if (truth.is_true())
      result.set_lower(1);

    if (truth.is_false())
      result.set_upper(0);

    return result;
  }
  if (!T::is_representable(cast.from->type))
    return result;
  if constexpr (std::is_same_v<T, integer_intervalt>)
    return cast_integer_interval(get_interval<T>(cast.from), cast);
  return T::cast(get_interval<T>(cast.from), cast.type);
}

template <class T>
T interval_domaint::get_interval(const expr2tc &e) const
{
  T result = get_top_interval_from_expr<T>(e);

  // TODO: I probably can refactor these in a better way
  switch (e->expr_id)
  {
  case expr2t::constant_bool_id:
    result.set_lower(to_constant_bool2t(e).is_true());
    result.set_upper(to_constant_bool2t(e).is_true());
    break;

  case expr2t::constant_int_id:
  case expr2t::constant_fixedbv_id:
  case expr2t::constant_floatbv_id:
    result = get_interval_from_const<T>(e);
    break;

  case expr2t::symbol_id:
    result = get_interval_from_symbol<T>(to_symbol2t(e));
    break;

  case expr2t::neg_id:
    result = wrap_to_type(-get_interval<T>(to_neg2t(e).value), e->type);
    break;

  case expr2t::not_id:
    result = T::invert_bool(get_interval<T>(to_not2t(e).value));
    break;

  case expr2t::or_id:
  case expr2t::and_id:
  case expr2t::xor_id:
  case expr2t::implies_id:
  {
    tvt lhs = eval_boolean_expression(*e->get_sub_expr(0), *this);
    tvt rhs = eval_boolean_expression(*e->get_sub_expr(1), *this);

    if (is_and2t(e))
    {
      // If any side is false, (and => false)
      if ((lhs.is_false() || rhs.is_false()))
      {
        result.set_lower(0);
        result.set_upper(0);
        break;
      }

      // Both sides are true, then true
      if (lhs.is_true() && rhs.is_true())
      {
        result.set_lower(1);
        result.set_upper(1);
        break;
      }
    }

    else if (is_or2t(e))
    {
      if (lhs.is_true() || rhs.is_true())
      {
        result.set_lower(1);
        result.set_upper(1);
        break;
      }

      // Both sides are false, then false
      if (lhs.is_false() && rhs.is_false())
      {
        result.set_lower(0);
        result.set_upper(0);
        break;
      }
    }

    else if (is_xor2t(e))
    {
      if (lhs.is_unknown() || rhs.is_unknown())
      {
        result.set_lower(0);
        result.set_upper(1);
      }
      else if (lhs == rhs)
      {
        result.set_lower(0);
        result.set_upper(0);
      }
      else
      {
        result.set_lower(1);
        result.set_upper(1);
      }

      break;
    }

    else if (is_implies2t(e))
    {
      // A --> B <=== > ¬A or B
      if (lhs.is_true() && rhs.is_false())
      {
        result.set_lower(0);
        result.set_upper(0);
      }
      else if (lhs.is_false() || rhs.is_true())
      {
        result.set_lower(1);
        result.set_upper(1);
      }
      else
      {
        result.set_lower(0);
        result.set_upper(1);
      }
      break;
    }

    log_debug("interval", "Could not simplify: {}", *e);
    break;
  }

  case expr2t::if_id:
  {
    auto cond = get_interval<T>(to_if2t(e).cond);
    auto lhs = get_interval<T>(to_if2t(e).true_value);
    auto rhs = get_interval<T>(to_if2t(e).false_value);
    result = T::ternary_if(cond, lhs, rhs);
    break;
  }

  case expr2t::typecast_id:
    result = get_interval_from_typecast<T>(to_typecast2t(e), result);
    break;

  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  case expr2t::div_id:
  case expr2t::modulus_id:
    if (enable_interval_arithmetic)
    {
      const T lhs = get_interval<T>(*e->get_sub_expr(0));
      const T rhs = get_interval<T>(*e->get_sub_expr(1));
      if (is_add2t(e))
        result = lhs + rhs;

      else if (is_sub2t(e))
        result = lhs - rhs;

      else if (is_mul2t(e))
        result = lhs * rhs;

      else if (is_div2t(e))
        result = lhs / rhs;

      else if (is_modulus2t(e))
        result = lhs % rhs;

      result = wrap_to_type(result, e->type);
    }
    break;

  case expr2t::shl_id:
  case expr2t::ashr_id:
  case expr2t::lshr_id:
  case expr2t::bitor_id:
  case expr2t::bitand_id:
  case expr2t::bitxor_id:
    if (enable_interval_bitwise_arithmetic)
    {
      const expr2tc &s1 = *e->get_sub_expr(0);
      const expr2tc &s2 = *e->get_sub_expr(1);
      auto lhs = get_interval<T>(s1);
      auto rhs = get_interval<T>(s2);
      lhs.type = s1->type;
      rhs.type = s2->type;
      if (is_shl2t(e))
        result = wrap_to_type(T::left_shift(lhs, rhs), e->type);

      else if (is_ashr2t(e))
        result = T::arithmetic_right_shift(lhs, rhs);

      else if (is_lshr2t(e))
        result = T::logical_right_shift(lhs, rhs);

      else if (is_bitor2t(e))
        result = lhs | rhs;

      else if (is_bitand2t(e))
        result = lhs & rhs;
      else if (is_bitxor2t(e))
        result = lhs ^ rhs;
    }
    break;

  case expr2t::bitnot_id:
    if (enable_interval_bitwise_arithmetic)
      result = T::bitnot(get_interval<T>(to_bitnot2t(e).value));
    break;

  case expr2t::lessthan_id:
  case expr2t::lessthanequal_id:
  case expr2t::greaterthan_id:
  case expr2t::greaterthanequal_id:
  case expr2t::equality_id:
  case expr2t::notequal_id:
  {
    const expr2tc &lhs = *e->get_sub_expr(0);
    const expr2tc &rhs = *e->get_sub_expr(1);
    if (!T::is_representable(lhs->type) || !T::is_representable(rhs->type))
      break;

    auto lhs_i = get_interval<T>(lhs);
    auto rhs_i = get_interval<T>(rhs);

    if (is_equality2t(e))
      result = T::equality(lhs_i, rhs_i);

    else if (is_notequal2t(e))
      result = T::not_equal(lhs_i, rhs_i);

    else if (is_lessthan2t(e))
      result = T::less_than(lhs_i, rhs_i);

    else if (is_greaterthan2t(e))
      result = T::greater_than(lhs_i, rhs_i);

    else if (is_lessthanequal2t(e))
      result = T::less_than_equal(lhs_i, rhs_i);

    else if (is_greaterthanequal2t(e))
      result = T::greater_than_equal(lhs_i, rhs_i);

    break;
  }

  case expr2t::sideeffect_id:
    // This is probably a nondet
    log_debug("interval", "returning top for side effect {}", *e);
    break;

  default:
    log_debug("interval", "Couldn't compute interval for expr: {}", *e);
    break;
  }

  return result;
}

template <class Interval>
void interval_domaint::apply_assume_less(const expr2tc &a, const expr2tc &b)
{
  // 1. Apply contractor algorithms
  // 2. Update refs
  Interval lhs = get_interval<Interval>(a);
  Interval rhs = get_interval<Interval>(b);

  // TODO: Add less than equal
  if (enable_contraction_for_abstract_states)
    Interval::contract_interval_le(lhs, rhs);
  else
  {
    if (is_symbol2t(a) && is_symbol2t(b))
      lhs.make_sound_le(rhs);
    else
    {
      if (rhs.upper)
        lhs.make_le_than(rhs.get_upper());

      if (lhs.lower)
        rhs.make_ge_than(lhs.get_lower());
    }
  }
  // No need for widening, this is a restriction!
  if (is_symbol2t(a))
    update_symbol_interval<Interval>(to_symbol2t(a), lhs);

  if (is_symbol2t(b))
    update_symbol_interval<Interval>(to_symbol2t(b), rhs);

  if (rhs.is_bottom() || lhs.is_bottom())
    make_bottom();
}

template <>
void interval_domaint::apply_assume_less<wrapped_interval>(
  const expr2tc &a,
  const expr2tc &b)
{
  // 1. Apply contractor algorithms
  // 2. Update refs
  auto lhs = get_interval<wrapped_interval>(a);
  auto rhs = get_interval<wrapped_interval>(b);

  auto s = lhs;
  s.make_le_than(rhs);
  auto t = rhs;
  t.make_ge_than(lhs);

  // No need for widening, this is a restriction!
  if (is_symbol2t(a))
    update_symbol_interval(to_symbol2t(a), s);

  if (is_symbol2t(b))
    update_symbol_interval(to_symbol2t(b), t);

  if (s.is_bottom() || t.is_bottom())
    make_bottom();
}

template <>
bool interval_domaint::is_mapped<interval_domaint::integer_intervalt>(
  const symbol2t &sym) const
{
  return intervals->contains(sym.thename);
}

template <>
bool interval_domaint::is_mapped<interval_domaint::real_intervalt>(
  const symbol2t &sym) const
{
  return intervals->contains(sym.thename);
}

template <>
bool interval_domaint::is_mapped<wrapped_interval>(const symbol2t &sym) const
{
  return intervals->contains(sym.thename);
}

template <>
expr2tc
interval_domaint::make_expression_value<interval_domaint::integer_intervalt>(
  const interval_domaint::integer_intervalt &interval,
  const type2tc &type,
  bool is_upper) const
{
  return from_integer(is_upper ? *interval.upper : *interval.lower, type);
}

template <>
expr2tc
interval_domaint::make_expression_value<interval_domaint::real_intervalt>(
  const interval_domaint::real_intervalt &interval,
  const type2tc &type,
  bool upper) const
{
  expr2tc value = gen_zero(type);
  constant_floatbv2t &v = to_constant_floatbv2t(value);

  const auto d =
    (upper ? *interval.upper : *interval.lower).convert_to<double>();
  v.value.from_double(d);

  // 'from_double' changes the original spec. This makes solvers complain that
  // we are comparing 'orange' floats to 'apple' floats. To fix this, we need to
  // convert the spec back.
  const ieee_float_spect original_spec(
    to_floatbv_type(type).fraction, to_floatbv_type(type).exponent);
  v.value.change_spec(original_spec);

  assert(!v.value.is_NaN() && !v.value.is_infinity());
  if (upper)
    v.value.increment(true);
  else
    v.value.decrement(true);

  return value;
}

template <>
expr2tc interval_domaint::make_expression_value<wrapped_interval>(
  const wrapped_interval &interval,
  const type2tc &type,
  bool upper) const
{
  return from_integer(
    upper ? interval.get_upper() : interval.get_lower(), type);
}

template <>
expr2tc interval_domaint::make_expression_helper<wrapped_interval>(
  const expr2tc &symbol) const
{
  symbol2t src = to_symbol2t(symbol);

  if (!is_mapped<wrapped_interval>(src))
    return gen_true_expr();
  const auto interval = get_interval_from_symbol<wrapped_interval>(src);

  if (interval.is_top())
    return gen_true_expr();

  if (interval.is_bottom())
    return gen_false_expr();

  std::vector<expr2tc> conjuncts;
  assert(src.type == interval.t);

  if (interval.singleton())
  {
    expr2tc value = make_expression_value(interval, src.type, true);
    conjuncts.push_back(equality2tc(symbol, value));
  }
  else
  {
    assert(interval.upper && interval.lower);
    // Interval: [a,b]
    std::vector<expr2tc> disjuncts;

    auto convert = [this, &src, &symbol, &disjuncts](wrapped_interval &w) {
      assert(*w.lower <= *w.upper);

      std::vector<expr2tc> s_conjuncts;
      expr2tc value1 = make_expression_value(w, src.type, true);
      if (w.singleton())
      {
        disjuncts.push_back(equality2tc(symbol, value1));
        return;
      }
      s_conjuncts.push_back(lessthanequal2tc(symbol, value1));
      expr2tc value2 = make_expression_value(w, src.type, false);
      s_conjuncts.push_back(lessthanequal2tc(value2, symbol));
      disjuncts.push_back(conjunction(s_conjuncts));
    };

    for (auto &c : wrapped_interval::cut(interval))
    {
      convert(c);
    }
    conjuncts.push_back(disjunction(disjuncts));
  }
  return conjunction(conjuncts);
}

template <class T>
expr2tc interval_domaint::make_expression_helper(const expr2tc &symbol) const
{
  symbol2t src = to_symbol2t(symbol);

  if (!is_mapped<T>(src))
    return gen_true_expr();
  T interval = get_interval_from_symbol<T>(src);

  // Some intervals can be beyond what the type can hold
  // e.g., [-infinity,256] for an unsigned char.
  // Although this is expected (when modular intervals are off)
  // We still need to deal with the out-of-bounds when generating
  // the expressions, as 256 would be converted to 0.
  T type_interval = generate_modular_interval<T>(src.type);
  interval.intersect_with(type_interval);

  if (interval.is_top())
    return gen_true_expr();

  if (interval.is_bottom())
    return gen_false_expr();

  std::vector<expr2tc> conjuncts;
  auto typecast = [&symbol](expr2tc v) {
    c_implicit_typecast(v, symbol->type, *migrate_namespace_lookup);
    return v;
  };
  // A float bound is moved out by one ulp, so a float singleton becomes a
  // range: an equality would name the next float up (#10240).
  if (interval.singleton() && !std::is_same_v<T, real_intervalt>)
  {
    expr2tc value = make_expression_value(interval, src.type, true);
    conjuncts.push_back(equality2tc(typecast(value), symbol));
  }
  else
  {
    if (interval.upper)
    {
      expr2tc value = make_expression_value(interval, src.type, true);
      conjuncts.push_back(lessthanequal2tc(symbol, typecast(value)));
    }

    if (interval.lower)
    {
      expr2tc value = make_expression_value(interval, src.type, false);
      conjuncts.push_back(lessthanequal2tc(typecast(value), symbol));
    }
  }
  return conjunction(conjuncts);
}

// END TEMPLATES

template <class Interval>
void print_interval(
  const interval_templatet<Interval> &i,
  const std::string &name,
  std::ostream &out)
{
  if (i.is_top())
    return;

  if (i.lower)
    out << i.get_lower() << " <= ";

  out << name;

  if (i.upper)
    out << " <= " << i.get_upper();

  out << "\n";
}

// TODO: refactor
void interval_domaint::output(std::ostream &out) const
{
  if (bottom)
  {
    out << "BOTTOM\n";
    return;
  }

  for (const auto &i : *intervals)
  {
    switch (i.second.index())
    {
    case 0:
      print_interval(*std::get<0>(i.second), i.first.as_string(), out);
      break;
    case 1:
      print_interval(*std::get<1>(i.second), i.first.as_string(), out);
      break;
    case 2:
      print_interval(*std::get<2>(i.second), i.first.as_string(), out);
      break;
    default:
      // unreachable
      break;
    }
  }
}

bool contains_float(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (is_floatbv_type(e->type))
    return true;

  bool inner_float = false;
  e->foreach_operand([&inner_float](auto &it) {
    if (contains_float(it))
      inner_float = true;
  });

  return inner_float;
}

void interval_domaint::assign_call_parameters(const code_function_call2t &call)
{
  assert(is_code_type(call.function->type));
  const code_type2t &function = to_code_type(call.function->type);

  std::unordered_set<irep_idt, irep_id_hash> assigned;
  for (size_t i = 0; i < function.arguments.size(); i++)
  {
    // Only a prototype with no definition leaves a parameter unnamed, and
    // every unnamed parameter would share one entry (#10187).
    if (function.argument_names[i].empty())
      continue;

    const expr2tc arg_symbol =
      symbol2tc(function.arguments[i], function.argument_names[i]);

    // A nil operand is an argument symex leaves unassigned, e.g. every
    // parameter of the --function entry point (#2074).
    if (i >= call.operands.size() || is_nil_expr(call.operands[i]))
    {
      havoc_rec(arg_symbol);
      assigned.insert(function.argument_names[i]);
      continue;
    }

    const expr2tc &arg_value = call.operands[i];

    // Are we dealing with a recursive function?
    std::unordered_set<expr2tc, irep2_hash> symbols;
    get_symbols(arg_value, symbols);

    // f(b, a) inside f(a, b) reads the a of before the call.
    const bool overwritten =
      std::any_of(symbols.begin(), symbols.end(), [&](const expr2tc &symbol) {
        return assigned.count(to_symbol2t(symbol).thename);
      });
    assigned.insert(function.argument_names[i]);
    if (overwritten)
    {
      havoc_rec(arg_symbol);
      continue;
    }

    bool is_recursive_arg = symbols.contains(arg_symbol);
    assign(code_assign2tc(arg_symbol, arg_value), is_recursive_arg);
  }
}

void interval_domaint::transform(
  goto_programt::const_targett from,
  goto_programt::const_targett to,
  ai_baset &ai,
  const namespacet &ns)
{
  (void)ns;
  on_call_cycle = false;

  const goto_programt::instructiont &instruction = *from;

  // Post-k-induction recomputation: the loop's nondet havoc + entry-condition
  // assume that k-induction inserts before each loop head must be transparent
  // so the fixpoint at the loop head reflects the *original* program's
  // dataflow. Without this, the havoc would widen every loop-modified var to
  // its full type range and the bounds we'd assume back would be useless.
  if (
    skip_inductive_step_instructions && instruction.inductive_step_instruction)
    return;
  if (contains_printf(instruction))
    havoc_through_pointer(&ai);
  switch (instruction.type)
  {
  case DECL:
    havoc_rec(instruction.code);
    break;

  case ASSIGN:
  {
    const expr2tc &target = to_code_assign2t(instruction.code).target;
    if (is_symbol2t(target) || is_typecast2t(target))
      assign(instruction.code);
    else
      havoc_target(target, &ai);
    break;
  }

  case GOTO:
  {
    // Comparing iterators is safe as the target must be within the same list
    // of instructions because this is a GOTO.
    goto_programt::const_targett next = from;
    next++;
    if (from->targets.front() != next) // If equal then a skip
    {
      if (next == to)
      {
        expr2tc guard = instruction.guard;
        make_not(guard);
        assume(guard);
      }
      else
        assume(instruction.guard);
    }
  }
  break;

  case ASSUME:
    assume(instruction.guard);
    break;

  case RETURN:
  {
    // After a return, all function arguments becomes nondet
    havoc_arguments(instruction.function, ns);
    const symbolt *current_function = ns.lookup(instruction.function);
    type2tc t = migrate_symbol_type(*current_function);
    const code_type2t &function = to_code_type(t);

    /* The current implementation of the abstract interpreter do not store
     * the return variable (which would be too tricky anyway). We can deal
     * with this by constructing a tmp symbol in which we can apply assumptions
     * later */
    expr2tc return_var = symbol2tc(
      function.ret_type, fmt::format("c:{}:ret", instruction.function));

    assign(
      code_assign2tc(return_var, to_code_return2t(instruction.code).operand));
    break;
  }

  case ASSERT:
    assume_assertion(instruction, ai);
    break;

  case FUNCTION_CALL:
  {
    const code_function_call2t &call =
      to_code_function_call2t(instruction.code);
    havoc_written_arguments(call, &ai);
    on_call_cycle =
      to != std::next(from) &&
      ai.reentered_locals(ai.function_of(from), ai.callee_of(call));
    break;
  }

  case END_FUNCTION:
  case ATOMIC_BEGIN:
  case ATOMIC_END:
  case NO_INSTRUCTION_TYPE:
  case OTHER:
  case SKIP:
  case LOCATION:
  case THROW: // TODO: try/catch intervals
  case CATCH: // TODO: try/catch intervals
  case DEAD:
  case LOOP_INVARIANT:
    break;
  }

  /* The abstract interpreter can only affect the state 'after' the execution of
   * the statement however, function calls need to change the parameter 'before'
   * its execution. We can deal with this by just checking if the target
   * instruction is a function call!
   */
  if (from->is_end_function() && std::prev(to)->is_function_call())
    apply_return(std::prev(to), ai);

  if (to->is_function_call())
  {
    const code_function_call2t &code_function_call =
      to_code_function_call2t(to->code);

    // We don't know anything about the return value
    if (!is_nil_expr(code_function_call.ret))
      havoc_target(code_function_call.ret, &ai);

    assign_call_parameters(code_function_call);
  }
}

/// The edge from the callee's END_FUNCTION back to @p call. The caller is the
/// function holding @p call, which an inlined instruction's own `function` does
/// not name (#9500).
void interval_domaint::apply_return(
  goto_programt::const_targett call,
  const ai_baset &ai)
{
  const code_function_call2t &code = to_code_function_call2t(call->code);
  const irep_idt &caller = ai.function_of(call);
  const irep_idt &callee = ai.callee_of(code);

  // The callee's exit state may hold a nested activation's values for the
  // caller's own locals.
  if (const std::vector<expr2tc> *locals = ai.reentered_locals(caller, callee))
  {
    on_call_cycle = true;
    for (const expr2tc &decl : *locals)
      havoc_rec(decl);
  }
  else
    restore_unwritten(call, callee, ai);

  if (is_nil_expr(code.ret))
    return;

  // The targets of a function pointer may return different types.
  if (!is_symbol2t(code.function))
  {
    havoc_target(code.ret, &ai);
    return;
  }

  // c:callee:ret is not tracked across a self-recursive return.
  if (caller == callee)
  {
    if (is_symbol2t(code.ret))
      havoc_rec(code.ret);
    else
      clear_state();
    return;
  }

  expr2tc return_var =
    symbol2tc(code.ret->type, fmt::format("c:{}:ret", callee));
  assign(code_assign2tc(code.ret, return_var));
}

/// What @p callee, outside the caller's call cycle, cannot write still holds
/// its value at @p call. The callee's exit state joins every call site's and
/// may be widened.
void interval_domaint::restore_unwritten(
  goto_programt::const_targett call,
  const irep_idt &callee,
  const ai_baset &ai)
{
  const ai_baset::writest &writes = ai.writes_of(callee);
  const std::unique_ptr<ai_domain_baset> at_call =
    ai.abstract_state_before(call);
  const interval_domaint &before =
    static_cast<const interval_domaint &>(*at_call);
  if (before.is_bottom())
    return;
  const auto &taken = *ai.address_taken();
  const auto unwritten = [&](const irep_idt &id) {
    return !writes.symbols.contains(id) &&
           !(writes.through_pointer && taken.contains(id));
  };
  // ponytail: takes the value before the call, so an assume in the callee on a
  // symbol it only reads is lost; meet the two if that costs precision.
  copy_if_needed();
  const auto restore = [&](const irep_idt &id) {
    const auto it = before.intervals->find(id);
    if (it == before.intervals->end())
      intervals->erase(id);
    else
      (*intervals)[id] = it->second;
  };
  // A call through a function pointer may write anything but the caller's
  // private locals.
  if (writes.anything)
  {
    for (const irep_idt &id : ai.private_locals_of(ai.function_of(call)))
      restore(id);
    return;
  }
  for (auto it = intervals->begin(); it != intervals->end();)
    it = unwritten(it->first) && !before.intervals->contains(it->first)
           ? intervals->erase(it)
           : std::next(it);
  for (const auto &[id, value] : *before.intervals)
    if (unwritten(id))
      (*intervals)[id] = value;
}

template <class Interval>
bool interval_domaint::join_intervals(
  const std::shared_ptr<Interval> &after,
  std::shared_ptr<Interval> &dst,
  bool can_extrapolate) const
{
  const Interval before = *dst;
  Interval joined = *dst;
  joined.join(*after);
  if (before != joined)
  {
    if (can_extrapolate)
      joined = extrapolate_intervals(before, joined);

    dst = std::make_shared<Interval>(joined);
    return true;
  }
  return false;
}

bool do_is_subset(
  const interval_domaint::interval &a,
  const interval_domaint::interval &b)
{
  //  return false;
  if (a.index() != 0)
    return false;

  return std::get<0>(b)->is_subseteq(*std::get<0>(a));
}

template <class IntervalMap>
bool interval_domaint::join(
  IntervalMap &a0,
  const IntervalMap &a1,
  const bool should_extrapolate_instruction)
{
  // Terrible convention, a0 is both the state before join and
  // the map that needs to be updated
  IntervalMap &updated_map = a0;
  bool result = false;
  std::unordered_set<irep_idt, irep_id_hash> symbol_map;
  for (const auto &myPair : a0)
  {
    const auto next_it = a1.find(myPair.first);
    if (next_it == a1.end())
    {
      symbol_map.insert(myPair.first);
      continue;
    }

    if (!do_is_subset(myPair.second, next_it->second))
      symbol_map.insert(myPair.first);
  }

  // Here we apply the HULL operation (before, after)
  for (const irep_idt &symbol : symbol_map)
  {
    const auto previous_it = a0.find(symbol);
    const auto next_it = a1.find(symbol);
    const bool previous_is_top = previous_it == a0.end();

    // HULL(TOP, next_it) = TOP
    if (previous_is_top)
    {
      // Narrowing
      if (widening_narrowing)
      {
        /* TODO: Narrowing needs more fixes
         * This happens due to the Abstract Interpreter
         * being unable to merge the information that is
         * coming before the loop (see #1738)
         */
        log_error(
          "Narrowing is currently disabled. See GitHub issue #1738 for more "
          "details");
        abort();
      }
      continue;
    }

    const bool next_is_top = next_it == a1.end();
    // HULL (previous_it, TOP) = TOP
    if (next_is_top)
    {
      result = true;
      updated_map.erase(symbol);
      continue;
    }

    bool join_changed = false;
    switch (next_it->second.index())
    {
    case 0:
      join_changed = join_intervals<interval_domaint::integer_intervalt>(
        std::get<0>(next_it->second),
        std::get<0>(previous_it->second),
        should_extrapolate_instruction);
      break;
    case 1:
      join_changed = join_intervals<interval_domaint::real_intervalt>(
        std::get<1>(next_it->second),
        std::get<1>(previous_it->second),
        should_extrapolate_instruction);
      break;
    case 2:
      join_changed = join_intervals<wrapped_interval>(
        std::get<2>(next_it->second),
        std::get<2>(previous_it->second),
        should_extrapolate_instruction);
      break;
    default:
      // unreachable
      abort();
      break;
    }
    result |= join_changed;
  }

  return result;
}

bool interval_domaint::join(
  const interval_domaint &b,
  const goto_programt::const_targett &from,
  const goto_programt::const_targett &to)
{
  if (b.is_bottom() || is_top())
    return false;
  if (is_bottom() || b.is_top())
  {
    bottom = false;
    intervals = b.intervals;
    return true;
  }

  if (intervals == b.intervals)
    return false;

  // Possible optimization here. "b" might have a copy already
  // so we could just change it directly. However, while testing
  // hardware category I found out that most of cases we will need
  // to do a copy anyway. For btor2c-lazyMod.cal91.c:
  // 26900 copies were needed vs 600 not needed. Probably not worth
  // to expend much time on this.
  copy_if_needed();

  // Widen only where a cycle closes: a loop's back edge, or a call into a
  // function's entry or a return from it (recursion). Widening at a guard
  // inside the body would throw away the bound the loop condition just gave.
  const bool closes_cycle =
    (from->is_goto() && to->location_number <= from->location_number) ||
    (from->is_function_call() && std::next(from) != to) || b.on_call_cycle;

  // Any join not counted here is never widened.
  unsigned uncounted = 0;
  unsigned *changes = &uncounted;
  unsigned limit = return_limit;
  if (!widening_extrapolate)
  {
    // A loop is followed until its range settles, but each recursive call nests
    // another fixpoint, which overflows the stack (#13779).
    limit = recursion_limit;
    if (b.on_call_cycle)
      changes = &return_changes;
  }
  else if (closes_cycle)
  {
    changes = &cycle_changes;
    limit = fixpoint_limit;
  }
  // A recursive call also closes a cycle where it returns. Most calls that
  // return are not recursive, so they must not use up the limit of a loop head.
  else if (from->is_end_function())
    changes = &return_changes;

  const bool result = join(*intervals, *b.intervals, *changes >= limit);
  *changes += result;
  return result;
}

void interval_domaint::join_snapshot(
  const std::shared_ptr<interval_map> &snapshot)
{
  if (is_bottom())
  {
    bottom = false;
    intervals = snapshot;
    copied = false;
    return;
  }
  if (intervals == snapshot)
    return;
  copy_if_needed();
  join(*intervals, *snapshot, false);
}

void interval_domaint::assign(const expr2tc &expr, const bool recursive)
{
  assert(is_code_assign2t(expr));
  auto const &c = to_code_assign2t(expr);

  // `(T)x = e` writes x = (typeof(x))e, as in symex_assign_typecast (#9453).
  if (is_typecast2t(c.target))
  {
    const expr2tc &object = to_typecast2t(c.target).from;
    assign(
      code_assign2tc(object, typecast2tc(object->type, c.source)), recursive);
    return;
  }

  auto isbvop = is_bv_type(c.source) && is_bv_type(c.target);
  auto isfloatbvop = is_floatbv_type(c.source) && is_floatbv_type(c.target);

  if (!is_symbol2t(c.target))
  {
    havoc_target(c.target);
    return;
  }

  if (isbvop)
  {
    if (enable_wrapped_intervals)
      apply_assignment<wrapped_interval>(c.target, c.source, recursive);
    else
      apply_assignment<interval_domaint::integer_intervalt>(
        c.target, c.source, recursive);
  }
  else if (isfloatbvop && enable_real_intervals)
    apply_assignment<interval_domaint::real_intervalt>(
      c.target, c.source, recursive);
  else
    // Unmodelled assignment: the old range must not survive the write.
    havoc_rec(c.target);
}

/// The object @p address points into, or nil when that is not statically known.
static expr2tc pointed_object(expr2tc address)
{
  while (is_typecast2t(address))
    address = to_typecast2t(address).from;
  if (!is_address_of2t(address))
    return expr2tc();
  return whole_object(to_address_of2t(address).ptr_obj);
}

bool interval_domaint::havoc_pointee(const expr2tc &arg, bool any_type)
{
  const expr2tc object = pointed_object(arg);
  if (object && is_constant_expr(object))
    return true;
  if (object && is_symbol2t(object))
  {
    havoc_rec(object);
    return true;
  }
  return !is_pointer_type(arg) && !any_type;
}

void interval_domaint::havoc_through_pointer(const ai_baset *ai)
{
  const auto *taken = ai ? ai->address_taken() : nullptr;
  if (!taken)
  {
    clear_state();
    return;
  }
  copy_if_needed();
  for (auto it = intervals->begin(); it != intervals->end();)
    it = taken->contains(it->first) ? intervals->erase(it) : std::next(it);
}

void interval_domaint::havoc_written_arguments(
  const code_function_call2t &call,
  const ai_baset *ai)
{
  if (!is_symbol2t(call.function))
    return;
  const irep_idt &callee = to_symbol2t(call.function).thename;
  if (!input_without_va_list(callee).empty())
  {
    havoc_through_pointer(ai);
    return;
  }
  const std::optional<size_t> first = first_written_argument(callee);
  if (!first)
    return;
  // symex_input writes through each input argument whatever its type.
  const bool any_type = *first > 0;
  for (size_t i = *first; i < call.operands.size(); ++i)
    if (
      !is_nil_expr(call.operands[i]) &&
      !havoc_pointee(call.operands[i], any_type))
    {
      havoc_through_pointer(ai);
      return;
    }
}

void interval_domaint::havoc_arguments(
  const irep_idt &function_id,
  const namespacet &ns)
{
  type2tc t = migrate_symbol_type(*ns.lookup(function_id));
  const code_type2t &function = to_code_type(t);
  for (size_t i = 0; i < function.arguments.size(); i++)
    havoc_rec(symbol2tc(function.arguments[i], function.argument_names[i]));
}

void interval_domaint::havoc_target(const expr2tc &target, const ai_baset *ai)
{
  if (is_symbol2t(target))
    havoc_rec(target);
  else if (is_if2t(target))
  {
    havoc_target(to_if2t(target).true_value, ai);
    havoc_target(to_if2t(target).false_value, ai);
  }
  else if (is_typecast2t(target))
    havoc_target(to_typecast2t(target).from, ai);
  else if (is_member2t(target))
    havoc_target(to_member2t(target).source_value, ai);
  else if (is_index2t(target))
    havoc_target(to_index2t(target).source_value, ai);
  else
    // A write through a pointer, or to an lvalue not modelled here.
    havoc_through_pointer(ai);
}

void interval_domaint::havoc_rec(const expr2tc &expr)
{
  if (is_if2t(expr))
  {
    havoc_rec(to_if2t(expr).true_value);
    havoc_rec(to_if2t(expr).false_value);
  }
  else if (is_typecast2t(expr))
  {
    havoc_rec(to_typecast2t(expr).from);
  }
  else if (is_symbol2t(expr) || is_code_decl2t(expr))
  {
    // Reset the interval domain if it is being reassigned (-infinity,
    // +infinity).
    irep_idt identifier = is_symbol2t(expr) ? to_symbol2t(expr).thename
                                            : to_code_decl2t(expr).value;
    if (intervals->contains(identifier))
      copy_if_needed();
    intervals->erase(identifier);
  }
  else
    log_debug("interval", "[havoc_rec] Missing support: {}", *expr);
}

void interval_domaint::exclude_endpoint(
  const expr2tc &symbol,
  const expr2tc &value)
{
  if (!enable_eval_assumptions || enable_wrapped_intervals)
    return;
  if (!is_symbol2t(symbol) || !is_bv_type(symbol) || !is_bv_type(value))
    return;
  const auto range = get_interval<integer_intervalt>(symbol);
  const auto excluded = get_interval<integer_intervalt>(value);
  if (!excluded.singleton())
    return;
  if (range.lower && *range.lower == *excluded.lower)
    assume_rec(symbol, expr2t::greaterthan_id, value);
  else if (range.upper && *range.upper == *excluded.lower)
    assume_rec(symbol, expr2t::lessthan_id, value);
}

void interval_domaint::assume_rec(
  const expr2tc &lhs,
  expr2t::expr_ids id,
  const expr2tc &rhs)
{
  if (id == expr2t::equality_id)
  {
    assume_rec(lhs, expr2t::greaterthanequal_id, rhs);
    assume_rec(lhs, expr2t::lessthanequal_id, rhs);
    return;
  }

  if (id == expr2t::notequal_id)
  {
    exclude_endpoint(lhs, rhs);
    exclude_endpoint(rhs, lhs);
    return; // won't do split
  }

  if (id == expr2t::greaterthanequal_id)
  {
    assume_rec(rhs, expr2t::lessthanequal_id, lhs);
    return;
  }

  if (id == expr2t::greaterthan_id)
  {
    assume_rec(rhs, expr2t::lessthan_id, lhs);
    return;
  }

  if (id == expr2t::lessthan_id)
  {
    if (is_bv_type(lhs) && is_bv_type(rhs))
    {
      // TODO: To properly do this we need a way to invert functions
      if (!is_symbol2t(lhs))
      {
        // Gave-up for optimization
        auto new_lhs =
          add2tc(lhs->type, lhs, constant_int2tc(lhs->type, BigInt(1)));
        if (simplify(new_lhs))
        {
          assume_rec(new_lhs, expr2t::lessthanequal_id, rhs);
          return;
        }
      }
      else if (!is_symbol2t(rhs))
      {
        // Gave-up for optimization
        auto new_rhs =
          sub2tc(rhs->type, rhs, constant_int2tc(rhs->type, BigInt(1)));
        if (simplify(new_rhs))
        {
          assume_rec(lhs, expr2t::lessthanequal_id, new_rhs);
          return;
        }
      }
    }
    assume_rec(lhs, expr2t::lessthanequal_id, rhs);
    return;
  }

  // we now have lhs <= rhs

  assert(id == expr2t::lessthanequal_id);

  if (is_bv_type(lhs) && is_bv_type(rhs))
  {
    if (enable_wrapped_intervals)
      apply_assume_less<wrapped_interval>(lhs, rhs);
    else
      apply_assume_less<interval_domaint::integer_intervalt>(lhs, rhs);
  }
  else if (
    is_floatbv_type(lhs) && is_floatbv_type(rhs) && enable_real_intervals)
    apply_assume_less<interval_domaint::real_intervalt>(lhs, rhs);
}

void interval_domaint::assume_assertion(
  const goto_programt::instructiont &assertion,
  const ai_baset &ai)
{
  // There is a bug in Floats that need to be investigated!
  // regression-float/nextafter
  if (
    enable_assume_asserts && !ai.continue_past_failed_assertions &&
    !(skip_user_assertions && assertion.location.user_provided()) &&
    !contains_float(assertion.guard))
    assume(assertion.guard);
}

void interval_domaint::assume(const expr2tc &cond)
{
  expr2tc new_cond = cond;
  simplify(new_cond);

  if (
    enable_eval_assumptions &&
    eval_boolean_expression(new_cond, *this).is_false())
  {
    make_bottom();
    return;
  }

#ifdef ENABLE_GOTO_CONTRACTOR
  /// use ibex contractors to reduce the intervals for interval analysis
  if (enable_ibex_contractor)
  {
    interval_analysis_ibex_contractor contractor;
    if (contractor.parse_guard(new_cond))
    {
      for (const auto &i : *intervals)
      {
        switch (i.second.index())
        {
        case 0:
        {
          const integer_intervalt &int_interval = *std::get<0>(i.second);
          std::optional<BigInt> upper;
          std::optional<BigInt> lower;
          if (int_interval.upper)
            upper = int_interval.get_upper();
          if (int_interval.lower)
            lower = int_interval.get_lower();
          contractor.interval_to_domain(lower, upper, i.first.as_string());
          break;
        }
        case 1:
        {
          const real_intervalt &real_interval = *std::get<1>(i.second);
          std::optional<double> upper;
          std::optional<double> lower;
          if (real_interval.upper)
            upper = (double)real_interval.get_upper();
          if (real_interval.lower)
            lower = (double)real_interval.get_lower();
          contractor.interval_to_domain(lower, upper, i.first.as_string());
          break;
        }
        default:
          break;
        }
      }
      contractor.apply_contractor();
      new_cond = contractor.result_of_outer();
      simplify(new_cond);
    }
  }
#endif
  assume_rec(new_cond, false);
}

tvt interval_domaint::eval_boolean_expression(
  const expr2tc &cond,
  const interval_domaint &id)
{
  // TODO: for now we will only support integer expressions (no mix!)
  if (enable_wrapped_intervals)
  {
    log_debug("interval", "[eval_boolean_expression] Disabled for wrapped");
    return tvt(tvt::TV_UNKNOWN);
  }

  if (contains_float(cond))
  {
    log_debug(
      "interval", "[eval_boolean_expression] No support for floats/mixing");
    return tvt(tvt::TV_UNKNOWN);
  }

  auto interval = id.get_interval<interval_domaint::integer_intervalt>(cond);

  // If the interval does not contain zero then it's always true
  if (!interval.contains(0))
    return tvt(tvt::TV_TRUE);

  // If it does contain zero and its singleton then it's always false
  if (interval.singleton())
    return tvt(tvt::TV_FALSE);

  return tvt(tvt::TV_UNKNOWN);
}

void interval_domaint::assume_no_overflow(const expr2tc &op)
{
  if (
    enable_wrapped_intervals || !is_bv_type(op) ||
    !(is_add2t(op) || is_sub2t(op) || is_mul2t(op)))
    return;
  const expr2tc &a = *op->get_sub_expr(0);
  const expr2tc &b = *op->get_sub_expr(1);
  if (a->type != op->type || b->type != op->type)
    return;

  const integer_intervalt range =
    generate_modular_interval<integer_intervalt>(op->type);
  const integer_intervalt ia = get_interval<integer_intervalt>(a);
  const integer_intervalt ib = get_interval<integer_intervalt>(b);
  auto narrow = [this](const expr2tc &e, const integer_intervalt &bound) {
    if (!is_symbol2t(e))
      return;
    integer_intervalt i = get_interval<integer_intervalt>(e);
    i.intersect_with(bound);
    update_symbol_interval(to_symbol2t(e), i);
    if (i.is_bottom())
      make_bottom();
  };
  // a op b lies in range, so each operand lies in range op^-1 the other.
  // Integer division truncates, which rounds range / b inward.
  if (is_add2t(op))
  {
    narrow(a, range - ib);
    narrow(b, range - ia);
  }
  else if (is_sub2t(op))
  {
    narrow(a, range + ib);
    narrow(b, ia - range);
  }
  else
  {
    narrow(a, range / ib);
    narrow(b, range / ia);
  }
}

void interval_domaint::assume_rec(const expr2tc &cond, bool negation)
{
  if (is_comp_expr(cond))
  {
    assert(cond->get_num_sub_exprs() == 2);

    if (negation)
    {
      // simplify() rewrites !(x<y) to x>=y for integers. For floats neither
      // holds when an operand is NaN, so nothing is assumed.
      if (is_equality2t(cond))
        assume_rec(
          *cond->get_sub_expr(0), expr2t::notequal_id, *cond->get_sub_expr(1));
      else if (is_notequal2t(cond))
        assume_rec(
          *cond->get_sub_expr(0), expr2t::equality_id, *cond->get_sub_expr(1));
    }
    else
      assume_rec(*cond->get_sub_expr(0), cond->expr_id, *cond->get_sub_expr(1));
  }
  else if (is_not2t(cond))
  {
    assume_rec(to_not2t(cond).value, !negation);
  }
  // de morgan
  else if (is_and2t(cond))
  {
    if (!negation)
      cond->foreach_operand([this](const expr2tc &e) { assume_rec(e, false); });
  }
  else if (is_or2t(cond))
  {
    if (negation)
      cond->foreach_operand([this](const expr2tc &e) { assume_rec(e, true); });
  }
  else if (is_symbol2t(cond))
  {
    if (is_bv_type(cond) || is_bool_type(cond))
    {
      if (enable_wrapped_intervals)
        apply_assume_symbol_truth<wrapped_interval>(
          to_symbol2t(cond), negation);
      else
        apply_assume_symbol_truth<interval_domaint::integer_intervalt>(
          to_symbol2t(cond), negation);
    }
    else if (is_floatbv_type(cond) && enable_real_intervals)
      apply_assume_symbol_truth<interval_domaint::real_intervalt>(
        to_symbol2t(cond), negation);
  }
  else if (is_typecast2t(cond) && is_bool_type(cond))
  {
    assume_rec(to_typecast2t(cond).from, negation);
  }
  else if (is_overflow2t(cond) && negation)
    assume_no_overflow(to_overflow2t(cond).operand);
  // added in case "cond = false" which happens when the ibex contractor results
  // in empty set.
  else if (is_constant_bool2t(cond))
  {
    if ((negation && is_true(cond)) || (!negation && is_false(cond)))
    {
      make_bottom();
    }
  }
  else
    log_debug("interval", "[assume_rec] Missing support: {}", *cond);
}

void interval_domaint::dump() const
{
  std::ostringstream oss;
  output(oss);
  log_status("{}", oss.str());
}
expr2tc interval_domaint::make_expression(const expr2tc &symbol) const
{
  assert(is_symbol2t(symbol));
  if (is_bv_type(symbol))
  {
    if (enable_wrapped_intervals)
      return make_expression_helper<wrapped_interval>(symbol);
    else
      return make_expression_helper<interval_domaint::integer_intervalt>(
        symbol);
  }
  if (is_floatbv_type(symbol) && enable_real_intervals)
    return make_expression_helper<interval_domaint::real_intervalt>(symbol);
  return gen_true_expr();
}

// TODO: simplify
bool interval_domaint::ai_simplify(expr2tc &condition, const namespacet &ns)
  const
{
  (void)ns;

  if (!enable_assertion_simplification)
    return true;

  tvt eval = eval_boolean_expression(condition, *this);
  if (eval.is_true())
  {
    // TODO: convert to 1?
  }

  if (eval.is_false())
  {
    // TODO: convert to 0?
  }

  // TODO: contract expression (implication?)

  return false;
}

void interval_domaint::set_options(const optionst &options)
{
  enable_interval_arithmetic =
    options.get_bool_option("interval-analysis-arithmetic") ||
    options.get_bool_option("interval-symex-guard") ||
    options.get_bool_option("interval-symex-assert");
  enable_interval_bitwise_arithmetic =
    options.get_bool_option("interval-analysis-bitwise");
  enable_modular_intervals =
    options.get_bool_option("interval-analysis-modular");
  enable_assertion_simplification =
    options.get_bool_option("interval-analysis-simplify");
  enable_contraction_for_abstract_states =
    !options.get_bool_option("interval-analysis-no-contract");
  enable_wrapped_intervals =
    options.get_bool_option("interval-analysis-wrapped");
  enable_assume_asserts =
    options.get_bool_option("interval-analysis-assume-asserts");
  skip_user_assertions = options.get_bool_option("no-assertions");
  enable_eval_assumptions =
    options.get_bool_option("interval-analysis-eval-assumptions");
  enable_ibex_contractor =
    options.get_bool_option("interval-analysis-ibex-contractor");
  keep_checked_arithmetic =
    options.get_bool_option("overflow-check") ||
    options.get_bool_option("unsigned-overflow-check") ||
    options.get_bool_option("ub-shift-check");

  auto fixpoint_str = options.get_option("interval-analysis-extrapolate-limit");
  fixpoint_limit = fixpoint_str.empty() ? 3 : atoi(fixpoint_str.c_str());

  auto return_str =
    options.get_option("interval-analysis-extrapolate-return-limit");
  return_limit = return_str.empty() ? 10000 : atoi(return_str.c_str());

  widening_extrapolate =
    options.get_bool_option("interval-analysis-extrapolate");
  widening_under_approximate_bound =
    options.get_bool_option("interval-analysis-extrapolate-under-approximate");
  widening_narrowing = options.get_bool_option("interval-analysis-narrowing");
}

void interval_domaint::process_instruction(goto_programt::const_targett from)
{
  const goto_programt::instructiont &instruction = *from;
  switch (instruction.type)
  {
  case DECL:
  case DEAD:
    havoc_rec(instruction.code);
    break;
  case ASSIGN:
    assign(instruction.code);
    break;
  case ASSUME:
    assume(instruction.guard);
    break;
  case FUNCTION_CALL:
  {
    const expr2tc &ret = to_code_function_call2t(instruction.code).ret;
    if (is_nil_expr(ret))
      break;
    if (is_dereference2t(ret))
      clear_state();
    else
      havoc_rec(ret);
    break;
  }
  default:
    log_debug(
      "interval",
      "[process_instruction] Unhandled instruction type {}: {}",
      fmt::underlying(instruction.type),
      instruction.location);
    break;
  }
}

// Options
bool interval_domaint::enable_interval_arithmetic = false;
bool interval_domaint::enable_interval_bitwise_arithmetic = false;
bool interval_domaint::enable_modular_intervals = false;
bool interval_domaint::enable_assertion_simplification = false;
bool interval_domaint::enable_contraction_for_abstract_states = true;
bool interval_domaint::enable_wrapped_intervals = false;
bool interval_domaint::enable_real_intervals = true;
bool interval_domaint::enable_assume_asserts = true;
bool interval_domaint::skip_user_assertions = false;
bool interval_domaint::enable_eval_assumptions = true;
bool interval_domaint::enable_ibex_contractor = false;
bool interval_domaint::keep_checked_arithmetic = false;
thread_local bool interval_domaint::skip_inductive_step_instructions = false;

// Widening options
unsigned interval_domaint::fixpoint_limit = 3;
unsigned interval_domaint::return_limit = 10000;
bool interval_domaint::widening_under_approximate_bound = false;
bool interval_domaint::widening_extrapolate = false;
bool interval_domaint::widening_narrowing = false;
