#ifndef SOLVERS_SMT_FP_IR_IEEE_CONV_H_
#define SOLVERS_SMT_FP_IR_IEEE_CONV_H_

#include <solvers/smt/smt_ast.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_type.h>
#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

class smt_solver_baset;

/** Encapsulates the integer-encoding IEEE 754 path (--int-encoding --ir-ieee).
 *
 *  All state that belongs solely to this encoding is kept here, away from the
 *  main smt_solver_baset class:
 *    - the interval map used for compositional interval lifting
 *    - the set of symbols that have already received range assertions
 *    - the five rounding-mode enclosure helpers (RNE/RNA/RUP/RDN/RTZ)
 *    - one encode_ieee_* method per supported IEEE arithmetic operation
 *
 *  smt_solver_baset holds a pointer to this class (ir_ieee_api) and delegates
 *  the int_encoding branch of each ieee_*_id switch case to the corresponding
 *  encode_ieee_* method.  The sqrt case and apply_ieee754_semantics remain in
 *  smt_solver_baset and call back into this class via ir_ieee_api. */
class ir_ieee_convt
{
public:
  explicit ir_ieee_convt(smt_solver_baset *ctx);

  /** Interval [lo, hi] in the real-arithmetic SMT encoding. */
  struct ra_interval_t
  {
    smt_astt lo;
    smt_astt hi;
  };

  /** Propagate interval metadata from rhs to lhs after an SSA assignment.
   *  Called from smt_solver_baset::convert_assign. */
  void propagate_interval(smt_astt lhs, smt_astt rhs);

  /** Whether integers of `type` are kept in its range: those narrower than
   *  32 bits under --ir-ieee. Wider ones are unbounded. */
  bool has_ranged_values(const type2tc &type) const;

  /** `a`, the value of `expr`, reduced modulo 2^width when has_ranged_values
   *  and `expr` is an operation that can leave the range. assert_symbol_range
   *  would otherwise contradict an assignment of the unreduced value, which
   *  makes the whole formula unsatisfiable. */
  smt_astt wrap_narrow_int(const expr2tc &expr, smt_astt a);

  /** Assert C integer type range for narrow symbols (width < 32 bits).
   *  Called from smt_solver_baset::convert_terminal for symbol_id. */
  void assert_symbol_range(
    const std::string &name,
    smt_astt sym_ast,
    const symbol2t &sym);

  /** Assert that a float symbol's real value is representable: every finite
   *  value has magnitude at most max_normal, and the only magnitude above it
   *  is the infinity sentinel that arithmetic saturates to on overflow.
   *  Called from smt_solver_baset::convert_terminal for symbol_id. */
  void assert_representable_magnitude(
    smt_astt sym_ast,
    const floatbv_type2t &fbv_type);

  /** Look up the tracked interval for t; fall back to the point interval {t,
   * t}. Used by both encode_ieee_* methods and the sqrt case in smt_solver.cpp.
   */
  ra_interval_t get_interval(smt_astt t) const;

  /** Store an interval for t in the map.
   *  Used by both encode_ieee_* methods and the sqrt case in smt_solver.cpp. */
  void store_interval(smt_astt t, smt_astt lo, smt_astt hi);

  /** Integer-encoding path for ieee_add. */
  smt_astt encode_ieee_add(const expr2tc &expr);

  /** Integer-encoding path for ieee_sub. */
  smt_astt encode_ieee_sub(const expr2tc &expr);

  /** Integer-encoding path for ieee_mul. */
  smt_astt encode_ieee_mul(const expr2tc &expr);

  /** Integer-encoding path for ieee_div. */
  smt_astt encode_ieee_div(const expr2tc &expr);

  /** Integer-encoding path for ieee_fma (fused multiply-add). */
  smt_astt encode_ieee_fma(const expr2tc &expr);

  /** Integer-encoding path for a floatbv-to-floatbv cast. Rounds a narrowing
   *  cast under --ir-ieee; returns nullptr for a cast that is exact, which
   *  then keeps the value. */
  smt_astt encode_fp_narrowing(const expr2tc &expr);

  /** The integers a and b if `expr` is `(to)((wide)a / (wide)b)`, with `wide`
   *  precise enough that rounding to it first does not change the result. */
  static std::optional<std::pair<expr2tc, expr2tc>>
  int_quotient(const expr2tc &expr);

  /** Encode `cast`, whose int_quotient() is a and b, as one rounding of the
   *  exact a / b. */
  smt_astt encode_int_quotient(
    const expr2tc &a,
    const expr2tc &b,
    const typecast2t &cast);

  /** Encode ieee_rem2t (IEEE 754 remainder, C's remainder()). Exact, so no
   *  rounding, enclosure or flush; r is pinned as x - n*y through a fresh
   *  integer n nearest x/y, even on ties. */
  smt_astt encode_ieee_rem(const expr2tc &expr);

  /** Record that the SMT AST t may be NaN; nan_pred is a boolean SMT term
   *  that is true iff t holds a NaN value (e.g. not(operand >= 0) for
   *  sqrt with a negative operand). */
  void store_nan_pred(smt_astt t, smt_astt nan_pred);

  /** Return the stored NaN predicate for t, or nullptr if none is known. */
  smt_astt get_nan_pred(smt_astt t) const;

  /** Propagate a NaN predicate from rhs to lhs after an SSA assignment.
   *  Called from smt_solver_baset::convert_assign alongside
   *  propagate_interval. */
  void propagate_nan_pred(smt_astt lhs, smt_astt rhs);

  /** `a`, the value of the float expression `expr`, with its NaN status
   *  carried in the value as well: a NaN is ±nan_sentinel. A value read back
   *  from a struct member or array element has no predicate of its own, so
   *  its NaN predicate is taken from that value (#11955), and its sign from
   *  the negative-zero sentinel that stored() writes (#11959). */
  smt_astt carry_nan_in_value(const expr2tc &expr, smt_astt a);

  /** `a` without the NaN carrying of carry_nan_in_value. */
  smt_astt payload(smt_astt a) const;

  /** The value of the float expression `e` for an operation whose result a
   *  NaN operand already makes NaN, so without the wrapper added by
   *  carry_nan_in_value. */
  smt_astt arith_operand(const expr2tc &e);

  /** The value of the float expression `e` as stored to a struct member or
   *  array element: a -0.0 is the negative-zero sentinel there, which
   *  carry_nan_in_value turns back into a zero with its sign when the value
   *  is read (#11959). */
  smt_astt stored(const expr2tc &e);

  /** The rounding enclosure for `rounding_mode`; for a symbolic mode, the hull
   *  of the round-up and round-down enclosures. */
  std::pair<smt_astt, smt_astt> apply_enclosure(
    smt_astt real_result,
    smt_astt lo_r,
    smt_astt hi_r,
    const floatbv_type2t &fbv_type,
    const expr2tc &rounding_mode);

  /** Give `a`, the value ite(cond, t, f), the NaN and negative-zero
   *  predicates of the branch it takes. */
  void merge_preds(smt_astt a, smt_astt cond, smt_astt t, smt_astt f);

  /** Forget the wrappers and roundings made at context level `level` or
   *  above, whose ASTs smt_solver_baset::pop_ctx() deletes. */
  void pop_nan_payloads(unsigned level);

  /** Replace the converted operands `args` of a float comparison `expr`
   *  with their values without NaN carrying: apply_nan_cmp decides a NaN
   *  operand. */
  void uncarry_compared(const expr2tc &expr, std::vector<smt_astt> &args) const;

  /** Bound the rounded results among the operands `args` of a float ordering
   *  `expr` (<, <=, >, >=). Rounding is monotone in every mode and leaves a
   *  value of its format unchanged, so for r = round(e) and such a finite c,
   *  e <= c implies r <= c, and e >= c implies r >= c. */
  void assert_monotone_rounding(
    const expr2tc &expr,
    const std::vector<smt_astt> &args);

  /** Copy the rounding record of `rhs`, if any, to the variable `lhs` it is
   *  assigned to. */
  void propagate_rounding(smt_astt lhs, smt_astt rhs);

  /** Wrap a comparison result with IEEE NaN semantics.
   *  If either operand has a known NaN predicate, returns
   *    ite(nan_pred, is_neq, cmp)
   *  so that ordered comparisons (is_neq=false) evaluate to false when
   *  either operand is NaN, and != (is_neq=true) evaluates to true.
   *  Returns cmp unchanged when no NaN predicate is known. */
  smt_astt apply_nan_cmp(smt_astt cmp, smt_astt a, smt_astt b, bool is_neq);

  /** Combine two NaN predicates with OR.
   *  Returns nullptr if neither is set; the non-null one if only one is set;
   *  mk_or(a, b) if both are set. */
  smt_astt combine_nan_preds(smt_astt a, smt_astt b) const;

  /** Record a predicate that is true iff the SMT AST t represents
   *  IEEE 754 -0.0. Such predicates originate when a negative
   *  subnormal-range result is flushed to zero and when a literal
   *  negative-zero float constant is converted, and may subsequently
   *  be propagated through assignments or wrapper terms. This does not
   *  implement general signed-zero semantics. */
  void store_neg_zero_pred(smt_astt t, smt_astt neg_zero_pred);

  /** Return the stored negative-zero predicate for t, or nullptr if no
   *  negative-zero metadata is recorded for t. */
  smt_astt get_neg_zero_pred(smt_astt t) const;

  /** True iff the real t stands for a negative value, -0.0 included. */
  smt_astt is_negative(smt_astt t) const;

  /** Record that a zero `result` of a unary operation on `operand` has the
   *  operand's sign, or the opposite one if `flip`. */
  void store_zero_sign(smt_astt result, smt_astt operand, bool flip);

  /** Under round-to-nearest, `result` = a + b (a - b if `negate_b`) is the
   *  operand whose half ulp the other is below. */
  void assert_absorbed_sum(
    smt_astt result,
    smt_astt a,
    smt_astt b,
    bool negate_b,
    const floatbv_type2t &fbv_type,
    const expr2tc &rounding_mode);

  /** Rounding is monotone and an operand is representable, so adding a
   *  non-negative value never lowers `result` = a + b (a - b if `negate_b`)
   *  below the other operand, and a non-positive one never raises it. */
  void assert_sum_monotone(
    smt_astt result,
    smt_astt a,
    smt_astt b,
    bool negate_b,
    smt_astt guard);

  /** Record on `result` the sign of an exact zero sum of addends whose signs
   *  are `a_neg` and `b_neg` (IEEE 754-2019 6.3). */
  void store_zero_sum_sign(
    smt_astt result,
    smt_astt exact,
    smt_astt a_neg,
    smt_astt b_neg,
    const expr2tc &rounding_mode);

  /** Propagate a negative-zero predicate from rhs to lhs after an SSA
   *  assignment. Called from smt_solver_baset::convert_assign alongside
   *  propagate_interval and propagate_nan_pred.
   *
   *  One-way: if rhs carries no predicate, any existing entry already
   *  recorded for lhs is left in place rather than cleared. This is
   *  harmless under SSA, where each assignment gives lhs a fresh AST
   *  with no prior entry of its own, but callers reusing an AST across
   *  more than one assignment should not assume this clears stale
   *  metadata. */
  void propagate_neg_zero_pred(smt_astt lhs, smt_astt rhs);

  /** Re-attach inner's negative-zero predicate (if any) to outer, guarded
   *  by `guard` (the condition under which outer actually evaluates to
   *  inner). Must be used whenever a term that may carry negative-zero
   *  metadata is wrapped in a further SMT term such as an ite -- e.g.
   *  encode_ieee_div's div-by-zero selection -- since the metadata map is
   *  keyed by AST pointer and the wrapper is a different pointer from
   *  inner, so a lookup on the wrapper alone would silently miss it. */
  void propagate_neg_zero_through_ite(
    smt_astt outer,
    smt_astt inner,
    smt_astt guard);

  /** The value of an operation whose exact real result is `exact`: a fresh
   *  real within the rounding enclosure of the subnormal-flushed `exact`, of
   *  the same sign, and equal to it when it is zero, the value of one of
   *  `operands` (negated or not), or an integer in the significand range;
   *  past the overflow threshold, ±infinity or ±max_normal.
   *  `exact_is_int` (may be nullptr) implies that `exact` is an integer.
   *  `is_sum` marks a sum or difference. It is representable when it is no
   *  larger in magnitude than either operand (Sterbenz), and when both
   *  operands are multiples of 2^-10 and `exact` is small enough that its
   *  multiple of 2^-10 fits the significand, as for 0.5 + 1.
   *  `pow2_scale` marks a product or quotient with a constant power of two:
   *  scaling a double by 2^k only moves its exponent, so a result in the
   *  normal range is representable. `x + x` is such a scaling.
   *  `pos_inf`/`neg_inf` (may be nullptr) force an infinite result, for an
   *  infinite operand, which the sentinel encoding does not carry into
   *  `exact`. */
  smt_astt round_to_format(
    smt_astt exact,
    smt_astt exact_is_int,
    std::initializer_list<smt_astt> operands,
    const floatbv_type2t &fbv_type,
    const expr2tc &rounding_mode,
    smt_astt pos_inf = nullptr,
    smt_astt neg_inf = nullptr,
    bool is_sum = false,
    bool pow2_scale = false);

  /** True iff x > max_normal (positive infinity in the real-arithmetic
   * encoding). */
  smt_astt is_pos_inf_real(smt_astt x, const floatbv_type2t &fbv_type) const;

  /** Widen [lo, hi] to hold zero, which mk_subnormal_flush may produce, and
   *  `result`, which overflow may move past the operand-derived bounds. */
  std::pair<smt_astt, smt_astt>
  widen_to_result(smt_astt lo, smt_astt hi, smt_astt result);

  /** Interval-lifted enclosure helper for the nearest modes (RNE, and RNA,
   *  which has the same bound).
   *  Input: exact real result and pre-computed interval endpoints [lo_r, hi_r].
   *  `tag` is inserted into the names of the fresh endpoint variables.
   *  Returns {ra_lo, ra_hi} for storage in the interval map. */
  std::pair<smt_astt, smt_astt> apply_ieee754_nearest_enclosure(
    smt_astt real_result,
    smt_astt lo_r,
    smt_astt hi_r,
    const floatbv_type2t &fbv_type,
    const std::string &tag);

  /** Interval-lifted RUP enclosure helper (round-to-plus-infinity). */
  std::pair<smt_astt, smt_astt> apply_ieee754_rup_enclosure(
    smt_astt real_result,
    smt_astt lo_r,
    smt_astt hi_r,
    const floatbv_type2t &fbv_type);

  /** Interval-lifted RDN enclosure helper (round-to-minus-infinity). */
  std::pair<smt_astt, smt_astt> apply_ieee754_rdn_enclosure(
    smt_astt real_result,
    smt_astt lo_r,
    smt_astt hi_r,
    const floatbv_type2t &fbv_type);

  /** Interval-lifted RTZ enclosure helper (round-to-zero / truncation). */
  std::pair<smt_astt, smt_astt> apply_ieee754_rtz_enclosure(
    smt_astt real_result,
    smt_astt lo_r,
    smt_astt hi_r,
    const floatbv_type2t &fbv_type);

private:
  smt_solver_baset *ctx;

  /** Map from exact-real-result AST pointer to its enclosure interval.
   *  Keyed by pointer identity (SSA variables are hash-consed in smt_cache).
   *  Missing entries fall back to the point interval {t, t}. */
  std::unordered_map<const smt_ast *, ra_interval_t> ir_ra_interval_map;

  /** Map from AST pointer to its NaN predicate (a boolean SMT term that is
   *  true iff the value is NaN): for results that may be NaN, nondet floats,
   *  and every float symbol, struct member and array element, whose
   *  predicate comes from its value (carry_nan_in_value). */
  std::unordered_map<const smt_ast *, smt_astt> ir_ieee_nan_map;

  /** Each wrapper made by carry_nan_in_value, mapped to the value it wraps
   *  and the context level it was made at. */
  std::unordered_map<smt_astt, std::pair<smt_astt, unsigned>> nan_payload;

  /** An operation's exact real value, whether its operands make that value
   *  meaningful (finite, no zero divisor), the fraction width it is rounded
   *  to, and the context level. */
  struct roundingt
  {
    smt_astt exact;
    smt_astt defined;
    unsigned fraction;
    unsigned level;
  };

  /** Each result of a binary operation, and each variable assigned one. */
  std::unordered_map<smt_astt, roundingt> rounded_from;

  /** Record `result` as the rounding of `exact`, the exact value of an
   *  operation on `side1` and `side2`. `defined` is false where the operation
   *  has no real value on finite operands. */
  void record_rounding(
    smt_astt result,
    smt_astt exact,
    smt_astt defined,
    smt_astt side1,
    smt_astt side2,
    const floatbv_type2t &fbv_type);

  /** True iff x is neither infinite nor NaN. */
  smt_astt is_finite_real(smt_astt x, const floatbv_type2t &fbv_type) const;

  /** 2 * inf sentinel + 1/3: above the infinity sentinel, which single and
   *  double results saturate to, and not dyadic, unlike any float value. */
  smt_astt nan_sentinel() const;

  /** -(2 * inf sentinel + 2/3): stands for -0.0 in memory, and like
   *  nan_sentinel unlike any float value. */
  smt_astt neg_zero_sentinel() const;

  /** Map from AST pointer to its negative-zero predicate (a boolean SMT
   *  term that is true iff the value stands for IEEE 754 -0.0). Predicates
   *  originate when a negative subnormal-range result is flushed to zero
   *  (smt_solver_baset::mk_subnormal_flush) and when a literal
   *  negative-zero float constant is converted
   *  (smt_solver_baset::convert_terminal's constant_floatbv_id case), and
   *  when a struct member or array element is read (carry_nan_in_value), and
   *  may subsequently be propagated through assignments or wrapper terms;
   *  an absent entry means that no negative-zero metadata is recorded for
   *  the value.
   *
   *  Lifetime: keyed on raw AST pointers and never pruned, but
   *  smt_solver_baset::pop_ctx() deletes every AST created since the
   *  matching push_ctx(). A pop can therefore leave both a key and its
   *  stored predicate value dangling; a later lookup that hits such an
   *  entry would hand a freed AST to a consumer. This exposure predates
   *  this map (ir_ieee_nan_map above has the same shape and is subject
   *  to the same limitation) and is not specific to negative-zero
   *  tracking, but is noted here since this map's population grows with
   *  every literal negative-zero constant converted. */
  std::unordered_map<const smt_ast *, smt_astt> ir_ieee_neg_zero_map;

  /** Set of symbol names that have already received integer range assertions,
   *  preventing duplicate constraints for the same SSA variable. */
  std::unordered_set<std::string> ir_ieee_ranged_syms;

  /** Store combine_nan_preds(get_nan_pred(s1), get_nan_pred(s2)) on result.
   *  No-op if neither operand has a known NaN predicate. */
  void store_combined_nan_pred(smt_astt result, smt_astt s1, smt_astt s2);

  /** |x|. */
  smt_astt abs_real(smt_astt x) const;

  /** Returns the max-normal threshold for the given float precision. */
  smt_astt get_max_normal_real(const floatbv_type2t &fbv_type) const;

  /** Returns the min-normal threshold for the given float precision. */
  smt_astt get_min_normal_real(const floatbv_type2t &fbv_type) const;

  /** True iff x < −max_normal (negative infinity in the real-arithmetic
   * encoding). */
  smt_astt is_neg_inf_real(smt_astt x, const floatbv_type2t &fbv_type) const;

  /** True iff |x| > max_normal (either sign of infinity). */
  smt_astt is_inf_real(smt_astt x, const floatbv_type2t &fbv_type) const;

  /** `rounded`, or the overflow value of `exact` in format `to` under `rm`:
   *  ±infinity, or ±max_normal for a directed mode toward zero. `to_pos_inf`
   *  and `to_neg_inf` force an infinite result. */
  smt_astt saturate(
    smt_astt exact,
    smt_astt rounded,
    const floatbv_type2t &to,
    const expr2tc &rm,
    smt_astt to_pos_inf,
    smt_astt to_neg_inf);
};

#endif /* SOLVERS_SMT_FP_IR_IEEE_CONV_H_ */
