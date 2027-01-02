/// \file
/// Interval Domain

#ifndef CPROVER_ANALYSES_INTERVAL_DOMAIN_H
#define CPROVER_ANALYSES_INTERVAL_DOMAIN_H

#include <goto-programs/abstract-interpretation/ai.h>
#include <goto-programs/abstract-interpretation/interval_template.h>
#include <goto-programs/abstract-interpretation/wrapped_interval.h>
#include <boost/serialization/nvp.hpp>
#include <util/arith/ieee_float.h>
#include <irep2/irep2_utils.h>
#include <util/arith/mp_arith.h>
#include <util/base/threeval.h>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <variant>

/**
 * @brief Trivial, conjunctive interval domain for both float
 *        and integers. The categorization 'float' and 'integers'
 *        is done by is_int and is_float.
 */
class interval_domaint : public ai_domain_baset
{
public:
  using integer_intervalt = interval_templatet<BigInt>;
  using real_intervalt =
    interval_templatet<boost::multiprecision::cpp_bin_float_100>;

  using interval = std::variant<
    std::shared_ptr<integer_intervalt>,
    std::shared_ptr<real_intervalt>,
    std::shared_ptr<wrapped_interval>>;

  // Map of variables into intervals.
  // If a key does not exist then imply the TOP interval.
  // If a key exists then the shared_ptr must point to a valid place
  using interval_map = std::unordered_map<irep_idt, interval, irep_id_hash>;

  interval_domaint() : bottom(true)
  {
  }

  void transform(
    goto_programt::const_targett from,
    goto_programt::const_targett to,
    ai_baset &ai,
    const namespacet &ns) final;

  void output(std::ostream &out) const override;

  static void set_options(const optionst &options);

  void dump() const;

  // TODO: Add options for ai.h
  // Extensions
  static bool enable_interval_arithmetic;         /// Enable simplification for
                                                  /// arithmetic operators
  static bool enable_interval_bitwise_arithmetic; /// Enable simplification for
                                                  /// bitwise operations
  static bool enable_modular_intervals; /// Make a modular operation after every
                                        /// assignment
  static bool enable_assertion_simplification; /// Simplify condition and
                                               /// assertions with the intervals
  static bool
    enable_contraction_for_abstract_states; /// Use contractor for <= operations
  static bool
    enable_wrapped_intervals; /// Enabled wrapped intervals (disables Integers)
  static bool enable_real_intervals; /// Enable real (floating-point) intervals
  static bool enable_assume_asserts; /// Asserts are propagates as assumptions
  static bool skip_user_assertions;  /// --no-assertions
  static bool enable_eval_assumptions; /// Try to evaluate in a guard in a TVT
                                       /// to accelerate bottoms
  static bool enable_ibex_contractor;  /// Use ibex contractor
  static bool keep_checked_arithmetic; /// Overflow or shift checks are on

  /// When set, the transformer skips any instruction whose
  /// `inductive_step_instruction` flag is true. Used by the post-k-induction
  /// loop-bounds pass: havoc'd assignments and entry-condition assumes that
  /// k-induction emitted before each loop head are made transparent, so the
  /// fixpoint at the loop head matches the bounds at the *original* loop
  /// head (before k-induction's transformation). The bounds are then a sound
  /// inductive hypothesis to assume right after the havoc.
  ///
  /// thread_local so a future threaded --k-induction-parallel can run
  /// concurrent interval analyses without one transformer's "skip" leaking
  /// into another's. Always toggled via scoped_skip_inductive
  /// (interval_analysis.cpp), which save-and-restores the prior value so
  /// an exception or a nested call cannot leave it stuck.
  static thread_local bool skip_inductive_step_instructions;
  // Widening options
  static unsigned
    fixpoint_limit; /// Sets a limit for number of iterations before widening
  /// Value of return_changes from which a join is widened. Far above
  /// fixpoint_limit by default, as few of the calls that return are recursive.
  static unsigned return_limit;
  /// Value of return_changes from which a recursive call is widened without
  /// widening_extrapolate. Each change nests a fixpoint per function in the
  /// call cycle, so it bounds the memory the analysis takes.
  static constexpr unsigned recursion_limit = 1000;
  static bool widening_under_approximate_bound; /// Whether to considers
                                                /// overflows for Integers
  static bool widening_extrapolate; /// Extrapolate bound to infinity based on
                                    /// previous iteration
  static bool widening_narrowing;   /// Interpolate bound back after fixpoint

  /// Eval whether a boolean expression is always true, always false, or either
  /// (for the current state)
  static tvt
  eval_boolean_expression(const expr2tc &cond, const interval_domaint &id);

protected:
  /**
   * Sets *this to the mathematical join between the two domains. This can be
   * thought of as an abstract version of union; *this is increased so that it
   * contains all of the values that are represented by b as well as its
   * original intervals. The result is an overapproximation, for example:
   * "[0,1]".join("[3,4]") --> "[0,4]" includes 2 which isn't in [0,1] or [3,4].
   *
   *          Join is used in several places, the most significant being
   *          merge, which uses it to bring together two different paths
   *          of analysis.
   * @param b: The interval domain, b, to join to this domain.
   * @return True if the join increases the set represented by *this, False if
   *   there is no change.
   */
  bool join(
    const interval_domaint &b,
    const goto_programt::const_targett &from,
    const goto_programt::const_targett &to);

public:
  bool merge(
    const interval_domaint &b,
    goto_programt::const_targett from,
    goto_programt::const_targett to)
  {
    const bool result = join(b, from, to);
    copied = false;
    return result;
  }

  void clear_state()
  {
    intervals = get_empty();
    // get_empty() is shared: the next write must copy it first.
    copied = false;
  }

  // no states
  void make_bottom() final
  {
    clear_state();
    bottom = true;
  }

  // all states
  void make_top() final
  {
    clear_state();
    bottom = false;
  }

  void make_entry() final
  {
    make_top();
  }

  bool is_bottom() const final
  {
    return bottom;
  }

  bool is_top() const final
  {
    return !bottom && intervals->empty();
  }

  /**
   * @brief Creates an expression with the intervals found for the given symbol
   *
   * For example, if given a symbol expression with the variable 'FOO'.
   * If at the current abstract state the interval for it is of: [2, 42]
   *
   * This would return an expression of the form: AND (>= FOO 2) (<= FOO 42)
   *
   * If top, it will return a true expr.
   * If bottom, it will return a false expr.
   *
   * @param symbol to construct the interval
   * @return expr2tc
   */
  expr2tc make_expression(const expr2tc &symbol) const;

  /**
   * @brief Adds a restriction over all intervals.
   *
   * Do not mistake this by an ASSUME instruction! This can take any type of
   * expression!
   */
  void assume(const expr2tc &);

  /// Under --interval-analysis-assume-asserts, narrows the state to the guard
  /// of \p assertion, unless symex will not check it.
  void assume_assertion(
    const goto_programt::instructiont &assertion,
    const ai_baset &ai);

  /**
   * @brief Updates the interval state based on a single goto-program
   * instruction.
   *
   * Handles ASSIGN, ASSUME, DECL, DEAD and FUNCTION_CALL without requiring an
   * ai_baset reference.
   * Intended for online use during symbolic execution (default guard pruning;
   * disable guard with --no-interval-symex-guard; assertion pruning via
   * --interval-symex-assert).
   * @param from: iterator to the instruction to process
   */
  void process_instruction(goto_programt::const_targett from);

  /// Join the domain recorded when another symex path was parked into this
  /// one, over every variable: a path narrows intervals by ASSUME as well as
  /// by assignment, so joining only the phi-assigned variables is unsound.
  void join_snapshot(const std::shared_ptr<interval_map> &snapshot);

  /**
   * @brief Recursively explores an Expression until it reaches a symbol, then
   * removes it from the int_map whatever the symbol's type
   *
   * TODO: There are a lot of expressions that are not supported
   * TODO: A utility function that recursively extracts all the symbols of an
   * expr would be very useful
   * @param expr
   */
  void havoc_rec(const expr2tc &expr);
  void restore_unwritten(
    goto_programt::const_targett call,
    const irep_idt &callee,
    const ai_baset &ai);
  /// Forgets what a write to the lvalue \p target may change, through a
  /// pointer as havoc_through_pointer does.
  void havoc_target(const expr2tc &target, const ai_baset *ai = nullptr);
  void havoc_arguments(const irep_idt &function_id, const namespacet &ns);
  /// Binds each parameter of the function @p call enters to its argument.
  void assign_call_parameters(const code_function_call2t &call);
  void apply_return(goto_programt::const_targett call, const ai_baset &ai);

  /// Forget what a body-less call that symex models may write through its
  /// pointer arguments (#8083).
  void havoc_written_arguments(
    const code_function_call2t &call,
    const ai_baset *ai = nullptr);

  /// Forgets what a write through an unknown pointer may change: what \p ai
  /// found address-taken, or everything without it.
  void havoc_through_pointer(const ai_baset *ai);

  /// Havoc the variable @p arg points into; false when that is unknown and
  /// @p arg, a pointer or @p any_type, may still have been written through.
  bool havoc_pointee(const expr2tc &arg, bool any_type);

  /**
   * @brief Uses the abstract state to simplify a given expression using
   * context- specific information.
   * @param parameters: The expression to simplify.
   * @return A simplified version of the expression.
   *
   * This implementation is aimed at reducing assertions to true, particularly
   * range checks for arrays and other bounds checks.
   *
   * Rather than work with the various kinds of exprt directly, we use assume,
   * join and is_bottom.  It is sufficient for the use case and avoids
   * duplicating functionality that is in assume anyway.
   *
   * As some expressions (1<=a && a<=2) can be represented exactly as intervals
   * and some can't (a<1 || a>2), the way these operations are used varies
   * depending on the structure of the expression to try to give the best
   * results. For example negating a disjunction makes it easier for assume to
   * handle.
   */
  bool ai_simplify(expr2tc &condition, const namespacet &ns) const override;

  std::shared_ptr<interval_map> intervals;
  bool copied = false;
  /// Times a join that closes a cycle changed this state; widening waits for
  /// fixpoint_limit of them, so a variable with few values keeps its bounds.
  unsigned cycle_changes = 0;
  /// Whether this state crossed a recursive call, into the callee or back.
  bool on_call_cycle = false;

  /// Times a join where a call returns, or without widening_extrapolate a
  /// recursive call enters or returns, changed this state.
  unsigned return_changes = 0;

  static std::shared_ptr<interval_map> get_empty()
  {
    static std::shared_ptr<interval_map> map = std::make_shared<interval_map>();
    return map;
  }
  void copy_if_needed()
  {
    if (copied)
      return;
    std::shared_ptr<interval_map> cpy = std::make_shared<interval_map>();
    *cpy = *intervals;
    intervals = std::move(cpy);
    copied = true;
  }

protected:
  // Abstract state information
  /// Is this state a bottom. I.e., there is a contradiction between an
  /// assignment and an assume
  bool bottom;

  /**
   * @brief Recursively explores intervals of an assume expression
   *
   * This is the entry-point of the function, it does the following:
   * 1. If the current negation flag is set. Then the operator is inverted (e.g.
   * lower becomes greater_eq)
   * 2. For if2t and or2t... de morgan is applied and this function is called
   * again for its operands
   *
   * @param expr
   * @param negation sets whether the current expr is a negation
   */
  void assume_rec(const expr2tc &expr, bool negation = false);

  /**
   * @brief Recursively explores intervals over a comparation expression,
   * inserting them into int_map
   *
   * @param lhs
   * @param id
   * @param rhs
   */
  void assume_rec(const expr2tc &lhs, expr2t::expr_ids id, const expr2tc &rhs);

  /// Assumes symbol != value when value is a constant at an end of the range of
  /// symbol.
  void exclude_endpoint(const expr2tc &symbol, const expr2tc &value);

  /// Narrows the operands of \p op to where op does not overflow its type.
  void assume_no_overflow(const expr2tc &op);

  /**
   * @brief Computes an assignment expression.
   *
   * This recomputes the interval of the LHS to be of RHS, i.e. LHS == RHS.
   *
   * @param assignment
   * @param recursive Join the interval with the one the LHS has
   * @param ai The analysis, if a LHS that is no symbol may keep what
   *           havoc_target keeps
   */
  void assign(
    const expr2tc &assignment,
    bool recursive = false,
    const ai_baset *ai = nullptr);

  /**
   * @brief Applies LHS <= RHS and RHS <= LHS from assignment instructions
   *
   * This is separate from the usual assume_rec as LHS symbol may be inside RHS
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param lhs
   * @param rhs
   */
  template <class Interval>
  void apply_assignment(const expr2tc &lhs, const expr2tc &rhs, bool recursive);

  /**
   * @brief Applies Extrapolation widening algorithm
   *
   * Given two intervals: (a0, b0) (before the computation) and (a1, b1) (after
   * the computation): The objective of the extrapolation is to accelerate the
   * convergence at the cost of precision
   *
   * Example:
   * int i = 0;
   * while(i < 10)
   *  i++;  <--- what is the interval for i before the increment?
   *
   * Computing the interval of sum would need 11 iterations to arrive to [0,9],
   * it 1 = [0,0]
   * it 2 = [0,1]
   * it 3 = [0,2]
   * ...
   * it 10 = [0,9]
   * it 11 = [0,9] fixpoint
   *
   * By extrapolating, we can arrive at [0, +inf] in two iterations.
   * it 1 = [0,0]
   * it 2 = [0,1] => [0, inf]
   * it 3 = [0,inf] fixpoint
   *
   * Widening((a0,b0), (a1,b1)) = (a1 < a0 ? -infinity : a0, b1 > b0 ? infinity
   * : b0 )
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param lhs
   * @param rhs
   */
  template <class Interval>
  Interval
  extrapolate_intervals(const Interval &before, const Interval &after) const;

  /**
   * @brief Applies  LHS < RHS
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param lhs
   * @param rhs
   * @param less_than_equal if operation should be <=
   */
  template <class Interval>
  void apply_assume_less(const expr2tc &lhs, const expr2tc &rhs);

  /**
   * @brief Applies symbol = truth
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param symbol
   * @param negation
   */
  template <class Interval>
  void apply_assume_symbol_truth(const symbol2t &sym, bool is_false);

  /**
   * @brief Generates interval with [min, max] of type `t`
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param t
   * @return Interval the returned interval is either [min, max] or (-infinity,
   * infinity)
   */
  template <class Interval>
  Interval generate_modular_interval(const type2tc &t) const;

  /// Bring an interval computed over unbounded integers back into the range
  /// of the bitvector type `t`, as the solver's modular arithmetic would.
  template <class Interval>
  Interval wrap_to_type(const Interval &i, const type2tc &t) const;

public:
  /**
   * @brief Get the interval for expression
   *
   * This computes the interval of a given expression and returns it
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param e
   * @return Interval
   */
  template <class Interval>
  Interval get_interval(const expr2tc &e) const;

  /**
   * @brief Get the interval from symbol object or top
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param sym
   * @return Interval
   */
  template <class Interval>
  Interval get_interval_from_symbol(const symbol2t &sym) const;

  template <size_t Index, class Interval>
  Interval get_interval_from_variant(const symbol2t &sym) const;

  template <class Interval>
  bool join_intervals(
    const std::shared_ptr<Interval> &after,
    std::shared_ptr<Interval> &dst,
    bool can_extrapolate) const;

  /**
   * @brief Get the interval from constant expression
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param sym
   * @return Interval
   */
  template <class Interval>
  Interval get_interval_from_const(const expr2tc &sym) const;

  template <class Interval>
  Interval
  get_interval_from_typecast(const typecast2t &cast, Interval result) const;

  /// The values of \p cast, whose operand has the values \p from: exact for
  /// integers and booleans, unless they wrap around to more than one range.
  integer_intervalt cast_integer_interval(
    const integer_intervalt &from,
    const typecast2t &cast) const;

  template <class Interval>
  Interval get_top_interval_from_expr(const expr2tc &sym) const;

  template <class Interval>
  bool is_mapped(const symbol2t &sym) const;

  template <class Interval>
  expr2tc make_expression_helper(const expr2tc &symbol) const;

  template <class Interval>
  expr2tc make_expression_value(
    const Interval &interval,
    const type2tc &type,
    bool upper) const;

protected:
  template <class IntervalMap>
  bool join(
    IntervalMap &new_map,
    const IntervalMap &previous_map,
    bool is_guard_instruction = true);

  /**
   * @brief Sets new interval for symbol
   *
   * @tparam Interval interval template specialization (Integers, Reals)
   * @param sym
   * @param value
   */
  template <class Interval>
  void update_symbol_interval(const symbol2t &sym, const Interval &value);

  template <size_t Index, class Interval>
  void update_symbol_from_variant(const symbol2t &sym, const Interval &value);
};

#endif // CPROVER_ANALYSES_INTERVAL_DOMAIN_H
