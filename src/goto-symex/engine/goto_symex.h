#ifndef CPROVER_GOTO_SYMEX_GOTO_SYMEX_H
#define CPROVER_GOTO_SYMEX_GOTO_SYMEX_H

#include <goto-programs/goto_functions.h>
#include <util/base/threeval.h>
#include <goto-programs/abstract-interpretation/interval_domain.h>
#include <goto-symex/state/goto_symex_state.h>
#include <goto-symex/equation/symex_target.h>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <pointer-analysis/dereference.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <util/config/options.h>
#include <util/expr/simplify_assumptions.h>
#include <util/irep/std_types.h>

class reachability_treet; // Forward dec
class execution_statet;   // Forward dec
class printf_formattert;

// Thrown by symex when the inductive step encounters a construct it cannot
// soundly encode (recursion, threads, function-pointer calls). The thrower
// also sets `disable-inductive-step` so the strategy layer downgrades the
// result to UNKNOWN; the throw short-circuits the rest of symex.
class inductive_step_disabled_exceptiont
{
public:
  explicit inductive_step_disabled_exceptiont(std::string r)
    : reason(std::move(r))
  {
  }
  std::string reason;
};

/**
 *  Primary symbolic execution class.
 *  Interprets GOTO functions: it rewrites assignments and operations into the
 *  form the symex target accepts, and maintains the renaming, call stacks and
 *  pointer tracking, whose state lives mostly in other objects.
 */

class goto_symext
{
public:
  /**
   *  @param _ns Namespace to look symbols up in.
   *  @param _new_context Context that receives the symbols symex creates.
   *  @param goto_functions GOTO functions to execute.
   *  @param _target Symex target that steps are recorded into.
   *  @param opts Options to run with.
   */
  goto_symext(
    const namespacet &_ns,
    contextt &_new_context,
    const goto_functionst &goto_functions,
    std::shared_ptr<symex_targett> _target,
    optionst &opts);
  goto_symext(const goto_symext &sym);
  goto_symext &operator=(const goto_symext &sym);

  // Types

  /** Record of a dynamically allocated object. */
  class allocated_obj
  {
  public:
    allocated_obj(
      const expr2tc &s,
      const guard2tc &g,
      const bool a,
      const std::string n)
      : obj(s), alloc_guard(g), auto_deallocd(a), name(n)
    {
    }
    /** The pointer that was allocated. Must have pointer type. */
    expr2tc obj;
    /** Guard when the allocation occurred. */
    guard2tc alloc_guard;
    /** Whether the object is deallocated automatically, as alloca's are. */
    bool auto_deallocd;
    /** The object name */
    std::string name;
  };

  friend class symex_dereference_statet;
  friend class bmct;
  friend class reachability_treet;

  typedef goto_symex_statet statet;

  /**
   *  Outcome of symbolic execution, as the BMC class needs it: the symex
   *  target, which holds the equation, the number of claims, and how many of
   *  them remain to be solved.
   */
  class symex_resultt
  {
  public:
    symex_resultt(
      std::shared_ptr<symex_targett> t,
      unsigned int claims,
      unsigned int remain,
      unsigned int simplified,
      unsigned int truncations = 0)
      : target(std::move(t)),
        total_claims(claims),
        remaining_claims(remain),
        simplified_claims(simplified),
        bounded_loop_truncations(truncations) {};
    std::shared_ptr<symex_targett> target;
    unsigned int total_claims;
    unsigned int remaining_claims;
    unsigned int simplified_claims;
    unsigned int bounded_loop_truncations;
  };

  /**
   *  Return the symbol for goto guards.
   *  It names the truth of the guard on a GOTO jump; assertions and other steps
   *  refer to the guard through it.
   *  @return Symbol expression naming the guard
   */
  expr2tc guard_identifier()
  {
    return symbol2tc(
      get_bool_type(),
      id2string(guard_identifier_s),
      symbol_renaming_level::level1,
      0,
      0,
      cur_state->top().level1.thread_id,
      0);
  };

  // Methods

  /**
   *  Rewrite an expression onto the canonical basis of its copy chains:
   *  every L2 symbol with an entry in copy_definitions is replaced by
   *  the value it was assigned, and a cast of a choice of constants,
   *  or arithmetic on one, by the choice of the results. Used by
   *  path-guard subsumption to compare branch conditions from different
   *  scopes structurally; the result is for comparison only and is never
   *  fed back into the symex state or the SSA equation.
   *  @param expr Expression to rewrite; modified in place.
   *  @return true if any substitution was made.
   */
  bool chase_copies(expr2tc &expr) const;

  /**
   *  Replace each ordered comparison of a choice of constants with a constant
   *  in @p expr, such as `(c ? 5 : -1) > 0`, by the condition it amounts to.
   *  For comparison only, like chase_copies.
   *  @return true if any was replaced.
   */
  static bool fold_choice_tests(expr2tc &expr);

  /**
   *  Whether the accumulated path guard already decides a branch
   *  condition: TV_TRUE when a conjunct matches it, TV_FALSE when one
   *  matches its negation, TV_UNKNOWN otherwise. See symex_goto.cpp
   *  for the matching discipline.
   */
  tvt::tv_enumt path_guard_decides(
    const expr2tc &new_guard,
    bool already_false,
    bool already_true);

  /**
   *  Remember a guard generation's defining condition for
   *  path_guard_decides.
   */
  void record_guard_definition(const expr2tc &guard_expr, const expr2tc &rhs);

  /**
   *  \p cond with the guard symbols its connectives join replaced by what
   *  they stand for. Paths merged at a label leave such a disjunction. At most
   *  \p budget nodes are visited; the rest keep their symbols.
   */
  expr2tc expand_guard_symbols(const expr2tc &cond, size_t &budget) const;

  /**
   *  Pass \p visit each branch condition among the latest conjuncts of the
   *  path guard, with guard symbols replaced by what they stand for.
   */
  void for_each_path_condition(
    const std::function<void(const expr2tc &)> &visit) const;

  /** Remember that \p condition holds from here on, wherever the current
   *  path guard is a prefix of the path guard then. */
  void record_assumed_condition(const expr2tc &condition);

  /** The branch conditions of the path guard as simplifier assumptions. */
  simplify_assumptions::sourcet path_conditions() const
  {
    return [this](const simplify_assumptions::visitort &visit) {
      for_each_path_condition([this, &visit](const expr2tc &cond) {
        expr2tc canonical = cond;
        chase_copies(canonical);
        visit(canonical);
        if (fold_choice_tests(canonical))
          visit(canonical);
      });
    };
  }

  /** What path_conditions() states conditions over: copies resolved. */
  simplify_assumptions::canonicalt canonicaliser() const
  {
    return [this](expr2tc &e) { chase_copies(e); };
  }

  /**
   *  A path-guard conjunct rewritten onto the canonical basis
   *  path_guard_decides compares on.
   */
  expr2tc rewrite_conjunct(const expr2tc &conjunct);

  /** Rewritten conjunct -> position of the first conjunct rewriting to it. */
  using conjunct_indext = persistent_map<expr2tc, size_t, irep2_hash>;

  /**
   *  The conjunct index of @p guard, which must not be true. Extends the
   *  index of the longest prefix already in guard_prefix_index.
   */
  conjunct_indext prefix_index(const guard2tc &guard);

  /**
   *  Record a copy chain for chase_copies after an unconditional
   *  assignment, when the rhs is a stable value: a (possibly
   *  typecast) L2 symbol, or a pure bitvector computation or
   *  condition over such leaves. The rhs is canonicalized through
   *  existing chains first, kept as it is if the canonical form exceeds
   *  max_copy_definition_nodes, and dropped if it exceeds that itself.
   *  @param renamed_lhs L2 symbol generation just assigned.
   *  @param rhs Renamed, simplified assignment rhs.
   */
  void record_copy_definition(const expr2tc &renamed_lhs, const expr2tc &rhs);

  /**
   *  record_copy_definition for a phi of @p renamed_lhs that is a condition or
   *  chooses between constants, as a status code set in both arms of an `if`
   *  does, with its guard symbols replaced by what they stand for.
   */
  void record_phi_definition(const expr2tc &renamed_lhs, const expr2tc &rhs);

  /** If the assignment stores one byte of a pointer that names its object into
   *  a byte array, remember it for restore_stored_pointers. */
  void
  record_stored_pointer_byte(const expr2tc &renamed_lhs, const expr2tc &rhs);
  bool substitute_stored_bytes(expr2tc &e) const;
  using restored_mapt = std::unordered_map<const expr2t *, expr2tc>;
  /** @p e with each concatenation that reads back all bytes of a pointer
   *  replaced by the pointer's bits. @p restored holds the nodes visited. */
  expr2tc
  restore_stored_pointers(const expr2tc &e, restored_mapt &restored) const;

  /** Create a symex result for this run. */
  goto_symext::symex_resultt get_symex_result();

  /**
   *  Symbolically execute one instruction.
   *  Performs some renaming and dereferencing, then dispatches on the kind of
   *  instruction. execution_statet overrides this to handle threading.
   *  @param art Reachability tree we're working with.
   */
  virtual void symex_step(reachability_treet &art);

  /**
   *  Assert, at the end of a program run, that dynamic memory was freed.
   */
  virtual void add_memory_leak_checks();

protected:
  /**
   *  Simplify an expression, unless --no-simplify is set.
   *  @param expr Expression to simplify, in place.
   */
  virtual void do_simplify(expr2tc &expr);

  /**
   *  The guard a branch decision is read from.
   *  `is_false`/`is_true` are syntactic, so they hold only once the guard is
   *  folded to a literal, and `do_simplify` is a no-op under --no-simplify.
   *  Returns an unconditionally simplified copy under that flag, so a bounded
   *  loop can still be seen to exit, and `guard` untouched otherwise.
   *  @param guard The renamed branch guard.
   */
  expr2tc branch_decision_guard(const expr2tc &guard) const;

  /**
   *  Dereference an expression.
   *  Replaces each dereference within expr with an if-then-else chain over the
   *  objects that value set tracking says it may point at.
   *  @param expr Expression to eliminate dereferences from.
   *  @param mode The dereference mode.
   *  @param block_assertions Suppress the pointer-safety claims this
   *         dereference would otherwise record.
   */
  void dereference(
    expr2tc &expr,
    dereferencet::modet mode,
    bool block_assertions = false);

  // symex

  /**
   *  Perform the current GOTO instruction.
   *  Besides choosing the path to follow, this updates the unwinding count of a
   *  loop and records the merge state of each path taken later.
   *  @param old_guard Branch guard, dereferenced but not yet L2-renamed
   *                   (symex_goto renames it itself).
   */
  virtual void symex_goto(const expr2tc &old_guard);

  /**
   *  Hook called when a step parks a merge_statet snapshot for a deferred
   *  merge: a GOTO parks its sibling arm, a RETURN its continuation at
   *  end_of_function. execution_statet records a reference to that path in
   *  last_transition, so that it can preserve the path across a context switch
   *  without scanning merge_state_map. No-op for non-concurrent symex.
   */
  virtual void record_parked_path(
    goto_programt::const_targett /*target*/,
    statet::merge_state_listt::iterator /*parked*/)
  {
  }

  /**
   *  Interpret a RETURN instruction.
   *  @param code The return statement.
   */
  void symex_return(const expr2tc &code);
  void
  symex_witness_function_return(expr2tc ret_val, const irep_idt &call_line);
  bool symex_witness_function_enter(const irep_idt &call_line);
  void symex_witness_main_return();
  void symex_witness_branching(
    const expr2tc &old_guard,
    const expr2tc &new_guard,
    bool forward,
    bool &new_guard_true,
    bool &new_guard_false,
    const goto_programt::instructiont &instruction);
  void symex_witness_assert(
    expr2tc &new_expr,
    const std::string &msg,
    bool user_assertion);
  const std::vector<size_t> &
  witness_segments_at(waypoint::Type type, const irep_idt &line) const;
  expr2tc witness_segment_guard(size_t segment, const expr2tc &position);
  expr2tc witness_position() const;
  expr2tc witness_target_guard(
    const locationt &loc,
    const expr2tc &position,
    bool return_statement = false);
  expr2tc witness_assert_target_guard(
    const std::string &msg,
    bool application_assertion,
    const expr2tc &position);
  void advance_witness_position(size_t segment, const expr2tc &position);

  /**
   *  Interpret an OTHER instruction, e.g. free, C++ delete, printf or inline
   *  asm.
   */
  void symex_other(const expr2tc &code);

  /**
   *  Interpret a DECL instruction.
   *  Makes the variable live in the current frame. A re-declaration gets a new
   *  level 1 instance, unless no pointer can tell it from the previous one
   *  (#9150).
   */
  virtual void symex_decl(const expr2tc &code);

  /**
   *  Interpret a DEAD instruction.
   *  Ends the variable's lifetime: drops it from the frame's live locals and
   *  from value set tracking.
   */
  void symex_dead(const expr2tc &code);

  /** True when either stack limit is on. The DECL, DEAD and return sites must
   *  agree, or the accounting desynchronises from the frames. */
  bool stack_checks_enabled() const
  {
    return stack_limit > 0 || total_stack_limit > 0;
  }

  /**
   *  Account expr's storage against the current frame and claim that neither
   *  --stack-limit nor --total-stack-limit is exceeded.
   *  @param expr Expr whose type gives the storage to account for.
   *  @param subject Suffix naming what was being placed on the stack.
   */
  void check_stack_size(const expr2tc &expr, const std::string &subject = "");

  /** Interpret an ASSUME instruction. */
  void symex_assume();

  /** Interpret an ASSERT instruction. */
  void symex_assert();

public:
  /// The message of the claim an ASSERT instruction raises for itself, as
  /// opposed to a check symex raises while evaluating its guard.
  static std::string
  assertion_message(const namespacet &ns, const goto_programt::instructiont &i);

  /// Free what only symex reads, once a formula is built: the guard prefix
  /// index grows with every branching goto and would otherwise live through
  /// solving.
  void release_symex_caches()
  {
    guard_prefix_index.clear();
  }

protected:
  /**
   *  Under --smt-symex-assert, ask the solver whether a claim holds. A claim
   *  that holds becomes an assumption; a refuted one is recorded as a false
   *  assertion, so that the final formula yields a counterexample.
   *  @param expr Expression that must be checked.
   *  @param msg Textual message explaining assertion.
   *  @return True if the solver resolved the claim either way; false if it must
   *          still be asserted.
   */
  bool check_incremental(const expr2tc &expr, const std::string &msg);

  /**
   *  Claim that an expression holds wherever the current state guard does.
   *  Renames and simplifies the claim, and passes it to assertion() unless it
   *  is discharged here.
   *  @param expr Expression that must always be true.
   *  @param msg Textual message explaining assertion.
   *  @param user_assertion Whether the claim is an assertion in the program.
   */
  virtual void claim(
    const expr2tc &expr,
    const std::string &msg,
    bool user_assertion = false);

  /**
   *  Whether an earlier base case of this k-step run already violated the claim
   *  \p msg of the current instruction. The closing phases then neither assert
   *  it, which would keep them from ever holding, nor assume it, as it is
   *  false.
   */
  bool is_settled_violation(const std::string &msg) const;

  /**
   *  Record a verdict for the claim being symbolically executed.
   *  Used for claims symex discharges itself, so that they are reported once
   *  per run alongside the ones the solver discharges, rather than once per
   *  thread interleaving.
   *  @param msg Textual message explaining the claim.
   *  @param verdict Outcome to record.
   *  @param note How the verdict was reached, when it needs qualifying.
   */
  void record_property_verdict(
    const std::string &msg,
    property_verdictt verdict,
    const std::string &note = "");

  /**
   *  Record an assertion in the target, under the current state guard.
   *  @param assertion Renamed assertion that must be checked.
   *  @param msg Textual message explaining assertion.
   */
  virtual void assertion(const expr2tc &assertion, const std::string &msg);

  /// Lift `var == const` from an assume into the level2 constant
  /// propagator so subsequent renames of `var` substitute the constant
  /// directly. Called from symex_assume() after the assumption has been
  /// recorded into the SSA target, so the constraint itself is preserved
  /// and the lift only affects future renames.
  ///
  /// Peels outer typecasts (the C frontend wraps the equality as
  /// (bool)(int)(x == k) for __VERIFIER_assume-style intrinsics), matches
  /// `symbol == const` or `const == symbol`, and writes the constant into
  /// the level2 entry for the symbol via cur_state->assignment.
  ///
  /// Skips IEEE-754 zero constants: +0.0 and -0.0 compare equal under
  /// IEEE equality but have distinct bit patterns, so propagating either
  /// would silently fold signbit-sensitive code (1.0/x, copysign, bit
  /// reinterpretation) and mask real bugs.
  void propagate_assume_equality(const expr2tc &the_assumption);

  /**
   *  Record an assumption in the target, under the current state guard.
   *  @param assumption Expression assumed to be true.
   */
  virtual void assume(const expr2tc &assumption);

  /**
   *  Hold back the assume that ends a path at a Python assert (#8242).
   *  A later Python assert fails whether or not an earlier one ended the
   *  path, so only other claims need it; claim() emits it before them.
   *  Keeping it out of the equation until then spares each later
   *  assertion and guard check the earlier assertions' constraints.
   *  @param assumption The assert's condition.
   */
  virtual void defer_assumption(const expr2tc &assumption);

  /** Before a claim that needs them, emit every deferred assumption into
   *  the target equation. */
  void flush_deferred_assumptions();

  // gotos
  /**
   *  Merge converging states into the current state.
   *  A forward jump parks a snapshot of the state at its target. On reaching
   *  that target, phi_function joins the snapshots according to the truth of
   *  their guards.
   */
  void merge_gotos();

  /**
   *  Merge the value sets of a parked path into the current state's.
   *  @see merge_gotos
   *  @param merge_state Previously recorded merge snapshot to be merged in.
   */
  void merge_value_sets(const statet::merge_statet &merge_state);

  void merge_locality(const statet::merge_statet &merge_state);

  /** Record the online interval domain in a path being parked, so
   *  merge_interval_domain can join it back in (#8047). */
  void snapshot_interval_domain(statet::merge_statet &merge_state);

  /** Narrow the online interval domain by the condition under which a loop
   *  GOTO's continuing path proceeds; nothing when the GOTO always jumps,
   *  since that path is dead. Call after snapshot_interval_domain. */
  void assume_loop_continues(
    const goto_programt::instructiont &instruction,
    const expr2tc &guard,
    bool forward,
    bool always_jumps);

  /** Join a parked path's interval domain into the shared one; a path parked
   *  without a snapshot sends the domain to top. */
  void merge_interval_domain(const statet::merge_statet &merge_state);

  /**
   *  Join a parked path's snapshot into the active thread state.
   *  Each variable whose value differs between the two is assigned an
   *  if-then-else over the guards of the states being joined.
   *  @param merge_state Snapshot to be merged into the current state.
   */
  void phi_function(const statet::merge_statet &merge_state);

  /**
   *  Test whether a loop has reached its unwinding bound.
   *  @param source Program location of the loop's GOTO.
   *  @param unwind Number of unwinds that have already occurred.
   *  @return True if there is a bound and \p unwind has reached it.
   */
  bool get_unwind(const symex_targett::sourcet &source, const BigInt &unwind);

  /// The unwinding bound of \p loop: --unwindset, else the per-function
  /// bound, else max_unwind. 0 means unbounded.
  BigInt loop_unwind_bound(unsigned loop);

  /// Whether the inductive step may assume, rather than assert, the claim at
  /// the current pc. See inductive_claims.cpp.
  bool claim_is_induction_hypothesis();
  /// Whether the inductive step assumes the claim at the current pc after
  /// asserting it.
  bool claim_strengthens_inductive_step();
  /// Whether an earlier diagnostic pass of the inductive step failed to prove
  /// the claim \p msg at the current pc. Later passes neither check nor assume
  /// it.
  bool diagnosed_unproved(const std::string &msg) const;
  void setup_inductive_claims();
  void record_base_case_cut(unsigned loop);
  /// Notes, for --k-step-max-jump, a base case that --unwind cuts in a loop
  /// with every path still inside it; @p guard is the loop's own.
  void record_base_case_inside_loop(const expr2tc &guard);

  /**
   *  Handle a loop that has reached its unwinding bound.
   *  Under --partial-loops execution continues, except with --termination or
   *  for a loop marked exits_at_bound. Otherwise the path is cut; with
   *  unwinding assertions on, first claim that the loop exits here.
   *  @param guard Condition under which the loop would iterate again.
   */
  void loop_bound_exceeded(const expr2tc &guard);

  /// Records that a loop or a recursion was cut off at the unwinding bound
  /// with nothing to flag it. Virtual so the scheduler can also mark its search
  /// truncated.
  virtual void note_bounded_loop_truncation()
  {
    ++bounded_loop_truncations;
  }

  // function calls

  /**
   *  Pop a stack frame.
   *  Restores the caller's location and removes the frame's local variables
   *  from L2 renaming and value set tracking.
   */
  void pop_frame();

  /**
   *  Whether `base` is a user-defined Python class instance or string, which
   *  follows garbage-collected lifetime semantics (issues #4773, #5571). Such
   *  an object is kept alive past its defining frame, so that a reference
   *  captured into a returned or otherwise escaping aggregate stays valid, as
   *  in CPython. Internal model aggregates (tuples, dicts, and the
   *  list/slice/object/type operational-model structs) are excluded: they
   *  manage their own representation and must not have frame teardown skipped.
   */
  bool is_python_gc_object(const symbolt *base) const;

  /**
   *  Create the assignment for a return statement.
   *  @param assign Output: assignment to the frame's return variable.
   *  @param code_return The return statement we're interpreting.
   *  @return True if a return assignment was generated.
   */
  bool make_return_assignment(expr2tc &assign, const expr2tc &code_return);

  /**
   *  Perform a function call, to a symbol or through a function pointer.
   *  @param call Function call we're working on.
   */
  void symex_function_call(const expr2tc &call);

  /**
   *  End a function's interpretation: pop its frame and return control to the
   *  caller. Any further targets of a function pointer call are started
   *  separately, by run_next_function_ptr_target.
   */
  void symex_end_of_function();

  /**
   *  Handle a call through a function pointer.
   *  Collects the potential targets, each with its guard, and runs the first;
   *  as each call ends, the next target runs. Their states are merged at the
   *  instruction after the call.
   *  @param call Function call to interpret.
   */
  virtual void symex_function_call_deref(const expr2tc &call);

  /**
   *  Handle a call to a statically-known function: checks recursion
   *  bounds, sets up the new frame, assigns arguments, and jumps to the
   *  body.
   *  @param call Function call to interpret.
   */
  virtual void symex_function_call_code(const expr2tc &call);

  /** Assign a fresh nondet value to @p ret, the result of a call that symex
   *  skips, where @p guard holds; a nil @p ret is left alone. */
  void assign_nondet_call_result(
    const expr2tc &ret,
    const guard2tc &guard = guard2tc());

  /** Report a call to @p identifier, which has no body, and model what it
   *  writes: nothing by default, or under --havoc-undefined-functions a nondet
   *  value in each object its pointer arguments may reach, each global with
   *  external linkage and what a pointer global points to (#12005). */
  void havoc_bodyless_call_writes(
    const code_function_call2t &call,
    const irep_idt &identifier);

  /** Reports the @p targets of a function-pointer @p call that have no body.
   *  Under --havoc-undefined-functions, also models the call reaching each as
   *  a direct call to it under its guard: the writes of
   *  havoc_bodyless_call_writes and a nondet result. The paths that reach
   *  them join the call's other targets after the call (#12005). */
  void havoc_bodyless_targets(
    const code_function_call2t &call,
    const std::list<std::pair<guard2tc, expr2tc>> &targets);

  /**
   *  Model a call to a "__ESBMC_uninterpreted_*" or "__CPROVER_uninterpreted_*"
   *  function as an uninterpreted function: assign the return an
   *  uninterpreted_func2t application of the callee to its renamed arguments.
   *  The SMT backend's native uninterpreted functions enforce congruence (equal
   *  arguments imply an equal result), except where it cannot encode the
   *  signature; see uf_applications. A concrete body is deliberately ignored,
   *  as in CBMC.
   *  @param call The function-call code being executed.
   *  @param identifier The (mangled) callee symbol name.
   *  @return True if handled; the caller must then advance the program counter.
   */
  bool symex_uninterpreted_function(
    const code_function_call2t &call,
    const irep_idt &identifier);

  /**
   *  Test whether a function has reached its recursion bound.
   *  @see get_unwind
   *  @param identifier Name of function to consider recursion of.
   *  @param unwind Number of times it has been unwound already.
   *  @return True if the recursion bound has been reached.
   */
  bool get_unwind_recursion(const irep_idt &identifier, BigInt unwind);

  /** Claim, assume or halt at a call to \p identifier past its recursion
   *  bound. */
  void recursion_bound(const irep_idt &identifier);

  /** Convert an actual argument to its parameter's type, claiming the call
   *  undefined when the two are incompatible. */
  expr2tc argument_value(
    const type2tc &arg_type,
    const expr2tc &rhs,
    const irep_idt &identifier);

  /**
   *  Assign a call's arguments to the parameters of the function being called.
   *  @param function_type Type containing the parameter types.
   *  @param arguments The arguments to assign to the parameters.
   *  @return the va_index for this function, if any, otherwise UINT_MAX
   */
  unsigned int argument_assignments(
    const irep_idt &function_identifier,
    const code_type2t &function_type,
    const std::vector<expr2tc> &arguments);

  /**
   *  Set up the next call in a chain of function pointer targets.
   *  @see symex_function_call_deref
   *  @param first Whether this is the chain's first target.
   *  @return True if a function pointer invocation was set up.
   */
  bool run_next_function_ptr_target(bool first);

  /**
   *  Run an intrinsic, a function prefixed with __ESBMC.
   *  Examples include starting, ending or switching to a thread.
   *  @param call Function call being performed.
   *  @param art Reachability tree we're operating on.
   *  @param symname Name of intrinsic we're calling.
   */
  void run_intrinsic(
    const code_function_call2t &call,
    reachability_treet &art,
    const std::string &symname);

  /** Run @p symname if it is one of the intrinsics that check and access
   *  memory. Returns whether it is. */
  bool run_memory_intrinsic(
    const code_function_call2t &func_call,
    reachability_treet &art,
    const std::string &symname);

  /**
   *  Run a builtin, something prefixed with __builtin.
   *  This looks through a set of builtin functions that are implemented in
   *  ESBMC, and calls the appropriate one.
   *  @param call Function call being performed.
   *  @param symname Name of builtin we're calling.
   *  @return true if we handled the builtin
   */
  bool
  run_builtin(const code_function_call2t &call, const std::string &symname);

  /** __builtin_bounded_<function>(a, b) of a binary bounded function. */
  void symex_bounded_binary_math(
    const code_function_call2t &call,
    const std::string &function);
  /** __builtin_bounded_<function>(x, exact): the bounded result of a
   *  transcendental function, from util/arith/transcendental.h. */
  void symex_bounded_math(
    const code_function_call2t &call,
    const std::string &function);

  /** Perform yield; forces a context switch point. */
  void intrinsic_yield(reachability_treet &arg);
  /** Perform switch_to; switches control to explicit thread ID. */
  void
  intrinsic_switch_to(const code_function_call2t &c, reachability_treet &art);
  /** Yield, excluding the active thread from the switch. */
  void intrinsic_switch_from(reachability_treet &arg);
  /** Perform get_thread_id; return the current thread identifier. */
  void intrinsic_get_thread_id(
    const code_function_call2t &call,
    reachability_treet &art);
  /** Perform set_thread_state; store thread startup information. */
  void intrinsic_set_thread_data(
    const code_function_call2t &call,
    reachability_treet &art);
  /** Perform get_thread_data; get thread startup information. */
  void intrinsic_get_thread_data(
    const code_function_call2t &call,
    reachability_treet &art);
  /** Perform spawn_thread; Generates a new thread at a named function. */
  void intrinsic_spawn_thread(
    const code_function_call2t &call,
    reachability_treet &art);
  /** Perform terminate_thread; Record thread as terminated. */
  void intrinsic_terminate_thread(reachability_treet &art);
  /** Perform havoc_object; assign nondet to every object the argument may
   *  point to, whole and of any size. k-induction emits it at a loop head for
   *  a pointer the loop writes through at offsets it cannot bound. Unless
   *  @p checked, claim nothing about the objects, as CBMC's havoc_object. */
  void
  intrinsic_havoc_object(const code_function_call2t &call, bool checked = true);

  /** Assign nondet to what the argument points to, a contract's havoc of a
   *  target it may assign: checked as a write, except that a const target is
   *  not a violation (#11475). Only the CBMC reader emits it. */
  void intrinsic_havoc_target(const code_function_call2t &call);

  /** Run the __ESBMC_havoc_* intrinsic @p name. */
  void intrinsic_havoc(const code_function_call2t &call, const irep_idt &name);

  /** The abstract iteration of a loop whose invariant is checked, between the
   *  loop head and its back edges. Under --loop-write-check a write through a
   *  pointer in it must land in storage the loop-head havoc covered, or in a
   *  local of a function the iteration called. */
  struct loop_write_regiont
  {
    unsigned id;
    /** Index of the loop's frame in the call stack. */
    size_t depth;
    irep_idt function;
    /** The location numbers the loop spans in its function. */
    unsigned begin, end;
    /** The storage the loop-head havoc assigned, with the condition under
     *  which each object was assigned. */
    std::map<renaming::level2t::name_record, expr2tc> covered;
  };
  std::vector<loop_write_regiont> loop_write_regions;
  /** Whether the assignment being made writes through a pointer. */
  bool writing_through_pointer = false;
  /** Whether the intrinsic being run is a loop-invariant havoc. */
  bool in_loop_havoc_call = false;

  /** Perform __ESBMC_loop_region_begin(id), opening the region that the
   *  __ESBMC_loop_region_end(id) markers after it close. */
  void intrinsic_loop_region_begin(const code_function_call2t &call);
  /** The region the current instruction belongs to, if any. */
  const loop_write_regiont *active_loop_write_region() const;
  /** Records the storage a loop-invariant havoc just assigned. */
  void note_loop_havoc(const expr2tc &l1_sym, const guard2tc &guard);
  /** Claims that a write through a pointer to @p l1_sym stays in the storage
   *  the loop-head havoc covered. */
  void check_loop_write(const expr2tc &l1_sym, const guard2tc &guard);
  /** Perform init_thread_local; seeds each `__thread`-qualified global
   *  to its static initializer in the active thread's renaming scope. */
  void intrinsic_init_thread_local(reachability_treet &art);
  /** Start an atomic block that only disables interleavings. */
  void intrinsic_really_atomic_begin(reachability_treet &art);
  /** End an atomic block that only disables interleavings. */
  void intrinsic_really_atomic_end(reachability_treet &art);
  /** Context switch to the monitor thread. */
  void intrinsic_switch_to_monitor(reachability_treet &art);
  /** Context switch from the monitor thread. */
  void intrinsic_switch_from_monitor(reachability_treet &art);
  /** Register which thread is the monitor thread. */
  void intrinsic_register_monitor(
    const code_function_call2t &call,
    reachability_treet &art);
  /** Terminate the monitor thread */
  void intrinsic_kill_monitor(reachability_treet &art);
  /** Model a memset call: compute the resulting value directly where possible,
   *  otherwise call the operational model, __memset_impl in string.c. */
  void intrinsic_memset(
    reachability_treet &art,
    const code_function_call2t &func_call);

  /** Models a memset into @p item whose offset or length @p n is not a
   *  constant, the case __memset_impl unwinds --unwind times (#10991): each
   *  byte j of the object becomes ite(off <= j && j - off < n, value, old),
   *  and off + n is claimed to stay within the object. Returns false, changing
   *  nothing, when off and n are both constant, n is signed, or the object is
   *  read-only or not an integer or integer array of at most 4 KiB (1 KiB
   *  when off is symbolic). An object of no fixed size goes to
   *  memset_dynamic. */
  bool memset_symbolic(
    const dereference_callbackt::internal_item &item,
    const expr2tc &value,
    const expr2tc &n);

  /** Fills bytes [off, off + n) of a byte array of symbolic size with one
   *  assignment plus a bounds claim against that size: array_of(value) when
   *  the fill covers the array from offset 0 with @p n its size expression (or
   *  the request symex_mem wraps as ite(fits, n, 0)), as calloc does (#10991),
   *  and otherwise an array lambda over the range (#11265). Returns false,
   *  changing nothing, for an object that is not such an array. */
  bool memset_dynamic(
    const dereference_callbackt::internal_item &item,
    const expr2tc &value,
    const expr2tc &n);

  /** The pointer checks and return-value assignment shared by both of
   *  intrinsic_memset's paths. */
  void memset_finish(
    const code_function_call2t &func_call,
    const expr2tc &ptr,
    const expr2tc &n);

  /** Model a memcpy call: compute the resulting value directly where possible,
   *  otherwise call the operational model, __memcpy_impl in string.c. */
  void intrinsic_memcpy(
    reachability_treet &art,
    const code_function_call2t &func_call);

  /** Model memchr(buf, ch, n): build directly a pointer to the first of the n
   *  bytes at buf that equals (unsigned char)ch, or NULL if none does. Where
   *  that isn't possible, call the operational model, __memchr_impl in
   *  string.c. */
  void intrinsic_memchr(
    reachability_treet &art,
    const code_function_call2t &func_call);

  /** Models __ESBMC_memcmp(s1, s2, n): for a constant n with both pointers
   *  resolving to concrete primitive objects, build the lexicographic
   *  comparison result as a single nested-ite expression over the n byte
   *  reads (no loop, no unwinding) and assign it to the call's return.
   *  Falls back to the C __memcmp_impl loop otherwise. */
  void intrinsic_memcmp(
    reachability_treet &art,
    const code_function_call2t &func_call);

  /** Models a memcpy/memmove whose length is not a constant, the case
   *  intrinsic_memcpy_impl otherwise defers to the C byte loop (which then
   *  unwinds --unwind times per call). Mirrors intrinsic_memcmp's symbolic-n
   *  path: bound the copy by the objects' own widths, guard each byte position
   *  with i < n, and claim n <= that bound so an over-long copy is still
   *  reported. A source at a symbolic offset is read through the offset; a
   *  byte-array destination at a symbolic offset gets one store per byte.
   *  When the operands are not fixed-size, defers to memcpy_dynamic and
   *  returns its result; false leaves the caller to bump. */
  bool memcpy_symbolic_length(
    const expr2tc &dst_arg,
    const expr2tc &src_arg,
    const expr2tc &n_arg);

  /** The NULL checks and return-value assignment shared by both of
   *  intrinsic_memcpy_impl's paths. */
  void memcpy_finish(
    const code_function_call2t &func_call,
    const expr2tc &dst_arg,
    const expr2tc &src_arg,
    const expr2tc &n_arg);

  /** Whether the value set of @p ptr holds an unknown or invalid target, which
   *  an INTERNAL dereference drops. */
  bool has_unnamed_target(const expr2tc &ptr);

  /** An INTERNAL dereference drops an unknown or invalid target without a
   *  claim, so the memory builtins claim it themselves when @p ptr's value
   *  set holds one and @p n is nonzero. */
  void claim_valid_operand(
    const expr2tc &ptr,
    const expr2tc &n,
    const std::string &func);

  /** Claim that a memory builtin's operand, on the path @p guard selects, is
   *  not a code object; nothing under --no-pointer-check. */
  void claim_not_code(const expr2tc &guard);

  /** Claim that a function-pointer call does not reach, on the path @p guard
   *  selects, a target whose type is incompatible with the pointer's; C only,
   *  nothing under --no-pointer-check. */
  void claim_compatible_target(const guard2tc &guard);

  /** Models a symbolic-length memcpy/memmove between byte arrays when one of
   *  them has a symbolic size, which memcpy_symbolic_length cannot bound: the
   *  destination becomes an array lambda reading the source over the range,
   *  and the range is claimed to fit both objects (#11265). A pointer with
   *  several targets selects one by its guard (#14390). Returns false,
   *  changing nothing, unless each pointer resolves to byte arrays, besides
   *  any zero-length objects (#14370), and the destinations are writable. */
  bool memcpy_dynamic(
    const expr2tc &dst_arg,
    const expr2tc &src_arg,
    const expr2tc &n);

  /** The byte arrays a pointer may refer to, each with its renamed guard and
   *  offset, and the offset and size of the one it does refer to. */
  struct byte_arrayst
  {
    std::list<dereference_callbackt::internal_item> targets;
    expr2tc offset;
    expr2tc size;
  };

  /** Resolve @p ptr to distinct byte arrays of finite size. Where @p ptr
   *  refers to a zero-length object beside them, or several of them do not
   *  cover its value set, the size is 0; that takes @p check_bounds. Returns
   *  false on any miss. */
  bool resolve_byte_arrays(
    const expr2tc &ptr,
    bool check_bounds,
    byte_arrayst &arrays);

  /** The two assignments of memcpy_dynamic to one destination: a store for
   *  each of @p nbytes bytes, or an array lambda. */
  void copy_by_stores(
    const dereference_callbackt::internal_item &dst,
    const std::list<dereference_callbackt::internal_item> &sources,
    const expr2tc &n,
    uint64_t nbytes);
  void copy_by_lambda(
    const dereference_callbackt::internal_item &dst,
    const std::list<dereference_callbackt::internal_item> &sources,
    const expr2tc &n);

  /** Whether an array lambda that later reads do not reduce can be encoded: it
   *  takes a quantifier, and the array flattener cannot merge it. */
  static bool encodes_array_lambdas(const optionst &options);

  /** Resolve @p ptr to a single fixed-size scalar or array object, giving
   *  the renamed, simplified byte @p offset into it (constant or not) and the
   *  object's byte @p size. Returns false on any miss. */
  bool resolve_byte_object(
    const expr2tc &ptr,
    expr2tc &object,
    expr2tc &offset,
    uint64_t &size,
    bool rename_object = true);

  /** Helper for intrinsic_memcmp: resolve @p ptr to a single concrete
   *  primitive object with a constant offset, validating that an
   *  @p number_of_bytes read stays in bounds. Returns false (bump to the C
   *  loop) on any miss. */
  bool memcmp_resolve_operand(
    const expr2tc &ptr,
    unsigned long number_of_bytes,
    expr2tc &object,
    uint64_t &offset,
    uint64_t &avail_bytes);

  /** Claims @p ptr is not NULL unless @p n is zero. */
  void claim_nonnull_operand(
    const expr2tc &ptr,
    const expr2tc &n,
    const std::string &func);

  /** Models __ESBMC_memmove. Identical optimisation to memcpy (the new value
   *  is built from the current src/dst bytes before assigning, so overlapping
   *  regions are correct); only the C fallback differs. */
  void intrinsic_memmove(
    reachability_treet &art,
    const code_function_call2t &func_call);

  /** Shared core for intrinsic_memcpy / intrinsic_memmove; @p bump_name is the
   *  C fallback (__memcpy_impl / __memmove_impl) used when the byte-exact
   *  optimisation cannot apply. */
  void intrinsic_memcpy_impl(
    reachability_treet &art,
    const code_function_call2t &func_call,
    const std::string &bump_name);

  /** Call the function @p symname, the operational model of an intrinsic we
   *  could not evaluate directly. */
  void
  bump_call(const code_function_call2t &func_call, const std::string &symname);

  /** Model __ESBMC_get_object_size: the element count of the array the pointer
   *  addresses, or a nondet value when that cannot be determined. */
  void intrinsic_get_object_size(
    const code_function_call2t &func_call,
    reachability_treet &art);

  /** Implements GCC's __builtin_object_size.
   *
   *  Returns the number of bytes from the pointer to the end of the object it
   *  points to, as the type parameter (0-3) selects:
   *   - type 0: the whole object, or 2^(word_size-1)-1 if unknown
   *   - type 1: the addressed (sub)object, or 2^(word_size-1)-1 if unknown
   *   - type 2: like type 0, but 0 if unknown
   *   - type 3: like type 1, but 0 if unknown
   *
   *  GCC itself returns (size_t)-1 for types 0 and 1 if unknown.
   *
   *  @param func_call Function call with 2 operands: pointer and type parameter
   *  @param art Reachability tree (unused)
   */
  void intrinsic_builtin_object_size(
    const code_function_call2t &func_call,
    reachability_treet &art);

  /** The __builtin_object_size of `ptr` for one constant `type_value`, given
   * `deref`, the INTERNAL dereference of `ptr` that filled
   * internal_deref_items. */
  expr2tc
  object_size_of_type(const expr2tc &ptr, const expr2tc &deref, int type_value);

  /** Under --data-races-check, replace each RACE_CHECK(&x) in \p expr with x's
   *  entry in __ESBMC_races_flag. */
  void replace_races_check(expr2tc &expr);

  void simplify_python_builtins(expr2tc &expr);
  void reject_untyped_isinstance(const expr2tc &value);
  expr2tc
  isinstance_subject_of(const isinstance2t &obj, bool *beside_null = nullptr);
  void guard_isinstance_beside_null(expr2tc &expr);
  void split_isinstance_over_objects(expr2tc &expr);

  void volatile_check(expr2tc &expr);

  /**
   *  Assign the result of a realloc to the lhs, and track the new allocation.
   *  @param lhs Expression to receive the realloc result.
   *  @param result The result pointer expression from realloc.
   *  @param new_array The newly allocated array symbol.
   *  @param guard Guard condition for this assignment.
   *  @param realloc_size The size parameter passed to realloc.
   *  @param alloc_fail Failure condition from model_allocation_failure, or
   *  nil when realloc cannot fail.
   */
  void finalize_realloc_result(
    const expr2tc &lhs,
    const expr2tc &result,
    const expr2tc &new_array,
    const guard2tc &guard,
    const expr2tc &realloc_size,
    const expr2tc &alloc_fail);

  /**
   *  Invalidate the old pointer where realloc succeeds; it stays valid where
   *  realloc fails.
   *  @param old_ptr The original pointer being reallocated.
   *  @param alloc_fail Condition under which the allocation fails.
   *  @param guard Guard condition for this update.
   */
  void update_pointer_validity(
    const expr2tc &old_ptr,
    const expr2tc &alloc_fail,
    const guard2tc &guard);

  /**
   *  Model allocation failure of realloc, unless --force-realloc-success is
   *  set: the result may be NULL, in which case the original pointer stays
   *  valid.
   *  @param result The result pointer from realloc attempt.
   *  @param old_ptr The original pointer being reallocated.
   *  @param guard Guard condition for this modeling.
   *  @param over_cap Condition under which the request exceeds the maximum
   *  object size, which makes it fail; nil if it cannot.
   *  @param alloc_fail Set to the failure condition, or nil when realloc
   *  cannot fail.
   *  @return The final result, taking failure into account.
   */
  expr2tc model_allocation_failure(
    const expr2tc &result,
    const expr2tc &old_ptr,
    const guard2tc &guard,
    const expr2tc &over_cap,
    expr2tc &alloc_fail);

  /**
   *  Bound at PTRDIFF_MAX the object size an assignment records, reporting a
   *  constant request that exceeds it rather than assuming it away. Only an
   *  assignment to a dynamic_size2t records one -- a VLA declaration is the
   *  only way a stack object's size reaches symex, and renaming has exposed
   *  its constness by then. R40.
   *  @param code The assignment, unrenamed.
   */
  void bound_dynamic_object_size(const code_assign2t &code);

  /**
   *  Create a pointer to the first element of a newly allocated array.
   *  @param new_array The newly allocated array symbol.
   *  @param lhs_type Type to cast the pointer to.
   *  @return Pointer expression to the new array.
   */
  expr2tc
  create_result_pointer(const expr2tc &new_array, const type2tc &lhs_type);

  /**
   *  Calculate the number of elements in the old memory object.
   *  @param old_base_array The base array of the old memory object.
   *  @param elem_type The type of elements being counted.
   *  @param old_is_array Whether the old object is an array; if not, it counts
   *  as one element.
   *  @return The number of old elements, or nil if it is not known.
   */
  expr2tc calculate_old_element_count(
    const expr2tc &old_base_array,
    const type2tc &elem_type,
    bool old_is_array);

  /**
   *  Convert a size in bytes to a number of elements, rounding down.
   *  @param size_bytes Total size in bytes.
   *  @param elem_size Size of each element in bytes.
   *  @return The number of elements, or nil unless \p elem_size is a positive
   *  constant.
   */
  expr2tc
  calculate_element_count(const expr2tc &size_bytes, const expr2tc &elem_size);

  /**
   *  Choose realloc's element type when the old object is unknown: the
   *  allocation type, else what \p lhs points to, else uint8.
   *  @param code The realloc side effect being processed.
   *  @param lhs The left-hand side target of the realloc.
   *  @return Element type to use as fallback.
   */
  type2tc
  determine_fallback_element_type(const sideeffect2t &code, const expr2tc &lhs);

  /**
   *  Analyze an object a reallocated pointer may point to.
   *  @param old_obj The object, as found by an internal dereference.
   *  @param elem_type Output parameter for the element type.
   *  @param old_base_array Output parameter for the base array symbol.
   *  @param old_is_array Output parameter indicating if it's a typed array.
   */
  void analyze_old_object(
    const expr2tc &old_obj,
    type2tc &elem_type,
    expr2tc &old_base_array,
    bool &old_is_array);

  /**
   *  Copy each object a reallocated pointer may point to into the new
   *  allocation, guarded by the pointer pointing to it.
   *  @param old_objects The objects found by an internal dereference.
   *  @param new_array The destination array for copied data.
   *  @param new_elem_count Number of elements in the new allocation.
   *  @param elem_type Element type of the new allocation.
   *  @param guard Guard condition for the copy operations.
   */
  void copy_old_objects(
    const std::list<dereference_callbackt::internal_item> &old_objects,
    const expr2tc &new_array,
    const expr2tc &new_elem_count,
    const type2tc &elem_type,
    const guard2tc &guard);

  /**
   *  Handle a realloc whose size is known to be zero: free the operand and
   *  return NULL, except that realloc(NULL, 0) behaves as malloc(0) (C17
   *  7.22.3.5p3).
   *  @param lhs Expression to receive the result.
   *  @param code The realloc side effect being processed.
   *  @param guard Guard condition for this operation.
   *  @param realloc_size The renamed size parameter.
   *  @return True if the size is zero and the call was handled.
   */
  bool handle_realloc_zero_size(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard,
    const expr2tc &realloc_size);

  /**
   *  Copy one element from the old array to the new one, casting it if the
   *  element types differ.
   *  @param old_base_array The source object.
   *  @param new_array The destination array to copy to.
   *  @param idx Index of the element to copy.
   *  @param elem_type Type of elements in the old array.
   *  @param new_elem_type Type of elements in the new array.
   *  @param old_is_array Whether the old object is an array; if not, it is
   *  copied as a whole.
   *  @param guard Guard condition for this copy operation.
   */
  void copy_single_element(
    const expr2tc &old_base_array,
    const expr2tc &new_array,
    const expr2tc &idx,
    const type2tc &elem_type,
    const type2tc &new_elem_type,
    bool old_is_array,
    const guard2tc &guard);

  /**
   *  Copy the contents of the old allocation to the new one, up to the smaller
   *  of the two element counts. If that is not constant, integers are copied
   *  by one array lambda if the solver can encode it. Otherwise at most
   *  --max-symbolic-realloc-copy elements (128 by default) are copied, and the
   *  rest stay nondet.
   *  @param old_base_array The source object; nothing is copied if it, or
   *  either count, is nil.
   *  @param new_array The destination array for copied data.
   *  @param old_elem_count Number of elements in the old allocation.
   *  @param new_elem_count Number of elements in the new allocation.
   *  @param elem_type Type of elements being copied.
   *  @param old_is_array Whether the old object is an array.
   *  @param guard Guard condition for the copy operations.
   */
  void copy_memory_content(
    const expr2tc &old_base_array,
    const expr2tc &new_array,
    const expr2tc &old_elem_count,
    const expr2tc &new_elem_count,
    const type2tc &elem_type,
    bool old_is_array,
    const guard2tc &guard);

  /**
   *  Create a fresh symbol for a dynamically allocated array.
   *  @param elem_type Type of elements in the dynamic array.
   *  @param size_expr The array type's size; realloc passes a byte count.
   *  @param name_prefix Prefix for generating the symbol name.
   *  @param align The alignment requested, see requested_alignment().
   *  @return Symbol expression representing the new dynamic memory.
   */
  expr2tc create_dynamic_memory_symbol(
    const type2tc &elem_type,
    const expr2tc &size_expr,
    const std::string &name_prefix,
    const expr2tc &align);

  /** The renamed alignment @p code asks of its object, as Rust's allocator
   *  takes it; nil if the object is aligned for any type (C17 7.22.3p1). */
  expr2tc requested_alignment(const sideeffect2t &code);

  /** Assume that @p object is aligned to @p align, unless its type promises it
   *  already, as for a constant of ordinary size. */
  void assume_alignment(const expr2tc &object, const expr2tc &align);

  /**
   * Call terminate function handler when needed.
   */
  bool terminate_handler();

  /**
   * Call unexpected function handler when needed.
   */
  bool unexpected_handler();

  /**
   *  Replace predicates about dynamic allocations, such as "invalid-object",
   *  with expressions over the arrays that model that information.
   *  @param expr Expression we're replacing the contents of.
   */
  void replace_dynamic_allocation(expr2tc &expr);

  std::vector<expr2tc> value_set_objects(const expr2tc &ptr, bool &complete);
  expr2tc named_object(const expr2tc &base) const;
  bool resolve_by_value_set(
    expr2tc &expr,
    const expr2tc &ptr,
    const std::function<expr2tc(const expr2tc &)> &resolve);
  bool resolve_valid_object_by_value_set(expr2tc &expr, const expr2tc &obj_ref);
  bool resolve_dynamic_size_by_value_set(expr2tc &expr);
  bool collect_named_objects(
    const expr2tc &expr,
    std::unordered_set<std::string> &names) const;
  void record_rust_tracked_object(const expr2tc &lhs, const expr2tc &rhs);
  void replace_rust_tracked_object(expr2tc &expr);
  void replace_valid_object(expr2tc &expr);
  void replace_dynamic_size(expr2tc &expr);
  void default_replace_dynamic_allocation(expr2tc &expr);
  /** Turn `obj.*pm` into the member access it selects.
   *  @return False, leaving \p expr as it was, if `pm` has no known value. */
  bool resolve_ptr_mem(expr2tc &expr);

  /**
   *  Whether \p symbol is always live, i.e. has static lifetime. False for any
   *  other object, whether or not it is live now.
   */
  bool is_valid_object(const symbolt &symbol);

  /**
   *  Execute a side effect that is the source of an assignment.
   *  @param lhs Target of the assignment.
   *  @param effect The side effect, e.g. a malloc or realloc.
   *  @param guard Guard of the assignment.
   */
  void handle_sideeffect(
    const expr2tc &lhs,
    const sideeffect2t &effect,
    const guard2tc &guard);

  /**
   *  Execute the side effects that are arms of an "if" being assigned, each
   *  under its arm's condition.
   *  @param lhs Target of the assignment.
   *  @param if_effect The conditional expression.
   *  @param guard Guard of the assignment.
   *  @return True if an arm is a side effect.
   */
  bool handle_conditional(
    const expr2tc &lhs,
    const if2t &if_effect,
    const guard2tc &guard);

  /**
   *  Make a symbolic assignment.
   *  Rewrites an assignment to part of an object (an array element, struct
   *  member or byte) into one of a whole new value to a symbol, using WITH,
   *  byte_update and so forth. Then records it in the symex target, L2 renaming
   *  and value set tracking.
   *  @param code Code to assign; with lhs and rhs.
   *  @param hidden Whether the resulting SSA steps are marked hidden
   *                (default visible)
   *  @param guard A guard for the assignment, true by default
   */
  virtual void symex_assign(
    const expr2tc &code,
    bool hidden = false,
    const guard2tc &guard = guard2tc());

  /** Give a value storage of its own, for __ESBMC_old.
   *
   *  Only an lvalue has an address, and dereference lowering can turn a read
   *  through an untyped allocation into a value rebuilt from bytes. Snapshot
   *  such a value into a symbol so the caller has something to point at.
   *  @return A reference to the new storage, holding \p value.
   */
  expr2tc materialise_old_snapshot(const expr2tc &value, const guard2tc &guard);

  /**
   *  Assign to @p lhs, dispatching on its kind to one of the symex_assign_*
   *  methods below, which recurse until @p lhs is a symbol. These methods share
   *  the following parameters.
   *  @see symex_assign
   *  @param lhs Expression to assign to.
   *  @param full_lhs The original assignment target, for the trace.
   *  @param rhs Value to assign.
   *  @param full_rhs The original value, for the trace; may be nil.
   *  @param guard Condition under which @p lhs is assigned; elsewhere it keeps
   *         its value.
   *  @param hidden Whether the resulting SSA steps are marked hidden.
   */
  void symex_assign_rec(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to a symbol: rename the value, then perform the
   *  goto_symex_statet::assignment and symex target assignments.
   *  @param full_rhs_after_write Rename \p full_rhs in the state after the
   *         write instead of the one before it.
   */
  void symex_assign_symbol(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden,
    bool full_rhs_after_write = false);

  /**
   *  Assign to a constant structure, one field at a time.
   *  Besides struct literals, constant_struct also represents a struct put
   *  together from separate values, usually an array of bytes, by
   *  dereferencing. Only the latter can be assigned to: recursion aborts on a
   *  literal's constant fields.
   */
  void symex_assign_structure(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /** Give every local of @p goto_function, and each field of a split one, a
   *  fresh L1 instance in @p frame. */
  void give_locals_fresh_instances(
    const goto_functiont &goto_function,
    goto_symex_statet::framet &frame) const;

  /** Make the L1 local @p l1_sym of @p type live in the current frame, with
   *  a fresh L2 value if it had one before. */
  void declare_l1(expr2tc l1_sym, const type2tc &type, bool reused);

  /** The field symbols of @p name under --field-sensitive-ssa, or null when
   *  symex keeps it whole. */
  const std::vector<expr2tc> *split_fields(const irep_idt &name) const;

  /** @p e with each split struct object replaced by its fields. */
  expr2tc split_rewrite(const expr2tc &e) const;

  void split_rewrite_operands(std::vector<expr2tc> &operands) const;

  /** split_rewrite(@p e), except that a whole read of a split object one of
   *  whose fields holds an opaque L2 name, into a @p dest that is not split,
   *  is first assigned to the object's own symbol and read through it, as it
   *  is without the flag (#7521). A return passes no @p dest. */
  expr2tc split_read(const expr2tc &e, const expr2tc &dest = expr2tc());

  /** The base object of @p lhs, or of @p target, the source form of
   *  @p lhs, when that names a split object as a whole. */
  expr2tc assigned_object(const expr2tc &lhs, const expr2tc &target) const;

  /** Whether @p target names a split object as a whole. */
  bool is_split_whole(const expr2tc &target) const;

  /** Assign @p rhs to @p original_lhs through @p lhs, its split form. */
  void symex_assign_target(
    const expr2tc &lhs,
    const expr2tc &original_lhs,
    expr2tc &rhs,
    guard2tc &guard,
    bool hidden);

  /** The scalar field symbols of the split struct @p lhs, each with the
   *  member of @p rhs it takes. */
  static void split_leaves(
    const expr2tc &lhs,
    const expr2tc &rhs,
    std::vector<std::pair<expr2tc, expr2tc>> &leaves);

  /** Assign @p rhs to the split object @p full_lhs, whose fields @p lhs
   *  holds, as one field step per member. Every step but the last is hidden;
   *  the last prints the whole struct, as an unsplit assignment would. */
  void symex_assign_split(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to an array literal, one element at a time.
   *  Mirrors symex_assign_structure, e.g. for an array-typed struct member
   *  surfaced by it, which would otherwise hit the unhandled-lhs abort.
   */
  void symex_assign_array_structure(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /** Assign to a constant union, through its active member. */
  void symex_assign_union(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to an extract expression, by reading, modifying and writing back
   *  its operand. These arise from assignments to bitfields. The front end
   *  can't rewrite them, as it doesn't know there whether an expression is on
   *  the lhs or the rhs.
   */
  void symex_assign_extract(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /** Assign to a typecast or bitcast, by moving the cast from the lhs to the
   *  rhs. */
  void symex_assign_typecast(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to an array element: a[i] = e becomes a = a WITH [i := e].
   */
  void symex_assign_array(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to a struct member: s.m = e becomes s = s WITH [m := e].
   */
  void symex_assign_member(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to an "if", as one assignment to each arm, guarded by the condition
   *  or its negation.
   */
  void symex_assign_if(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to an "if" whose arms write members of one struct \p base as a
   *  single assignment to \p base, instead of one guarded whole-struct
   *  assignment per arm (#9785). Arms that do not write a member of \p base
   *  are assigned as usual.
   */
  void symex_assign_member_arms(
    const expr2tc &lhs,
    const expr2tc &base,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /** A store to a member of the struct symex_assign_member_arms is merging,
   *  recorded by symex_assign_member instead of assigned. \p path names the
   *  struct members leading from that struct to \p member. */
  struct member_store
  {
    expr2tc member;
    std::vector<irep_idt> path;
    expr2tc guard;
    expr2tc value;
  };

  /** The values of an arm subject (an index into arm_subjects) that satisfy a
   *  condition lie in [lo, hi). */
  struct arm_range
  {
    size_t subject;
    std::optional<BigInt> lo;
    std::optional<BigInt> hi;
  };

  struct negated_arm
  {
    expr2tc negation;
    std::shared_ptr<const std::vector<arm_range>> ranges;
    /** Holds the ranges of this arm and of every arm before it in the list. */
    std::shared_ptr<const std::vector<arm_range>> hull;
  };

  struct member_store_collector
  {
    expr2tc base;
    std::vector<member_store> stores;
    /** not2t of the enclosing arms' conditions, applied at the leaves. */
    std::vector<negated_arm> negated_arms;
    /** The distinct expressions the arm conditions bound by constants, each
     *  with its index. */
    std::unordered_map<expr2tc, size_t, irep2_hash> arm_subjects;
  };

  static void narrow_arm_range(
    std::vector<arm_range> &ranges,
    size_t subject,
    const std::optional<BigInt> &lo,
    const std::optional<BigInt> &hi);
  static void collect_arm_ranges(
    const expr2tc &cond,
    std::unordered_map<expr2tc, size_t, irep2_hash> &subjects,
    std::vector<arm_range> &ranges);
  static bool arm_ranges_disjoint(
    const std::vector<arm_range> &a,
    const std::vector<arm_range> &b);
  /** Ranges that hold wherever those of \p a or those of \p b do. */
  static std::vector<arm_range> arm_ranges_hull(
    const std::vector<arm_range> &a,
    const std::vector<arm_range> &b);

  /** Non-null while symex_assign_member_arms collects stores. */
  member_store_collector *member_stores = nullptr;

  /** symex_assign_if for the arms of a struct merged by
   *  symex_assign_member_arms. */
  void symex_assign_exclusive_if(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /** Record the store of \p rhs to \p lhs under \p guard if \p lhs is reached
   *  from the struct being merged through struct members only; otherwise
   *  return false and record nothing. */
  bool record_member_store(
    const expr2tc &lhs,
    const expr2tc &rhs,
    const guard2tc &guard);

  /** \p obj, a struct \p depth members below the merged struct, rebuilt member
   *  by member from \p stores, which are all inside it. With \p guarded, each
   *  store applies under its guard; otherwise \p stores belong to one arm and
   *  do not overlap. */
  expr2tc merge_member_stores(
    const expr2tc &obj,
    size_t depth,
    const std::vector<const member_store *> &stores,
    bool guarded) const;

  /**
   *  Assign to a byte extract, as a byte update of the object it reads.
   *  Limitation: @p rhs must be a single byte, as a byte update replaces only
   *  one.
   */
  void symex_assign_byte_extract(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign through a 'concat' operation. These are generated when we fail to
   *  dereference something correctly, and generate a series of byte operations
   *  that we then stitch back together. When that's on the left hand side of an
   *  expression, this means that we have to decompose the right hand side into
   *  a series of byte assignments.
   *  @param lhs Concat to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to lhs
   *  @param guard Assignment guard.
   */
  void symex_assign_concat(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /**
   *  Assign to a struct bitfield that is read by shifting and masking an
   *  'index', 'byte_extract' or 'concat'.
   */
  void symex_assign_bitfield(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    bool hidden);

  /** Symbolic implementation of malloc. */
  expr2tc symex_malloc(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Implementation of realloc. */
  void symex_realloc(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Symbolic implementation of alloca. */
  expr2tc symex_alloca(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Shared implementation of alloca and malloc. */
  expr2tc symex_mem(
    bool is_malloc,
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Offer both outcomes C17 7.22.3p1 permits for a zero-sized malloc,
   *  under --malloc-zero-is-null. Widens @p alloc_guard and @p rhs. */
  void offer_malloc_zero_null(
    const expr2tc &size,
    expr2tc &rhs,
    guard2tc &alloc_guard);
  /** Allocate an array of infinite size. */
  expr2tc symex_mem_inf(
    const expr2tc &lhs,
    const type2tc &base_type,
    const guard2tc &guard);

  /** Give the new object @p id an SSA record. phi_function skips a name without
   *  one at the branch, so a write in a branch would apply on both paths
   *  (#6798). */
  void declare_dynamic_object(const irep_idt &id);
  /** Record a newly allocated object in the arrays that model pointers. */
  void track_new_pointer(
    const expr2tc &ptr_obj,
    const type2tc &new_type,
    const guard2tc &guard,
    const expr2tc &size = expr2tc());
  /** Records an alloca'd object on the current frame, to die when it returns */
  void record_frame_alloca(
    const expr2tc &lhs,
    const expr2tc &object,
    bool is_malloc);
  /** Symbolic implementation of free */
  void symex_free(const expr2tc &expr);
  /** Clear the valid bit of the object \p ptr points to, with no free checks */
  virtual void invalidate_object(const expr2tc &ptr);
  /** Symbolic implementation of c++'s delete. */
  void symex_cpp_delete(const expr2tc &code);
  /** Symbolic implementation of c++'s new. */
  void symex_cpp_new(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Symbolic implementation of printf */
  virtual void symex_printf(const expr2tc &lhs, expr2tc &code);
  /** Store an unrenamed sprintf or snprintf call's output in its
   *  destination buffer, when the format bounds that output's length.
   *  Returns the output's length, nil when nothing is stored. */
  expr2tc symex_sprintf_store(const code_printf2t &call);
  /** Make every byte of the object a sprintf-family call writes nondet. */
  void havoc_sprintf_destination(const expr2tc &dst);
  /** The output of an unrenamed sprintf or snprintf call: its characters
   *  before the NUL in `chars`, and its length, nil when unknown. */
  expr2tc sprintf_output(
    const code_printf2t &call,
    size_t fmt_idx,
    const type2tc &char_type,
    std::vector<expr2tc> &chars);
  /** The length of an unrenamed printf-family call's output whose constant
   *  format holds only text and %s or integer conversions with at most the
   *  '-' and '0' flags and a width, with its largest value in `max_len`; nil
   *  for any other format. With `chars`, also the output's characters of
   *  `char_type`, one per position up to `max_len`, when each is known. */
  expr2tc printf_output_length(
    const code_printf2t &call,
    size_t fmt_idx,
    size_t &max_len,
    const type2tc &char_type = type2tc(),
    std::vector<expr2tc> *chars = nullptr);
  /** The length of the conversion in format `f` whose specification starts at
   *  `i`, of the unrenamed `args[arg]`, advancing both past it and adding its
   *  largest value to `max_len`; `chars` receives its characters when known.
   *  Nil when it cannot be measured. */
  expr2tc printf_field_length(
    const std::string &f,
    size_t &i,
    const std::vector<expr2tc> &args,
    size_t &arg,
    size_t &max_len,
    std::function<expr2tc(const expr2tc &)> &chars);
  /** The characters a %s conversion prints for the unrenamed char pointer
   *  `ptr`, adding its largest value to `max_len`; nil unless `ptr` resolves
   *  to one byte array at a constant offset. `chars`, when given, receives
   *  the character at a position when `ptr` surely points there. */
  expr2tc string_length(
    const expr2tc &ptr,
    size_t &max_len,
    std::function<expr2tc(const expr2tc &)> *chars = nullptr);
  /** Claim that the byte array the unrenamed char pointer `ptr` resolves to
   *  holds a NUL at or after its offset; nothing unless it resolves to one
   *  byte array at a constant offset. */
  void claim_nul_terminated(const expr2tc &ptr);
  /** Check the original operand `arg` of a %s or %p conversion: the read of
   *  a %s string, plus the --printf-check claims; `reads_to_nul` is false
   *  when a precision or length modifier changes what %s reads. */
  void
  check_printf_pointer_arg(char spec, bool reads_to_nul, const expr2tc &arg);
  /** Check the read of a non-constant format string, the unrenamed operand
   *  `fmt` (C11 7.21.6.1p2). */
  void check_printf_format(const expr2tc &fmt);
  /** Store an unrenamed sprintf-family call's output and return the length
   *  that call returns: the stored length, or for printf, fprintf and dprintf
   *  with a used result, printf_output_length. Nil when unknown. */
  expr2tc printf_return_length(
    const expr2tc &lhs,
    const code_printf2t &call,
    size_t fmt_idx);
  /** Assume a printf-family call's return value equals the length of its
   *  output, when both are known, or is negative when `may_fail`. */
  void assume_printf_length(
    const expr2tc &retval,
    const expr2tc &len,
    bool may_fail);
  /** Assume a printf-family call's return value lies in [lo, hi], or is -1
   *  when `may_fail`. */
  void assume_printf_range(
    const expr2tc &retval,
    const BigInt &lo,
    const BigInt &hi,
    bool may_fail);
  /** Point an asprintf/vasprintf call's `strp` at a fresh heap buffer of
   *  `retval` + 1 bytes, allocated only when `retval` is non-negative. When
   *  the result is discarded (`retval` nil) the buffer is 1 byte. */
  void symex_asprintf_buffer(const expr2tc &strp, const expr2tc &retval);
  /** The arguments an unrenamed printf-family call formats: its operands
   *  after the format, or for vsprintf and vsnprintf those
   *  recover_va_list_args recovers, empty when it cannot. */
  std::vector<expr2tc> printf_args(const code_printf2t &call, size_t fmt_idx);
  /** Write through each %n operand `formatter` recorded the number of
   *  characters output before it (C11 7.21.6.1p8). */
  void assign_printf_percent_n(const printf_formattert &formatter);
  /** The string the renamed `arg` points to, as a constant, when it points
   *  into a char array whose current elements are constant up to a NUL;
   *  otherwise `arg` itself. */
  expr2tc fold_printf_char_array(const expr2tc &arg);
  /** Run `formatter` over an unrenamed printf-family call; false when the
   *  format is not a constant. `constant_args` is set when every argument
   *  is a constant. */
  bool format_printf_output(
    const code_printf2t &call,
    size_t fmt_idx,
    printf_formattert &formatter,
    bool &constant_args);
  /** Recover the variadic arguments hidden behind a va_list operand of a
   *  v*printf-family call (vprintf/vfprintf/vsprintf/vsnprintf/vasprintf).
   *  Succeeds only under conservative conditions guaranteeing the mapping is
   *  exact: the call must sit in the variadic function's own frame, the
   *  va_list operand must be one of that function's own non-parameter
   *  locals, and no va_arg may have been consumed in the activation yet. On
   *  success fills `out` with the activation's unrenamed va_arg symbols (in
   *  declaration order) and returns true; otherwise returns false and the
   *  caller must keep treating the arguments as unreliable (sound fallback).
   *  @param call The original (unrenamed) printf side effect.
   *  @param fmt_idx Index of the format-string operand within `call`.
   *  @param out Receives the recovered argument expressions on success. */
  bool recover_va_list_args(
    const code_printf2t &call,
    size_t fmt_idx,
    std::list<expr2tc> &out);
  /** Symbolic implementation of scanf, fscanf and sscanf */
  void symex_input(const code_function_call2t &expr);
  /** Havoc the bytes one scanf conversion writes through `operand`;
   *  `store_bytes` is 0 for %s and %[. */
  void symex_scanf_store(
    const dereference_callbackt::internal_item &item,
    const expr2tc &operand,
    uint64_t store_bytes,
    const guard2tc &stored);
  /** Point the `char *` one %ms, %m[ or %mc conversion writes through `operand`
   *  at a fresh heap buffer: of `store_bytes` bytes, or when that is 0 of a
   *  string of up to `field_width` characters, or any number if that is 0. */
  void symex_scanf_allocate(
    const expr2tc &operand,
    uint64_t store_bytes,
    uint64_t field_width,
    const guard2tc &stored);
  /** Symbolic implementation of va_arg */
  void symex_va_arg(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Resolve a va_list expression to the l1 identity record of the local
   *  variable backing it; nullopt when it cannot be pinned down to one. */
  std::optional<renaming::level2t::name_record>
  va_list_l1_record(const expr2tc &va_list_expr) const;
  /** The l1 identity records of the local va_lists a pointer-valued
   *  expression may point to. */
  std::vector<renaming::level2t::name_record>
  va_list_pointee_records(const expr2tc &va_list_expr) const;
  /** Whether the va_list denoted by this expression is known (or assumed)
   *  to have been initialised by va_start/va_copy. va_lists whose base
   *  cannot be resolved to a local variable's symbol are conservatively
   *  assumed started. */
  bool va_list_is_started(const expr2tc &va_list_expr) const;
  /** Record the started-by-va_start state of the va_list denoted by this
   *  expression, and the va_arg index it reads next, if known (nil if not).
   *  No-op if the base cannot be resolved to a local variable's symbol. A
   *  pointer va_list is also made to point at itself in the value set. */
  void va_list_mark_started(
    const expr2tc &va_list_expr,
    bool started,
    const expr2tc &cursor);
  /** va_start: the va_list reads this frame's first variadic argument next. */
  void va_list_start(const expr2tc &va_list_expr);
  /** The l1 symbol holding the va_arg index a local va_list reads next. It is
   *  an SSA variable so that a va_arg on one branch moves it on that branch
   *  only. */
  expr2tc va_list_cursor_symbol(const renaming::level2t::name_record &rec);
  /** The cursor symbol of a started local va_list; nil when its cursor is
   *  not known, and the frame's cursor applies. */
  expr2tc va_list_cursor(const expr2tc &va_list_expr);
  /** The records va_list_frame looks for: a va_copy destination's are those
   *  of the va_list it was copied from. */
  std::vector<renaming::level2t::name_record>
  va_list_owner_records(const expr2tc &va_list_expr) const;
  /** va_copy: start dst as src is, reading where src reads next. */
  void va_list_copy(const expr2tc &dst, const expr2tc &marker_src);
  /** The va_arg index a va_list reads next; nil when it is not known. */
  expr2tc va_list_next_index(const expr2tc &va_list_expr);
  /** A pointer va_list parameter is a copy of the caller's va_list (C11
   *  7.16p3), so on first use it gets a cursor of its own, starting where
   *  that va_list reads next. */
  void va_list_adopt_parameter(const expr2tc &va_list_expr);
  /** The frame whose variadic arguments a va_list reads: the activation that
   *  declared it, which is a caller's when the va_list was passed down.
   *  Falls back to the current frame when that cannot be pinned down. */
  goto_symex_statet::framet &va_list_frame(const expr2tc &va_list_expr);

  /**
   *  Replace each nondet side effect in an expression with a fresh symbol,
   *  which is left as a free variable.
   *  @param expr Expr to search for nondet side effects.
   */
  void replace_nondet(expr2tc &expr);

  /** Fetch a reference to the global dynamic object counter. */
  virtual unsigned int &get_dynamic_counter() = 0;
  /** Fetch a reference to the global nondet symbol counter. */
  virtual unsigned int &get_nondet_counter() = 0;
  /**
   *  Whether \p assumption is false; under --smt-symex-assume this asks the
   *  solver, except with --check-vacuity.
   */
  bool is_assume_false(const expr2tc &assumption);

  /** Stop only the current thread where \p cond holds: a loop or recursion
   *  needs one more iteration or call past its bound, or an assumption fails.
   *  Returns false when this must be an assumption on the whole equation
   *  instead. */
  virtual bool halt_thread_at_bound(const expr2tc &)
  {
    return false;
  }

  /** Whether the heap object \p object is allocated, or nil to read the
   *  operational model's valid bit. */
  virtual expr2tc shared_heap_live(const expr2tc &)
  {
    return expr2tc();
  }

  /** The size of the heap object \p object, or nil to read the operational
   *  model's size. */
  virtual expr2tc shared_heap_size(const expr2tc &)
  {
    return expr2tc();
  }

  // Members

  /** Options we're working with */
  optionst &options;
  /**
   *  Name of the goto guard symbols.
   *  @see guard_identifier
   */
  irep_idt guard_identifier_s;
  /**
   *  Cap on one recorded copy definition's flattened node count:
   *  canonicalization doubles nested arithmetic chains per link, and
   *  an oversized definition costs more to match than it prunes.
   */
  static constexpr size_t max_copy_definition_nodes = 64;
  /**
   *  Defining condition of each L2 guard symbol generation: the renamed,
   *  simplified rhs symex_goto assigned it. symex_goto uses it to resolve
   *  path-guard conjuncts back to branch conditions, which level2 renaming
   *  cannot do, as it never substitutes into symbols that are already level2.
   *  Each generation is assigned exactly once, so one map serves the whole
   *  symex object. Keyed by the L2-qualified symbol name, so that a lookup
   *  never deep-compares expression trees. Persistent, like the maps below: a
   *  forked execution state copies it in O(1).
   */
  persistent_map<irep_idt, expr2tc, irep_id_hash> guard_definitions;
  /**
   *  Copy chains between L2 symbol generations: lhs generation -> the
   *  stable value it was unconditionally assigned — a (possibly
   *  typecast) L2 symbol, or a pure bitvector computation over such
   *  leaves (the operand-split idiom). Values are canonicalized at
   *  insertion, so one substitution pass reaches the root of a chain.
   *  Path-guard subsumption uses this to rewrite branch conditions onto a
   *  common basis before comparing them structurally: a value handed across a
   *  call boundary gets a fresh symbol at every hop, so a callee's re-check of
   *  a caller-established condition would otherwise never match. Deliberately
   *  NOT fed into constant propagation: substituting copies globally slices
   *  away the originals' assignments and degrades counterexamples.
   */
  persistent_map<irep_idt, expr2tc, irep_id_hash> copy_definitions;
  /**
   *  The index and the pointer byte that an L2 generation of a byte array
   *  stored. A read of it names the generation and the index, so the pointer
   *  is found there. Carried in the array's value instead, the bytes would
   *  reach the formula, which is slow to solve where paths merge.
   */
  persistent_map<irep_idt, std::pair<expr2tc, expr2tc>, irep_id_hash>
    stored_pointer_bytes;
  /**
   *  prefix_index's result per and-chain node of a path guard. A node is
   *  the cached base of one guard prefix, and a guard grows by appending
   *  to that base, so a goto extends the index of its guard's longest
   *  indexed prefix instead of rescanning every conjunct (#9150). Never
   *  stale: conjuncts are L2, which renaming leaves alone, and the two maps
   *  above bind each generation once.
   */
  persistent_map<expr2tc, conjunct_indext, irep2_hash> guard_prefix_index;

  struct deferred_assumptiont
  {
    expr2tc guard;
    expr2tc cond;
    symex_targett::sourcet source;
    unsigned loop_number;
  };
  /** Assumptions defer_assumption() holds back, in program order. */
  std::vector<deferred_assumptiont> deferred_assumptions;
  /** Set while claim() handles a Python assert's own condition, which needs
   *  no deferred assumption. */
  bool claim_skips_deferred = false;
  /** Set while claim() handles a user claim --check-vacuity probes. */
  bool claim_probes_vacuity = false;
  /// The source-level pointer the dereference check being claimed is about;
  /// nil for any other claim.
  expr2tc claim_pointer;

  /** The renamed byte size each heap object was allocated with, by symbol.
   *  __ESBMC_alloc_size holds it too, but symex cannot read that array back,
   *  so a DYNAMIC_SIZE loop bound would never become constant. */
  std::unordered_map<irep_idt, expr2tc> dynamic_object_sizes;

  /** Loop numbers. */
  unsigned first_loop;
  /** Base case: loops cut at the unwinding bound, already recorded.
   *  Inductive step: the loops the base case at the same k cut, read from
   *  the option "kind-base-cut-loops"; nullopt when no base case at this k
   *  ran. */
  std::set<unsigned> cut_loops;
  std::optional<std::set<unsigned>> base_case_cut_loops;
  /** Per instruction, the outermost loop enclosing it in its function, keyed
   *  by instruction address. Built for the inductive step only. */
  std::shared_ptr<const std::unordered_map<const void *, unsigned>>
    outermost_loop;
  /** Outermost loops that run as one instance per execution. */
  std::shared_ptr<const std::set<unsigned>> single_instance_loops;
  /** Number of assertions executed. */
  unsigned total_claims;
  /** Number of assertions remaining to be discharged. */
  unsigned remaining_claims;
  /** Number of assertions that were trivially verified. */
  unsigned simplified_claims;
  /** Loops and recursions cut off at the unwinding bound with no unwinding
   *  assertion to flag it, i.e. under --no-unwinding-assertions (which the
   *  coverage modes force on whenever --unwind is given). Exploration stopped
   *  there silently, so a coverage percentage measured on such a run is a
   *  lower bound: goals past the bound were never reached (issue #6387). */
  unsigned bounded_loop_truncations = 0;
  /** Reachability tree we're working with. */
  reachability_treet *art1;
  /** Unwind bounds, loop number -> max unwinds. */
  std::map<unsigned, BigInt> unwind_set;
  /** Unwind bounds by function name and per-function loop index (0-indexed),
   *  (function name, loop index) -> max unwinds. */
  std::map<std::pair<std::string, unsigned>, BigInt> unwind_func_set;
  /** Mapping global loop ID -> (function name, per-function loop index). */
  std::map<unsigned, std::pair<std::string, unsigned>> loop_id_to_func_index;
  /** Global maximum number of unwinds. */
  BigInt max_unwind;
  /** Online interval domain: guard pruning is on by default (disable with
   *  --no-interval-symex-guard); assertion pruning via --interval-symex-assert
   *  discharges claims proven TRUE. */
  std::optional<interval_domaint> interval_domain_state;
  /** Namespace we're working in. */
  const namespacet &ns;
  /** Context we're working with */
  contextt &new_context;
  /** GOTO functions that we're operating over. */
  const goto_functionst &goto_functions;
  /** Target listening to the execution trace */
  std::shared_ptr<symex_targett> target;
  /** Target thread we're currently operating upon */
  goto_symex_statet *cur_state;
  /** Symbol names for modelling arrays.
   *  These irep_idts contain the names of the arrays being used to store data
   *  modelling what pointers are active, which are freed, and so forth. They
   *  can change between C and C++, unfortunately. */
  irep_idt valid_ptr_arr_name, alloc_size_arr_name, dyn_info_arr_name;
  /** All allocated objects, for the memory leak checks at the end of the
   *  program. */
  std::list<allocated_obj> dynamic_memory;

  /** Per-callee history of uninterpreted-function applications the SMT backend
   *  cannot encode natively, keyed on the mangled callee name. Each entry pairs
   *  the renamed argument terms with the symbol standing for that application's
   *  result, so a later call can be Ackermannised against it.
   *  @see symex_uninterpreted_function */
  std::map<irep_idt, std::vector<std::pair<std::vector<expr2tc>, expr2tc>>>
    uf_applications;

  /** Assume equal arguments imply an equal result against every earlier
   *  application of \p identifier, and record this one.
   *  @see symex_uninterpreted_function */
  void assume_uf_congruence(
    const irep_idt &identifier,
    const irep_idt &name,
    const std::vector<expr2tc> &arguments,
    const expr2tc &result,
    const type2tc &ret_type);

  /** Level-1 identities (base name, activation, thread) of va_list objects
   *  initialised by va_start, or by va_copy from a started source, and
   *  whether each has a cursor symbol of its own. Keyed on
   *  the l1 renaming so the same object is recognised across frames (a
   *  va_list reached through a pointer dereferences to the owning
   *  activation's l1 name) and across recursion or loop re-declaration (each
   *  DECL of a va_list bumps the l1 number, as va_start takes its address, so
   *  a fresh activation needs a fresh va_start).
   *  Insertion ignores the path guard, over-approximating towards "started",
   *  so a conditional va_start can never yield a false positive. */
  std::unordered_map<
    renaming::level2t::name_record,
    bool,
    renaming::level2t::name_rec_hash>
    va_started;
  /** For each va_copy destination, the local va_list whose frame's variadic
   *  arguments it reads, so a copy made in a callee reads the caller's. */
  std::unordered_map<
    renaming::level2t::name_record,
    renaming::level2t::name_record,
    renaming::level2t::name_rec_hash>
    va_copied_from;

  /** --no-return-value-opt: disable the return value optimization. */
  bool no_return_value_opt;
  /** Limit size, in bits, for a single stack frame */
  unsigned long stack_limit;
  /** Limit size, in bits, for every live stack frame taken together. Catches
   *  overruns that come from call depth rather than from one oversized
   *  frame, which stack_limit alone cannot see (esbmc/esbmc#4605). */
  unsigned long total_stack_limit;
  /** Depth limit, as given by the --depth option */
  unsigned long depth_limit;
  /** --break-at: number of the instruction to trap to the debugger at. Zero
   *  means no trap, so instruction zero cannot be trapped at. */
  unsigned long break_insn;
  /** --memory-leak-check: check for memory leaks. */
  bool memory_leak_check;
  /** --no-reachable-memory-leak: exclude objects that are still reachable via
   *  global pointers from the memory leak check. */
  bool no_reachable_memleak;
  /** --no-assertions: do not check user assertions. */
  bool no_assertions;
  /** Corresponds to the option --check-vacuity */
  bool check_vacuity;
  /** --no-simplify: do not simplify expressions. */
  bool no_simplify;
  /** --no-unwinding-assertions: do not insert unwinding assertions. */
  bool no_unwinding_assertions;
  /** --partial-loops: continue past a loop's unwinding bound. */
  bool partial_loops;
  /** Whether we're doing k-induction: --k-induction or
   *  --k-induction-parallel. */
  bool k_induction;
  /** Whether a strategy runs k steps: k-induction, incremental BMC,
   *  falsification or termination. */
  bool k_step;
  /** --base-case: this is a k-induction base case. */
  bool base_case;
  /** --forward-condition: this is a k-induction forward condition. */
  bool forward_condition;
  /** --inductive-step: this is a k-induction inductive step. */
  bool inductive_step;
  /** may_stay_unresolved of the instruction symex_step runs; an intrinsic runs
   *  with source.pc already past its call. */
  bool step_may_stay_unresolved = false;

  /** The objects assigned so far, on any path, to the variable that says which
   *  object the Rust frontend's tracked byte is in. */
  std::unordered_set<std::string> rust_tracked_objects;
  /** Whether each of those assignments named its object. */
  bool rust_tracked_objects_known = true;
  /** Cached from --validate-violation-witness; checked on every
   * branch/intrinsic. */
  bool validate_witness;
  expr2tc witness_cursor;

  /** The objects found by the last INTERNAL mode dereference. The dereference
   *  code fills this list for its caller to inspect; callers clear it first. */
  std::list<dereference_callbackt::internal_item> internal_deref_items;

  /** The free values that stand for unresolvable locations read since the last
   *  step that may have changed memory. Symex runs through every step between
   *  two reads on any path, so no path writes between a read and its entry's
   *  reuse (#5369). */
  std::vector<std::pair<dereference_callbackt::read_locationt, expr2tc>>
    unresolved_reads;

  /** Drop unresolved_reads if a pointer may reach \p object, which is written
   *  or whose lifetime changes. */
  void forget_unresolved_reads(const irep_idt &object);

  /** Fail an intrinsic's write to @p object, made when @p cond holds, if the
   *  object is read-only, as valid_check does for a WRITE-mode dereference. */
  void check_read_only_write(const expr2tc &object, const expr2tc &cond);

  /** dereferencet::is_read_only in the current state. */
  bool is_read_only(const expr2tc &object);

  /** An object an intrinsic writes, and the condition under which it does. */
  struct write_targett
  {
    expr2tc object;
    guard2tc guard;
  };

  /** Append internal_deref_items to @p targets, each guarded by @p base and
   *  its pointer guard, renamed now: a later write may change the pointer. */
  void collect_write_targets(
    const guard2tc &base,
    std::vector<write_targett> &targets);

  /** Assign each target a nondet value; a string literal is reported by
   *  check_read_only_write and left unchanged. */
  void write_nondet_targets(const std::vector<write_targett> &targets);

  /** Analyze a call's arguments for shared reads. This must precede
   *  symex_function_call_code(), which may rename an argument to a constant and
   *  so hide the read from context-switch decisions. */
  virtual void analyze_args(const expr2tc &expr) = 0;
  /** Key the reads the memcpy/memmove/memcmp/memchr intrinsics perform, which
   * symex carries out internally rather than through a dereference (#7826). */
  void key_intrinsic_pointer_reads(
    const code_function_call2t &call,
    const irep_idt &id);
  friend void build_goto_symex_classes();
};

class symex_dereference_statet : public dereference_callbackt
{
public:
  symex_dereference_statet(
    goto_symext &_goto_symex,
    goto_symext::statet &_state)
    : goto_symex(_goto_symex), state(_state)
  {
  }

protected:
  goto_symext &goto_symex;
  goto_symext::statet &state;

  /// The pointer that \p expr, a part of the current instruction, dereferences
  /// and symex evaluates as \p pointer; nil if it dereferences no such pointer.
  expr2tc source_pointer(const expr2tc &expr, const expr2tc &pointer) const;

  void dereference_failure(
    const std::string &property,
    const std::string &msg,
    const guard2tc &guard,
    const expr2tc &pointer) override;

  void dereference_assume(const guard2tc &guard) override;

  void unresolved_write(const guard2tc &guard) override;

  void get_value_set(
    const expr2tc &expr,
    value_setst::valuest &value_set,
    bool may_fold) override;

  void rename(expr2tc &expr) override;

  bool resolve_ptr_mem(expr2tc &expr) override;

  expr2tc *unresolved_read(const read_locationt &location) override;

  void
  dump_internal_state(const std::list<struct internal_item> &data) override;
  bool is_live_variable(const expr2tc &sym) override;
  bool is_immutable_now(const expr2tc &sym) override;

  /// The active stack frame in which the level 1 variable \p sym is live, or
  /// nullptr.
  const goto_symex_statet::framet *live_frame(const expr2tc &sym) const;
};

namespace goto_symex_utils
{
/**
 * Computes the value of an object after a memcpy into it.
 *
 * @param src The source expression from which bytes are copied.
 * @param dst The destination expression to which bytes are copied.
 * @param num_of_bytes The number of bytes to copy from src to dst.
 * @param src_offset The offset in src from which the bytes start.
 * @param dst_offset The offset in dst at which the bytes are written.
 *
 * @returns The value of dst after the memcpy, or nil if it cannot be
 * constructed.
 *
 * Example (little endian):
 * @code
 * expr2tc src = constant_int2tc(get_uint_type(32), BigInt(0xdeadbeef));
 * expr2tc dst = constant_int2tc(get_uint_type(32), BigInt(0x12345678));
 *
 * // Copies the byte 0xbe; the result has the value 0x12be5678.
 * expr2tc result = gen_byte_memcpy(src, dst, 1, 1, 2);
 * @endcode
 */
expr2tc gen_byte_memcpy(
  const expr2tc &src,
  const expr2tc &dst,
  size_t num_of_bytes,
  size_t src_offset,
  size_t dst_offset);

/**
 * Whether `name` is the goto-program return-value temp for an `alloca` /
 * `__builtin_alloca` call, i.e. exactly matches
 * `<L1-prefix?>return_value$_alloca$<digits>` or
 * `<L1-prefix?>return_value$___builtin_alloca$<digits>`.  Only these
 * allocations die with their frame; the models' `__ESBMC_alloca` outlives it.
 *
 * A substring check for `_alloca$` would also match user identifiers, such as a
 * method named `alloca$te`, and free objects not from alloca (#2095).
 */
bool is_alloca_return_value_name(const std::string &name);
} // namespace goto_symex_utils

#endif
