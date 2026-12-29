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
 *  Primay symbolic execution class.
 *  Contains very little state data, instead implements a large number of
 *  methods that actually perform the symbolic execution and keep data
 *  elsewhere. Interprets actual GOTO functions. Fixes up assignments and
 *  formats operations into something suitable for being fed to the symex
 *  target object. Also maintains renaming hierarchies, call stacks, pointer
 *  tracking goo.
 */

class goto_symext
{
public:
  /**
   *  Default constructor. Performs base initialization, storing namespace
   *  and the symex target we'll be assigning at.
   *  @param _ns Namespace we'll be working in.
   *  @param _new_context Context we'll be working in.
   *  @param _target Symex target that actions will be recorded into.
   *  @param opts Options we'll be running with.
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

public:
  /** Records for dynamically allocated blobs of memory. */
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
    /** Symbol identifying the pointer that was allocated. Must have ptr type */
    expr2tc obj;
    /** Guard when allocation occured. */
    guard2tc alloc_guard;
    /** Record if the object is automatically desallocated (allocated with
     * alloca). */
    bool auto_deallocd;
    /** The object name */
    std::string name;
  };

  friend class symex_dereference_statet;
  friend class bmct;
  friend class reachability_treet;

  typedef goto_symex_statet statet;

  /**
   *  Class recording the outcome of symbolic execution.
   *  Contains the things that are of interest to the BMC class: The object
   *  containing the symex equation (or otherwise, the symex target), as well
   *  as the list of claims that have been recorded (and how many are already
   *  satisfied).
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
    /// Carried out of exploration rather than read back from live state:
    /// under --schedule the current frame is already dangling by the time
    /// bmct looks (issue #6423).
    unsigned int bounded_loop_truncations;
  };

  /**
   *  Return identifier for goto guards.
   *  These guards are symbolic names for the truth of a guard on a GOTO jump.
   *  Assertions and other activity during the course of symbolic execution
   *  encode these execution guard in them.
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
   *  the value it was assigned. Used by path-guard subsumption to
   *  compare branch conditions from different scopes structurally; the
   *  result is for comparison only and is never fed back into the
   *  symex state or the SSA equation.
   *  @param expr Expression to rewrite; modified in place.
   *  @return true if any substitution was made.
   */
  bool chase_copies(expr2tc &expr) const;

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
   *  Create a symex result for this run.
   */
  goto_symext::symex_resultt get_symex_result();

  /**
   *  Symbolically execute one instruction.
   *  Essentially a despatcher. Performs some renaming and dereferencing, then
   *  hands off an expression to be claimed, or assigned, or possibly for some
   *  control flow beating to occur (goto, func call, return). Threading
   *  specific operations are handled by execution_statet, which overrides
   *  this.
   *  @param art Reachability tree we're working with.
   */
  virtual void symex_step(reachability_treet &art);

  /**
   *  Perform accounting checks / assertions at end of a program run.
   *  This should contain anything that must happen at the end of a program run,
   *  for example assertions about dynamic memory being freed.
   */
  virtual void add_memory_leak_checks();

protected:
  /**
   *  Perform simplification on an expression.
   *  Essentially is just a call to simplify, but is guarded by the
   *  --no-simplify option being turned off.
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
   *  Finds dereference expressions within expr, takes the set of things that
   *  it might point at, according to value set tracking, and builds an
   *  if-then-else list of concrete references that it might point at.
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
   *  Perform GOTO jump using current instruction.
   *  Handle a GOTO jump between locations. This isn't just the factor of there
   *  being jumps where the guards are nondeterministic, it's that we have to
   *  handle editing the unwind bound when these things occur, and set up state
   *  merges in the future to handle each path thats taken.
   *  @param old_guard Branch guard, dereferenced but not yet L2-renamed
   *                   (symex_goto renames it itself).
   */
  virtual void symex_goto(const expr2tc &old_guard);

  /**
   *  Hook called when a step parks a merge_statet snapshot for a deferred
   *  merge — a GOTO forking off its sibling arm, or a RETURN parking the
   *  continuation at end_of_function. Used by execution_statet to record an
   *  explicit reference to that path on the active transition result, so it
   *  can be preserved across context switches without re-discovering it by
   *  scanning merge_state_map. No-op for non-concurrent symex.
   */
  virtual void record_parked_path(
    goto_programt::const_targett /*target*/,
    statet::merge_state_listt::iterator /*parked*/)
  {
  }

  /**
   *  Perform interpretation of RETURN instruction.
   *  @param code return statement.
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
   *  Interpret an OTHER instruction.
   *  These can take many forms; memory management functions are OTHERs for
   *  example (ideally they should be intrinsics...), but also printf and
   *  inline asm are handled here.
   */
  void symex_other(const expr2tc &code);

  /**
   *  Interpret an DECL instruction.
   *  It creates renamed symbols. These names are all the names of local
   *  variables, renamed to level 1. We also bump up the level 1 renaming
   *  number, effectively making all the local variables new instances of those
   *  variables (which is what entering a function and declaring variables
   *  does).
   */
  virtual void symex_decl(const expr2tc &code);

  /**
   *  Interpret an DEAD instruction.
   *  It calls free on alloca'd symbols and erase the symbols from the
   *  propagation map.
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

  /**
   *  Interpret an ASSUME instruction.
   */
  void symex_assume();

  /**
   *  Interpret an ASSERT instruction.
   */
  void symex_assert();

public:
  /// Optional Bi-KIND observers. The bound hook can request extra base
  /// iterations; neither observer adds claims to the program.
  std::function<void(goto_symex_statet &, const symex_targett &)> mark_loop;
  std::function<uint64_t(
    goto_symex_statet &,
    const symex_targett &,
    const expr2tc &,
    uint64_t)>
    match_loop;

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
   *  Perform incremental SMT solving for assert and assume statements.
   *  @param expr Expression that must be checked.
   *  @param msg Textual message explaining assertion.
   *  @return True if incremental solving conclusively resolved the claim
   *          (held, or refuted with a counterexample recorded); false if
   *          the result was unknown.
   */
  bool check_incremental(const expr2tc &expr, const std::string &msg);

  /**
   *  Perform an assertion.
   *  Encodes an assertion that the expression claimed is always true. This
   *  adds the requirement that the current state guard is true as well.
   *  @param expr Expression that must always be true.
   *  @param msg Textual message explaining assertion.
   */
  virtual void claim(
    const expr2tc &expr,
    const std::string &msg,
    bool user_assertion = false);

  /**
   *  Whether an earlier base case of this k-step run already violated the claim
   *  \p msg of the current instruction. The closing phases then neither assert
   *  it, which would keep them from ever holding, nor assume it, as it is
   * false.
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
   *  Perform an assertion.
   *  Adds to target an assertion that must be checked.
   *  @param assertion Assertion that must be checked.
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
   *  Perform an assumption.
   *  Adds to target an assumption that must always be true.
   *  @param assumption Assumption that must always be true.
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
   *  Merge converging states into current state.
   *  Jumps forwards are handled by recording a merge of the current state in
   *  the future; then when we hit that future state, a phi function is
   *  performed that joins the states converging at this point, according to
   *  the truth of their guards.
   */
  void merge_gotos();

  /**
   *  Merge pointer tracking value sets in a phi function.
   *  See merge_gotos - when we're merging states together due to previous
   *  jumps, this function implements the merging of pointer tracking data.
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
   *  Join a previous jump's merge snapshot into the active thread state.
   *  This combines together two thread states by using if-then-elses to decide
   *  the new value of a variable, according to the truth of the guards of the
   *  states being joined.
   *  @param merge_state Previous jump snapshot to be merged into the current
   *  state.
   */
  void phi_function(const statet::merge_statet &merge_state);

  /**
   *  Test whether unwinding bound has been exceeded.
   *  This looks up a look number, checks the limit on unwindings against the
   *  given number of unwinds already performed, and returns whether that limit
   *  has been exceeded.
   *  @param source Program location to check for loops against.
   *  @param unwind Number of unwinds that have already occured.
   *  @return True if we've unwound past the unwinding limit.
   */
  bool get_unwind(
    const symex_targett::sourcet &source,
    const BigInt &unwind,
    const expr2tc &back_guard);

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
   *  Encode unwinding assertions and assumption.
   *  If unwinding assertions are on, assert that the unwinding bound is not
   *  exceeded. If partial loops are off, assume that the unwinding bound was
   *  not exceeded. Otherwise, just continue execution.
   *  @param guard Current state guard.
   */
  void loop_bound_exceeded(const expr2tc &guard);

  /// Records that a loop was cut off at the unwinding bound with nothing to
  /// flag it. Virtual because --schedule runs each path in its own execution
  /// state, so the count also has to accumulate outside them.
  virtual void note_bounded_loop_truncation()
  {
    ++bounded_loop_truncations;
  }

  // function calls

  /**
   *  Pop a stack frame.
   *  This frees/removes the top stack frame, and removes any relevant local
   *  variables from the l2 renaming, and value set tracking.
   */
  void pop_frame();

  /**
   *  Whether `base` is a user-defined Python class instance that follows
   *  garbage-collected lifetime semantics (issue #4773). Such objects are kept
   *  alive past their defining frame so references captured into a returned or
   *  otherwise escaping aggregate stay valid, matching CPython (which heap-
   *  allocates objects and frees them only when unreachable). Internal Python
   *  model aggregates (tuples, dicts, and the list/slice/object/type
   *  operational-model structs) are excluded: they manage their own
   *  representation and must not have frame teardown skipped.
   */
  bool is_python_gc_object(const symbolt *base) const;

  /**
   *  Create assignment for return statement.
   *  Generate an assignment to the return variable from this return statement.
   *  @param assign Assignment expression. Output.
   *  @param code The return statement we're interpreting.
   *  @return True if a return assignment was generated.
   */
  bool make_return_assignment(expr2tc &assign, const expr2tc &code_return);

  /**
   *  Perform function call.
   *  Handles all kinds of function call instructions, symbols or function
   *  pointers.
   *  @param call Function call we're working on.
   */
  void symex_function_call(const expr2tc &call);

  /**
   *  End a functions interpretation.
   *  This routine pops a stack frame, and returns control to the caller;
   *  except in the case of function pointer interpretation, where we instead
   *  switch to interpreting the next pointed to function.
   */
  void symex_end_of_function();

  /**
   *  Handle an indirect function call, to a pointer.
   *  Finds all potential targets, and sets up calls to them with the
   *  appropriate guards and targets. They are then put in a list, the first
   *  one run, then at the end of each of these function calls we switch to
   *  the next in the list. Finally, when the insn after the func ptr call is
   *  run, all func ptr call states are merged in.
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
   *  value in each object its pointer arguments may reach (#12005). */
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
   *  function as a genuine uninterpreted function: assign the return an
   *  uninterpreted_func2t application of the (mangled) callee to its renamed
   *  arguments. Functional congruence (equal arguments imply an equal result)
   *  is enforced downstream by the SMT backend's native uninterpreted-function
   *  support, not here. The concrete body, if present, is deliberately ignored
   *  (CBMC semantics). Returns true when the call was handled here (caller must
   *  then advance the program counter).
   *  @param call The function-call code being executed.
   *  @param identifier The (mangled) callee symbol name.
   */
  bool symex_uninterpreted_function(
    const code_function_call2t &call,
    const irep_idt &identifier);

  /**
   *  Discover whether recursion bound has been exceeded.
   *  @see get_unwind
   *  @param identifier Name of function to consider recursion of.
   *  @param unwind Number of times its been unwound already.
   *  @return True if unwind recursion has been exceeded.
   */
  bool get_unwind_recursion(const irep_idt &identifier, BigInt unwind);

  /** Claim, assume or halt at a call to \p identifier past its recursion
   *  bound. */
  void recursion_bound(
    const goto_functiont &goto_function,
    const irep_idt &identifier);

  /** Convert an actual argument to its parameter's type, claiming the call
   *  undefined when the two are incompatible. */
  expr2tc argument_value(
    const type2tc &arg_type,
    const expr2tc &rhs,
    const irep_idt &identifier);

  /**
   *  Join up function arguments.
   *  Assigns the value of arguments to a function to the actual argument
   *  variables of the function being called.
   *  @param function_type type containing argument types of func call.
   *  @param arguments The arguments to assign to function arg variables.
   *  @return the va_index for this function, if any, otherwise UINT_MAX
   */
  unsigned int argument_assignments(
    const irep_idt &function_identifier,
    const code_type2t &function_type,
    const std::vector<expr2tc> &arguments);

  /**
   *  Setup next function in a chain of func ptr calls.
   *  @see symex_function_call_deref
   *  @param first Whether this is the first func ptr invocation.
   *  @return True if a function pointer invocation was set up.
   */
  bool run_next_function_ptr_target(bool first);

  /**
   *  Run an intrinsic, something prefixed with __ESBMC.
   *  This looks through a set of intrinsic functions that are implemented in
   *  ESBMC, and calls the appropriate one. Examples include starting a thread,
   *  ending a thread, switching to another thread.
   *  @param call Function call being performed.
   *  @param art Reachability tree we're operating on.
   *  @param symname Name of intrinsic we're calling.
   */
  void run_intrinsic(
    const code_function_call2t &call,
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
  /** Yield, always switching away from this thread */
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
  /** Really atomic start/end - atomic blocks that just disable ileaves. */
  void intrinsic_really_atomic_begin(reachability_treet &art);
  /** Really atomic start/end - atomic blocks that just disable ileaves. */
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
  /**
   * @brief Intrinsic call for C memset function call
   *
   * This will either invoke our operational model (at string.c)
   * or try to compute the resulting value directly
   *
   * @param art
   * @param func_call memset function call
   */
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

  /**
   * @brief Intrinsic call for C memcpy function call
   *
   * This will either invoke our operational model (at string.c)
   * or try to compute the resulting value directly
   *
   * @param art
   * @param func_call memcpy function call
   */
  void intrinsic_memcpy(
    reachability_treet &art,
    const code_function_call2t &func_call);

  /**
   * @brief Intrinsic call for C memchr function call
   *
   * This will either invoke our operational model (at string.c)
   * or build the result pointer directly: it scans the first n bytes of the
   * object pointed to by buf and returns a pointer to the first byte equal to
   * the (unsigned char) value ch, or NULL if no such byte is found.
   *
   * @param art
   * @param func_call memchr function call
   */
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
   *  and the range is claimed to fit both objects (#11265). Returns false,
   *  changing nothing, unless each pointer resolves to one byte array and the
   *  destination is writable. */
  bool memcpy_dynamic(
    const expr2tc &dst_arg,
    const expr2tc &src_arg,
    const expr2tc &n);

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

  // Function to call a symname function, in case where were not able to
  // optimize it
  void
  bump_call(const code_function_call2t &func_call, const std::string &symname);

  /** Returns the size of the object
   *
   * If the object is invalid, then this function will return 0
   */
  void intrinsic_get_object_size(
    const code_function_call2t &func_call,
    reachability_treet &art);

  /** Implements GCC's __builtin_object_size intrinsic for object size
   * determination
   *
   * @param func_call Function call with 2 operands: pointer and type parameter
   * @param art Reachability tree (unused)
   *
   * Returns the size in bytes of the object pointed to by the first argument.
   *
   * The type parameter (0–3) controls the result:
   *   - type 0: maximum accessible size of the whole object
   *   - type 1: remaining size after the current pointer offset
   *   - type 2: like type 0, but returns 0 instead of (size_t)-1 if unknown
   *   - type 3: like type 1, but returns 0 instead of (size_t)-1 if unknown
   *
   * Fallback behavior when the object cannot be determined:
   *   - For type 0/1 → returns (size_t)-1
   *   - For type 2/3 → returns 0
   */
  void intrinsic_builtin_object_size(
    const code_function_call2t &func_call,
    reachability_treet &art);

  /** The __builtin_object_size of `ptr` for one constant `type_value`, given
   * `deref`, the INTERNAL dereference of `ptr` that filled
   * internal_deref_items. */
  expr2tc
  object_size_of_type(const expr2tc &ptr, const expr2tc &deref, int type_value);

  /* Handles dereferencing between threads and is used only in data race checks.
   * **/
  void replace_races_check(expr2tc &expr);

  void simplify_python_builtins(expr2tc &expr);
  void reject_untyped_isinstance(const expr2tc &value);
  expr2tc
  isinstance_subject_of(const isinstance2t &obj, bool *beside_null = nullptr);
  void guard_isinstance_beside_null(expr2tc &expr);
  void split_isinstance_over_objects(expr2tc &expr);

  void volatile_check(expr2tc &expr);

  /**
   *  Finalize the result of a realloc operation.
   *  Creates the final assignment of the realloc result pointer to the lhs,
   *  handling both successful allocation and failure cases. Updates pointer
   *  tracking and validity information for the newly allocated memory.
   *  @param lhs Left-hand side expression to receive the realloc result.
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
   *  Update pointer validity information after realloc.
   *  Marks the old pointer as invalid when realloc succeeds, and handles
   *  the validity state transitions in the pointer tracking arrays.
   *  @param old_ptr The original pointer being reallocated.
   *  @param alloc_fail Expression indicating allocation failure condition.
   *  @param guard Guard condition for this update.
   */
  void update_pointer_validity(
    const expr2tc &old_ptr,
    const expr2tc &alloc_fail,
    const guard2tc &guard);

  /**
   *  Model allocation failure behavior for realloc.
   *  Creates conditional logic to handle the case where realloc fails to
   *  allocate memory, returning NULL while preserving the original pointer's
   *  validity according to C standard semantics.
   *  @param result The result pointer from realloc attempt.
   *  @param old_ptr The original pointer being reallocated.
   *  @param guard Guard condition for this modeling.
   *  @param alloc_fail Set to the failure condition, or nil when realloc
   *  cannot fail.
   *  @return Expression representing the final result considering failure.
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
   *  Create result pointer from newly allocated array.
   *  Constructs the appropriate pointer expression that points to the base
   *  of the newly allocated dynamic memory array, with proper type casting.
   *  @param new_array The newly allocated array symbol.
   *  @param lhs_type The expected type of the result pointer.
   *  @return Pointer expression to the new array.
   */
  expr2tc
  create_result_pointer(const expr2tc &new_array, const type2tc &lhs_type);

  /**
   *  Calculate the number of elements in the old memory object.
   *  Determines how many elements of the specified type exist in the old
   *  allocated memory, accounting for whether it's an array type or raw bytes.
   *  @param old_base_array The base array of the old memory object.
   *  @param elem_type The type of elements being counted.
   *  @param old_is_array Whether the old object is a typed array.
   *  @return Expression representing the number of old elements.
   */
  expr2tc calculate_old_element_count(
    const expr2tc &old_base_array,
    const type2tc &elem_type,
    bool old_is_array);

  /**
   *  Calculate number of elements from byte size.
   *  Converts a size in bytes to a number of elements by dividing by the
   *  element size, handling potential rounding and alignment issues.
   *  @param size_bytes Total size in bytes.
   *  @param elem_size Size of each element in bytes.
   *  @return Expression representing the number of elements.
   */
  expr2tc
  calculate_element_count(const expr2tc &size_bytes, const expr2tc &elem_size);

  /**
   *  Determine fallback element type for realloc.
   *  When the old object's type cannot be determined, selects an appropriate
   *  fallback element type based on the realloc context and target type.
   *  @param code The realloc side effect being processed.
   *  @param lhs The left-hand side target of the realloc.
   *  @return Appropriate element type to use as fallback.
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
   *  Handle realloc with zero size parameter.
   *  Implements the special case where realloc is called with size 0, which
   *  according to C standard may free the memory and return NULL or a unique
   *  pointer that should not be dereferenced.
   *  @param lhs Left-hand side expression to receive the result.
   *  @param code The realloc side effect being processed.
   *  @param guard Guard condition for this operation.
   *  @param realloc_size The size parameter (should be zero).
   *  @return True if zero size case was handled, false otherwise.
   */
  bool handle_realloc_zero_size(
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard,
    const expr2tc &realloc_size);

  /**
   *  Copy a single element between old and new arrays.
   *  Performs the copying of one element from the old memory location to the
   *  new one, handling type conversions and array vs non-array access patterns.
   *  @param old_base_array The source array to copy from.
   *  @param new_array The destination array to copy to.
   *  @param idx Index of the element to copy.
   *  @param elem_type Type of elements in the old array.
   *  @param new_elem_type Type of elements in the new array.
   *  @param old_is_array Whether old object is accessed as typed array.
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
   *  Copy memory content from old to new allocation.
   *  Implements the bulk copying of preserved data during realloc, copying
   *  the minimum of old and new element counts to preserve existing data
   *  while respecting the new allocation size.
   *  @param old_base_array The source array containing existing data.
   *  @param new_array The destination array for copied data.
   *  @param old_elem_count Number of elements in the old allocation.
   *  @param new_elem_count Number of elements in the new allocation.
   *  @param elem_type Type of elements being copied.
   *  @param old_is_array Whether old object is accessed as typed array.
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
   *  Create a new dynamic memory symbol.
   *  Generates a fresh symbol representing dynamically allocated memory,
   *  with appropriate array type and symbolic size for use in realloc
   *  and other dynamic memory operations.
   *  @param elem_type Type of elements in the dynamic array.
   *  @param size_expr Expression representing the array size.
   *  @param name_prefix Prefix for generating the symbol name.
   *  @return Symbol expression representing the new dynamic memory.
   */
  expr2tc create_dynamic_memory_symbol(
    const type2tc &elem_type,
    const expr2tc &size_expr,
    const std::string &name_prefix);

  /**
   * Call terminate function handler when needed.
   */
  bool terminate_handler();

  /**
   * Call unexpected function handler when needed.
   */
  bool unexpected_handler();

  /**
   *  Replace ireps regarding dynamic allocations with code.
   *  Things like "invalid-object" and suchlike are replaced here with
   *  references to array members, or more elaborate expressions, representing
   *  how that information is actually stored in the resulting SMT. In the past
   *  this has been done in the solver backend, but that seems slightly
   *  the wrong place.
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
  void replace_valid_object(expr2tc &expr);
  void replace_dynamic_size(expr2tc &expr);
  void default_replace_dynamic_allocation(expr2tc &expr);
  /** Turn `obj.*pm` into the member access it selects.
   *  @return False, leaving \p expr as it was, if `pm` has no known value. */
  bool resolve_ptr_mem(expr2tc &expr);

  /**
   *  Decide if symbol is valid or not.
   *  i.e., whether it's live or not.
   *  @return True if symbol is valid.
   */
  bool is_valid_object(const symbolt &symbol);

  /**
   * Handle side effects in the symbolic execution.
   *
   * @param lhs The left-hand side expression (target of the assignment).
   * @param effect The side effect expression to be handled, typically one of
   *        the `sideeffect2t` kinds like `malloc`, `realloc`, etc.
   *
   * This function does not return any value; it modifies the symbolic execution
   * state based on the side effect encountered.
   */
  void handle_sideeffect(
    const expr2tc &lhs,
    const sideeffect2t &effect,
    const guard2tc &guard);

  /**
   * Handle conditional expressions (if2t) in the symbolic execution.
   *
   * @param lhs The left-hand side expression (target of the assignment).
   * @param if_effect The conditional expression (`if2t`) to be handled,
   * containing the condition, true branch, and false branch.
   *
   * This function returns true if there is a sideeffect.
   */
  bool handle_conditional(
    const expr2tc &lhs,
    const if2t &if_effect,
    const guard2tc &guard);

  /**
   *  Make symbolic assignment.
   *  Renames things; records assignment in symex target, and all the relevant
   *  renaming and value set tracking objects. The primary task of this routine
   *  is to rewrite assignments to arrays, structs, and byte_selects into the
   *  equivalent uses of WITH, or byte_update, and so forth. The end result is
   *  a single new value to be bound to a new symbol.
   *  @param code Code to assign; with lhs and rhs.
   *  @param hidden Whether the resulting SSA steps are marked hidden
   *                (default visible)
   *  @param guard A guard for the assignment, true by default
   */
  virtual void symex_assign(
    const expr2tc &code,
    const bool hidden = false,
    const guard2tc &guard = guard2tc());

  /** Give a value storage of its own, for __ESBMC_old.
   *
   *  Only an lvalue has an address, and dereference lowering can turn a read
   *  through an untyped allocation into a value rebuilt from bytes. Snapshot
   *  such a value into a symbol so the caller has something to point at.
   *  @return A reference to the new storage, holding \p value.
   */
  expr2tc materialise_old_snapshot(const expr2tc &value, const guard2tc &guard);

  /** Recursively perform symex assign. @see symex_assign */
  void symex_assign_rec(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to a symbol.
   *  Renames further, performs goto_symex_statet::assignment and symex target
   *  assignments.
   *  @param lhs Symbol to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to symbol
   *  @param guard Guard; intent unknown
   */
  void symex_assign_symbol(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden,
    const bool full_rhs_after_write = false);

  /**
   *  Perform assignment to a structure.
   *  Performed when a constant structure appears on the left hand side.
   *  These kinds of assignments are permitted by C99, and some C++ fudge.
   *  Decomposes structure into each particular field, and encodes an assignment
   *  for each pair of fields.
   *
   *  (It's not intuitive that one may assign to a /constant/ structure, however
   *  a number of pieces of code need to be able to create structures out of
   *  thin air, or more often an array of bytes. In lieu of better distinction
   *  between a struct literal and a group of values arranged as a structure,
   *  the constant_struct irep is used).
   *
   *  @param lhs Symbol to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to symbol
   *  @param guard Guard; intent unknown
   */
  void symex_assign_structure(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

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
    const bool hidden);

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
    const bool hidden);

  /**
   *  Perform assignment to an array literal.
   *
   *  Mirrors symex_assign_structure for a constant_array lhs: project each
   *  element out and recurse, so a reconstituted array (e.g. an array-typed
   *  struct member surfaced by symex_assign_structure) is assigned
   *  element-wise instead of hitting the unhandled-lhs abort.
   *
   *  @param lhs Array literal to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to the array
   *  @param guard Guard of the current assignment
   */
  void symex_assign_array_structure(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to a union.
   *
   *  @param lhs Symbol to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to symbol
   *  @param guard Guard; intent unknown
   */
  void symex_assign_union(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to an extract irep.
   *
   *  Currently these extract assignments can crop up when we're assigning into
   *  a bitfield. We can't rewrite the assignment in the front end, because
   *  there isn't enough context there to know whether an expression is on the
   *  lhs or rhs of an expression. Thus we have to take the operand of the
   *  extract irep, and read/modify/write it.
   *
   *  @param lhs Extract irep to assign into
   *  @param rhs Value to assign to bitfield
   *  @param guard Guard of the current assignment
   */
  void symex_assign_extract(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to a typecast irep.
   *  This just ends up moving the typecast from the lhs to the rhs.
   *  @param lhs Typecast to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to lhs
   *  @param guard Guard; intent unknown
   */
  void symex_assign_typecast(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to an array.
   *  lhs transformed to the container of the array, or the symbol for its
   *  destination. rhs converted to a WITH statement, updating the contents of
   *  the original array with the value of the original rhs.
   *  @param lhs Array to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to symbol
   *  @param guard Guard; intent unknown
   */
  void symex_assign_array(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to a struct.
   *  Exactly like with arrays, but with structs and members.
   *  @see symex_assign_array
   *  @param lhs Struct to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to lhs
   *  @param guard Guard; intent unknown
   */
  void symex_assign_member(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

  /**
   *  Perform assignment to an "if".
   *  This ends up being two assignments, one to one branch of the if, the
   *  other to the other. The appropriate guard is executed in either case.
   *  @param lhs "If" to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to lhs
   *  @param guard Guard; intent unknown
   */
  void symex_assign_if(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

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
    const bool hidden);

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
    const bool hidden);

  /** Record the store of \p rhs to \p lhs under \p guard if \p lhs is reached
   *  from the struct being merged through struct members only; otherwise
   *  return false and record nothing. */
  bool record_member_store(
    const expr2tc &lhs,
    const expr2tc &rhs,
    const guard2tc &guard);

  /** \p obj, a struct at \p path below the merged struct, rebuilt member by
   *  member from \p stores. With \p guarded, each store applies under its
   *  guard; otherwise \p stores belong to one arm and do not overlap. */
  expr2tc merge_member_stores(
    const expr2tc &obj,
    const std::vector<irep_idt> &path,
    const std::vector<member_store> &stores,
    bool guarded) const;

  /**
   *  Perform assignment to a byte extract.
   *  Results in a byte update of the relevant part of the lhs with the
   *  right hand side at the appropriate position. Currently a problem , as
   *  assignments of something that's bigger than a byte fails.
   *  @param lhs Byte extract to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to lhs
   *  @param guard Guard; intent unknown
   */
  void symex_assign_byte_extract(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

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
    const bool hidden);

  /**
   *  This method is used when we need to assign a value
   *  to a struct bitfield which is obtained via
   *  applying a bit-mask and bit-shifting. Such "masking"
   *  is typically applied to 'index', 'byte_extract' or 'concat'.
   *  @param lhs Bitfield to assign to
   *  @param full_lhs The original assignment symbol
   *  @param rhs Value to assign to lhs
   *  @param guard Assignment guard.
   */
  void symex_assign_bitfield(
    const expr2tc &lhs,
    const expr2tc &full_lhs,
    expr2tc &rhs,
    expr2tc &full_rhs,
    guard2tc &guard,
    const bool hidden);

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
  /** Wrapper around for alloca and malloc. */
  expr2tc symex_mem(
    const bool is_malloc,
    const expr2tc &lhs,
    const sideeffect2t &code,
    const guard2tc &guard);
  /** Offer both outcomes C17 7.22.3p1 permits for a zero-sized malloc,
   *  under --malloc-zero-is-null. Widens @p alloc_guard and @p rhs. */
  void offer_malloc_zero_null(
    const expr2tc &size,
    expr2tc &rhs,
    guard2tc &alloc_guard);
  /** Wrapper around for infinite array allocation. */
  expr2tc symex_mem_inf(
    const expr2tc &lhs,
    const type2tc &base_type,
    const guard2tc &guard);

  /** Pointer modelling update function */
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
   *  output, when both are known. */
  void assume_printf_length(const expr2tc &retval, const expr2tc &len);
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
  /** Symbolic implementation of scanf and fscanf */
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
   *  Replace nondet func calls with nondeterminism.
   *  Creates a new nondeterministic symbol, with a globally unique counter
   *  encoded into its name. Is left as a free variable.
   *  @param expr Expr to search for nondet symbols.
   */
  void replace_nondet(expr2tc &expr);

  /**
   *  Fetch reference to global dynamic object counter.
   *  @return Reference to global dynamic object counter.
   */
  virtual unsigned int &get_dynamic_counter() = 0;
  /**
   *  Fetch reference to global nondet object counter.
   *  @return Reference to global nondet object counter.
   */
  virtual unsigned int &get_nondet_counter() = 0;
  /**
   *  Incrementally check the assumption.
   */
  bool is_assume_false(const expr2tc &assumption);

  /** Restrict an assumption or claim to the interleaving that emitted it.
   *  --schedule puts every interleaving in one formula, so a step that is not
   *  guarded this way constrains the claims of all of them (#10296). */
  virtual void guard_by_interleaving(expr2tc &) const
  {
  }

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
   *  Symbol prefix for guards.
   *  These guards are the symbolic names for the truth of whether a particular
   *  branch has been taken during symbolic execution.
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
   *  Defining condition of each L2 guard symbol generation, i.e. the
   *  (renamed, simplified) rhs it was assigned in symex_goto. Guard
   *  symbols are SSA: each generation is assigned exactly once, so a
   *  single map for the whole symex object is sound. symex_goto uses
   *  it to resolve path-guard conjuncts back to branch conditions —
   *  level2 renaming cannot do that, as it never substitutes into
   *  symbols that are already level2. Keyed by the L2-qualified symbol
   *  name (an interned irep_idt with a cached hash) rather than the
   *  expression, so a lookup never deep-compares expression trees.
   *  Persistent, like the maps below: a forked execution state copies it in
   *  O(1).
   */
  persistent_map<irep_idt, expr2tc, irep_id_hash> guard_definitions;
  /**
   *  Copy chains between L2 symbol generations: lhs generation -> the
   *  stable value it was unconditionally assigned — a (possibly
   *  typecast) L2 symbol, or a pure bitvector computation over such
   *  leaves (the operand-split idiom). Values are canonicalized at
   *  insertion, so one substitution pass reaches the root of a chain.
   *  Path-guard subsumption uses this to rewrite branch conditions
   *  onto a common basis before structural comparison — a value handed
   *  across a call boundary gets a fresh symbol at every hop, and
   *  without the rewrite a callee's re-check of a caller-established
   *  condition never matches. Deliberately NOT
   *  fed into constant propagation: substituting copies globally slices
   *  away the originals' assignments and degrades counterexamples.
   */
  persistent_map<irep_idt, expr2tc, irep_id_hash> copy_definitions;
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
  /** Loops cut off at the unwinding bound with no unwinding assertion to flag
   *  it, i.e. under --no-unwinding-assertions (which the coverage modes force
   *  on whenever --unwind is given). Exploration stopped there silently, so a
   *  coverage percentage measured on such a run is a lower bound: goals past
   *  the bound were never reached (issue #6387). */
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
  BigInt replay_until = 0;
  unsigned replay_loop = 0;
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
  /** List of all allocated objects.
   *  Used to track what we should level memory-leak-assertions against when the
   *  program execution has finished */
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

  /** Disable return value optimization */
  bool no_return_value_opt;
  /** Limit size, in bits, for a single stack frame */
  unsigned long stack_limit;
  /** Limit size, in bits, for every live stack frame taken together. Catches
   *  overruns that come from call depth rather than from one oversized
   *  frame, which stack_limit alone cannot see (esbmc/esbmc#4605). */
  unsigned long total_stack_limit;
  /** Depth limit, as given by the --depth option */
  unsigned long depth_limit;
  /** Instruction number we are to break at -- that is, trap, to the debugger.
   *  Zero means no trap; there is a zero instruction, but there are better
   *  ways of trapping at the start of symbolic execution to get at that. */
  unsigned long break_insn;
  /** Flag as to whether we're performing memory leak checks. Corresponds to
   *  the option --memory-leak-check */
  bool memory_leak_check;
  /** Flag as to whether we're pruning the objects from the memory leak check
   *  that are still reachable via global pointers. Corresponds to the option
   *  --no-reachable-memory-leak */
  bool no_reachable_memleak;
  /** Flag as to whether we're checking user assertions. Corresponds to
   *  the option --no-assertions */
  bool no_assertions;
  /** Corresponds to the option --check-vacuity */
  bool check_vacuity;
  /** Flag as to whether we're not simplifying exprs. Corresponds to
   *  the option --no-simplify */
  bool no_simplify;
  /** Flag as to whether we're inserting unwinding assertions. Corresponds to
   *  the option --no-unwinding-assertions */
  bool no_unwinding_assertions;
  /** Flag as to whether we're not enabling partial loops. Corresponds to
   *  the option --partial-loops */
  bool partial_loops;
  /** Flag as to whether we're doing a k-induction. Corresponds to
   *  the options --k-induction and --k-induction-parallel */
  bool k_induction;
  /** Whether a strategy runs k steps: k-induction, incremental BMC,
   *  falsification or termination. */
  bool k_step;
  /** Flag as to whether we're doing a k-induction base case. Corresponds to
   *  the option --base-case */
  bool base_case;
  /** Flag as to whether we're doing a k-induction forward condition.
   *  Corresponds to the option --forward-condition */
  bool forward_condition;
  /** Flag as to whether we're doing a k-induction inductive step.
   *  Corresponds to the option --inductive-step */
  bool inductive_step;
  /** Cached from --validate-violation-witness; checked on every
   * branch/intrinsic. */
  bool validate_witness;
  expr2tc witness_cursor;

  /** Set of dereference state records; this field is used as a mailbox between
   *  the dereference code and the caller, who will inspect the contents after
   *  a call to dereference (in INTERNAL mode) completes. */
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

  /** Analyze the shared varables in a function call, this is because an
   * argumemt may be renamed to constant bool in symex_function_call_code(),
   * while we need to get the information for context switch.*/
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

  void
  get_value_set(const expr2tc &expr, value_setst::valuest &value_set) override;

  void points_to(const expr2tc &expr, value_setst::valuest &value_set) override;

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
 * Computes the equivalent object value when considering a memcpy operation on
 * it.
 *
 * @param src The source expression from which bytes are copied.
 * @param dst The destination expression to which bytes are copied.
 * @param num_of_bytes The number of bytes to copy from src to dst.
 * @param src_offset The offset in src from which the bytes start.
 * @param dst_offset The offset in dst at which the bytes are written.
 *
 * @returns A new expr2tc representing the result of the memcpy operation, or an
 * empty expr2tc if unable construct the object
 *
 * Usage Examples:
 * @code
 * expr2tc src = constant_int2tc(get_uint_type(32), BigInt(0xdeadbeef));
 * expr2tc dst = constant_int2tc(get_uint_type(32), BigInt(0x12345678));
 * size_t num_of_bytes = 1;
 * size_t src_offset = 1;
 * size_t dst_offset = 2;
 *
 * expr2tc result = gen_byte_memcpy(src, dst, num_of_bytes, src_offset,
 * dst_offset);
 * // result should be constant_int2tc(bitvec_type(32)), BigInt(0x12de345678));
 * @endcode
 */
expr2tc gen_byte_memcpy(
  const expr2tc &src,
  const expr2tc &dst,
  const size_t num_of_bytes,
  const size_t src_offset,
  const size_t dst_offset);

/**
 * Returns true iff `name` is the goto-program return-value temp for an
 * `alloca` / `__builtin_alloca` call, i.e. exactly matches
 * `<L1-prefix?>return_value$_alloca$<digits>` or
 * `<L1-prefix?>return_value$___builtin_alloca$<digits>`.  Only these
 * allocations die with their frame; the models' `__ESBMC_alloca` outlives it.
 *
 * A previous substring-only check fired on any user identifier containing
 * `_alloca$` (e.g. a method literally named `alloca$te`), causing symex to
 * free a non-alloca'd dynamic object.  See #2095.
 */
bool is_alloca_return_value_name(const std::string &name);
} // namespace goto_symex_utils

#endif
