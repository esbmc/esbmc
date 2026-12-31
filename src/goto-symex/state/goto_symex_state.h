#ifndef CPROVER_GOTO_SYMEX_GOTO_SYMEX_STATE_H
#define CPROVER_GOTO_SYMEX_GOTO_SYMEX_STATE_H

#include <cassert>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstring>
#include <goto-programs/goto_functions.h>
#include <goto-symex/state/renaming.h>
#include <goto-symex/symex_invariant.h>
#include <goto-symex/equation/symex_target.h>
#include <pointer-analysis/value_set.h>
#include <set>
#include <stack>
#include <unordered_map>
#include <string>
#include <utility>
#include <irep2/irep2_guard.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <memory>
#include <vector>
#include <goto-symex/waypoint.h>

class split_structst;

class execution_statet; // forward decl

/**
 *  State of a particular thread: its program counter, call stack, the variables
 *  live in that stack, its execution guard, and the states waiting to be
 *  merged. It mostly stores this data; goto_symext is what executes the program
 *  on it.
 */

class goto_symex_statet
{
public:
  class merge_statet; // forward dec
  class framet;       // forward dec

  /**
   *  Creates a state with an empty call stack and a true guard.
   *  @param l2 Global L2 state reference.
   *  @param vs Global value set reference.
   *  @param no_propagation Value of --no-propagation, from the live optionst.
   *  @param split The objects --field-sensitive-ssa splits.
   */
  goto_symex_statet(
    renaming::level2t &l2,
    value_sett &vs,
    const namespacet &_ns,
    bool no_propagation,
    split_structst &split);

  /**
   *  Copies a state so that it refers to a different L2 state and value set,
   *  as needed when the object that owns them is cloned.
   *  @param state State to copy from
   *  @param l2 New L2 state to refer to.
   *  @param vs New value set to refer to.
   */
  goto_symex_statet(
    const goto_symex_statet &state,
    renaming::level2t &l2,
    value_sett &vs);

  goto_symex_statet(goto_symex_statet const &) = default;

  goto_symex_statet &operator=(const goto_symex_statet &state);

  // Types

  typedef std::list<merge_statet> merge_state_listt;
  typedef std::map<goto_programt::const_targett, merge_state_listt>
    merge_state_mapt;
  typedef std::vector<framet> call_stackt;
  typedef persistent_set<
    renaming::level2t::name_record,
    renaming::level2t::name_rec_hash>
    variable_name_sett;

  /**
   *  Snapshot of the symbolic data needed to merge a deferred path.
   *
   *  Used for GOTO/function-return/function-pointer paths that will be joined
   *  at a later instruction. It keeps only what the merge reads: the SSA
   *  renaming state, value set, guard, instruction depth, thread id, interval
   *  domain, and the current frame's L1 renaming, local-variable set and stack
   *  size.
   *
   *  It deliberately omits the rest of the thread execution state, such as
   *  the program counter, source location, call stack, loop counters, exception
   *  state, or global guard.
   */
  class merge_statet
  {
  public:
    unsigned num_instructions;
    std::shared_ptr<renaming::level2t> level2_ptr;
    renaming::level2t &level2;
    value_sett value_set;
    guard2tc guard;
    unsigned int thread_id;
    renaming::level1t::current_namest level1_names;
    variable_name_sett local_variables;
    // interval_domaint::interval_map; see snapshot_interval_domain
    std::shared_ptr<void> interval_snapshot;
    BigInt stack_frame_total;

    explicit merge_statet(const goto_symex_statet &s)
      : num_instructions(s.num_instructions),
        level2_ptr(s.level2.clone()),
        level2(*level2_ptr),
        value_set(s.value_set),
        guard(s.guard),
        thread_id(s.source.thread_nr),
        level1_names(s.top().level1.current_names),
        local_variables(s.top().local_variables),
        stack_frame_total(s.top().stack_frame_total)
    {
    }

    explicit merge_statet(const merge_statet &s)
      : num_instructions(s.num_instructions),
        level2_ptr(s.level2_ptr->clone()),
        level2(*level2_ptr),
        value_set(s.value_set),
        guard(s.guard),
        thread_id(s.thread_id),
        level1_names(s.level1_names),
        local_variables(s.local_variables),
        interval_snapshot(s.interval_snapshot),
        stack_frame_total(s.stack_frame_total)
    {
    }

    merge_statet &operator=(const merge_statet &)
    {
      abort();
    }

  public:
    ~merge_statet() = default;

  protected:
  };

  /**
   *  Stack frame of one function call.
   *  Has a level 1 renaming context, whose "activation record" ID number stops
   *  recursive calls aliasing, the function-return data, and the states still
   *  to be merged as the result of past jumps. Primarily a data container.
   */
  class framet
  {
  public:
    /** Name of function called to make this stack frame. */
    irep_idt function_identifier;
    /** Snapshots of the paths still to be merged by phi_function, by the
     *  instruction at which they merge. */
    merge_state_mapt merge_state_map;
    /** Renaming context for L1 names */
    renaming::level1t level1;
    /** Location of the call. Used when returning from the function to the
     *  caller. */
    symex_targett::sourcet calling_location;
    /** Number of unwinds performed so far of each loop, by loop number. Kept
     *  per call, so that a recursive call does not change its caller's. */
    std::map<unsigned, BigInt> unwinds;

    /** End of the function, which an in-body return jumps to. */
    goto_programt::const_targett end_of_function;
    /** The lvalue in the caller that the return value is assigned to. */
    expr2tc return_value;

    /** During a call through a function pointer, the targets it may still have
     *  to call, each as its first instruction and its symbol. */
    std::list<std::pair<goto_programt::const_targett, expr2tc>>
      cur_function_ptr_targets;
    /** Instruction the calls through a function pointer appear to originate
     *  from. */
    goto_programt::const_targett function_ptr_call_loc;
    /** Instruction where the states resulting from each target of a function
     *  pointer call are merged. */
    goto_programt::const_targett function_ptr_combine_target;
    /** Original function pointer call code, with the arguments for each
     *  target's call. */
    expr2tc orig_func_ptr_call;

    /**
     * Add the storage expr occupies, in bits, to this frame's running total.
     * @param expr Expr whose type gives the storage to account for.
     */
    void grow_stack_frame(const expr2tc &expr);

    /**
     * Subtract a variable's storage from the frame's running total when it goes
     * out of scope.
     * @param expr Expr whose type gives the storage to account for.
     */
    void decrease_stack_frame_size(const expr2tc &expr);

    /** Variables that have been declared in this function call. If a block is
     *  entered repeatedly, a re-declared variable requires a new l1 name,
     *  unless symex_decl can reuse the dead one. */
    variable_name_sett declaration_history;
    /** The live local variables, by l1 name. */
    variable_name_sett local_variables;
    /** Pointers returned by alloca in this frame; their objects die when the
     *  frame returns, not at the end of the enclosing block (alloca(3)). */
    std::vector<expr2tc> alloca_objects;

    /** The first va_args index used in this function call, or UINT_MAX if none.
     */
    unsigned int va_index;

    /** Cursor into this activation's va_args, advanced by each va_arg use.
     *  Starts equal to va_index. va_cursor == va_index means no argument has
     *  been consumed yet; symex_printf's va_list recovery relies on this
     *  (after any consumption a va_start rewind is indistinguishable from
     *  further consumption, so recovery must decline). */
    unsigned int va_cursor;

    /** One past this activation's last va_arg index; later activations of
     *  the same function materialise theirs after it. */
    unsigned int va_limit;

    /** Record the entry guard of the function */
    guard2tc entry_guard;

    /** Record if the function body is hidden */
    bool hidden;

    /** A --partial-order halt or a loop cut at the unwind bound in this
     *  activation, or in one it called, narrowed the guard, which records no
     *  assumption step; returning must keep the narrowed guard rather than
     *  restore entry_guard. */
    bool halted;

    /** Running total of the frame's storage, in bits. */
    BigInt stack_frame_total;

    framet(unsigned int thread_id, const namespacet *ns = nullptr)
      : return_value(expr2tc()),
        va_index(UINT_MAX),
        va_cursor(UINT_MAX),
        va_limit(UINT_MAX),
        hidden(false),
        halted(false),
        stack_frame_total(0)
    {
      level1.thread_id = thread_id;
      level1.ns = ns;
    }
  };

  // Macros
  /**
   *  Perform both levels of renaming.
   *  @param symirep Symbol to perform renaming on.
   */
  void current_name(expr2tc &symirep) const
  {
    current_name(level2, symirep);
  }

  /**
   *  Perform both levels of renaming.
   *  @param plevel2 L2 renaming context to rename with.
   *  @param symirep Symbol irep to rename
   */
  void current_name(const renaming::level2t &plevel2, expr2tc &symirep) const
  {
    top().level1.get_ident_name(symirep);
    plevel2.get_ident_name(symirep);
  }

  /**
   *  Perform both levels of renaming.
   *  @param merge_state Deferred-path snapshot containing L2 state to rename
   *  with.
   *  @param symirep Symbol irep to rename
   */
  void current_name(const merge_statet &merge_state, expr2tc &symirep) const
  {
    current_name(merge_state.level2, symirep);
  }

  /** Fetch the topmost stack frame: that of the function being interpreted. */
  inline framet &top()
  {
    SYMEX_INVARIANT(!call_stack.empty(), "no activation record to read");
    return call_stack.back();
  }

  inline const framet &top() const
  {
    SYMEX_INVARIANT(!call_stack.empty(), "no activation record to read");
    return call_stack.back();
  }

  /**
   *  Storage, in bits, held by every activation record currently on the call
   *  stack. Summed on demand rather than kept as a running counter so that it
   *  cannot drift from the frames: pop_frame, thread spawn and state merging
   *  all copy or drop whole frames.
   */
  BigInt total_stack_size() const;

  /**
   *  Push a new stack frame on the stack.
   *  @param thread_id Thread identifier of current state.
   *  @return New stack frame.
   */
  inline framet &new_frame(unsigned int thread_id)
  {
    call_stack.emplace_back(thread_id, &ns);
    return call_stack.back();
  }

  /** Remove the topmost stack frame, which must have no unmerged paths. */
  inline void pop_frame()
  {
    SYMEX_INVARIANT(!call_stack.empty(), "no activation record to pop");
    // I6: a dropped merge snapshot silently discards the paths it holds.
    SYMEX_INVARIANT(
      call_stack.back().merge_state_map.empty(),
      "activation record popped with unmerged path snapshots");
    call_stack.pop_back();
  }

  /** Return the stack frame of the current function's caller. */
  inline const framet &previous_frame()
  {
    // Indexed rather than `*(--(--end()))`, which at size 1 forms a pointer
    // before the start of the vector ([expr.add]/4).
    SYMEX_INVARIANT(
      call_stack.size() >= 2, "no caller frame beneath the current one");
    return call_stack[call_stack.size() - 2];
  }

  // Methods

  /**
   *  Set up the thread's first stack frame and its program counter.
   *  @param start GOTO instruction to start at.
   *  @param end GOTO instruction to end function at.
   *  @param prog Goto program we're operating over.
   *  @param thread_id Thread identifier of this state.
   */
  void initialize(
    const goto_programt::const_targett &start,
    const goto_programt::const_targett &end,
    const goto_programt *prog,
    unsigned int thread_id);

  /**
   *  Perform both levels of renaming on an expression.
   *  @param expr Expression to rename contents of.
   */
  void rename(expr2tc &expr);

  void rename_type(expr2tc &expr);
  /** rename_type for \p expr itself, not its operands. */
  void rename_own_type(expr2tc &expr);
  void rename_array_sizes(type2tc &type);

  /**
   *  Rename the operand of an address_of. Its symbols are renamed only to level
   *  1, as the address is of the variable's storage, not of its value.
   *  @param expr Expression to rename contents of.
   */
  void rename_address(expr2tc &expr);

  void rename_address(expr2tc &expr, const std::set<irep_idt> &bound);

  /**
   *  Rename an expression occurring under quantifiers, stopping at L1 for
   *  the variables they bind so those stay free for the solver. Otherwise
   *  identical to rename().
   *  @param expr Expression to rename contents of.
   *  @param bound Names bound by the enclosing quantifiers.
   */
  void rename_quantified(expr2tc &expr, const std::set<irep_idt> &bound);

  /**
   *  Record an assignment in the L2 renaming state and the value set.
   *  @param lhs Symbol being assigned to.
   *  @param rhs Value being assigned to symbol.
   *  @param update_value_set False leaves the value set as it is, for a
   *         caller that supplies @p lhs's entries itself.
   *  @param propagate False makes later reads name @p lhs rather than fold
   *         @p rhs into them.
   */
  void assignment(
    expr2tc &lhs,
    const expr2tc &rhs,
    bool update_value_set = true,
    bool propagate = true);

  /** @p rhs with the earlier writes under its top-level array `with`
   *  replaced by @p l1_lhs, when they all write that same object. */
  expr2tc shallow_array_update(const expr2tc &rhs, const expr2tc &l1_lhs) const;

  /**
   *  Determine whether to constant propagate the value of an expression.
   *  These obey a few efficiency rules regarding whether or not its efficient
   *  to fully constant propagate away things like "WITH" updates to structs.
   *  Generally any update of an integer that can be simplified, is.
   *  @param expr Expression to decide whether to const propagate.
   *  @return True if constant propagation should be enabled.
   */
  bool constant_propagation(const expr2tc &expr) const;
  bool propagation_enabled() const
  {
    return !no_propagation;
  }

  /**
   *  Re-offer the `with` updates of @p rhs that constant_propagation refuses
   *  as reads of @p l2_lhs, the name the assignment has just defined or a
   *  read out of it, so a symbolic member write no longer drops the sibling
   *  members with it (#7597).
   *  @return The propagatable rebuild, or nil when nothing was pinned or the
   *          rebuild is still refused. A merge whose arms agree everywhere
   *          needs no pin and gives their value.
   */
  expr2tc pin_symbolic_updates(const expr2tc &rhs, const expr2tc &l2_lhs) const;

  /**
   *  Decide whether to constant_propagate an address_of
   *  @see constant_propagation.
   *  @param expr Expression to decide whether to const propagate.
   *  @return True if constant propagation should be enabled.
   */
  bool constant_propagation_reference(const expr2tc &expr) const;

  /**
   *  Undo both levels of renaming on every symbol in an expression, leaving the
   *  original (l0) identifiers.
   *  @param expr The expression to un-rename in place.
   */
  void get_original_name(expr2tc &expr) const;

  /**
   *  Print an indented stack trace of the current function calls.
   *  @param indent Number of spaces to indent contents by.
   *  @param os Output stream to write to.
   */
  void print_stack_trace(unsigned int indent, std::ostream &os) const;

  /**
   *  Generate a stack trace as a vector of stack_framet, one per function
   *  invocation on the current call stack.
   *  @return Vector of stack frames.
   */
  std::vector<stack_framet> gen_stack_trace() const;

  /**
   *  Name the execution of the instruction this thread is about to run, for
   *  the vacuity probe (#11330): by the spawn that started the thread, and
   *  each frame's call site and unwinding counters. Two executions never share
   *  a name; one execution may get two in different interleavings, which can
   *  only keep a vacuity warning. Thread numbers would not do, as spawn order
   *  varies.
   */
  std::string instance_key() const;

  /** Number of unwinds of loop @p loop so far in the innermost active call
   *  that is inside it, 0 if there is none. */
  BigInt loop_unwinds(unsigned loop) const;

  /**
   *  Cast a renamed expression back to its original type where renaming changed
   *  it incompatibly. For example, a uint32_t pointer may be renamed to the
   *  address of a byte array it points at, which would break pointer arithmetic
   *  on it, and a symbol to a constant of a different width (as in
   *  01_cbmc_Pointer7).
   *  @param expr The expression that's just been renamed
   *  @param orig_type The original type of the expression, before renaming.
   */
  void fixup_renamed_type(expr2tc &expr, const type2tc &orig_type);

  // Members

  /** Number of instructions executed in this thread. */
  unsigned num_instructions;

  /** Flag indicating this thread has stopped executing. */
  bool thread_ended;

  /** Current state guard of this thread. */
  guard2tc guard;
  /** Whether an ASSUME instruction made the guard false; read only while it
   *  is false. */
  bool guard_assumed_false = false;
  /** A condition an ASSUME made, with the guard it was made under. It holds
   *  wherever that guard is a prefix of the path guard. */
  struct assumed_conditiont
  {
    guard_seq guard;
    expr2tc condition;
  };
  std::vector<assumed_conditiont> assumed_conditions;
  /** Hash of every condition this thread assumed, for --state-hashing. */
  std::size_t assumed_hash = 0;
  /** Guard of global context. */
  guard2tc global_guard;
  /** Current program location of this thread. */
  symex_targett::sourcet source;
  /** How many times each variable has been declared, which becomes the l1
   *  number in its renamed name. This differs from the number of function
   *  invocations, as a DECL instruction can run repeatedly within one. */
  std::map<irep_idt, unsigned> variable_instance_nums;
  /** The spawning thread's instance_key() at the spawn; empty for main. */
  irep_idt spawn_site;
  /** Current recursion depth of each function. */
  std::map<irep_idt, BigInt> function_unwind;

  /** Whether to maintain pointer value set tracking. */
  bool use_value_set;
  /** Whether --no-propagation disabled constant propagation. Cached because
   *  constant_propagation() runs on every assignment and get_bool_option does a
   *  string-keyed map lookup. */
  bool no_propagation = false;
  /** The objects --field-sensitive-ssa splits. */
  split_structst *split_structs;
  /** Reference to global l2 state. */
  renaming::level2t &level2;
  /** Reference to global pointer tracking state. */
  value_sett &value_set;

  /** Frames of the current function calls, innermost last. */
  call_stackt call_stack;

  /** Namespace to work with. */
  const namespacet &ns;

  /** For each realloc'd pointer value, its realloc number, which rename_address
   *  puts in the renamed address. Merging states at phi nodes needs no special
   *  handling: the renumbering is guarded at the SMT layer. Currently nothing
   *  adds entries. */
  std::map<expr2tc, unsigned> realloc_map;

  // --- Violation-witness replay state ---

  /// witness_segs[seg]: all actionable waypoints per segment
  std::vector<std::vector<waypoint>> witness_segs;
  std::map<std::pair<waypoint::Type, irep_idt>, std::vector<size_t>>
    witness_locations;

private:
  /** Renamed shared subexpressions: original node -> (original, renamed). */
  using renamed_exprst =
    std::unordered_map<const expr2t *, std::pair<expr2tc, expr2tc>>;
  void rename(expr2tc &expr, renamed_exprst &renamed);
};

/// Whether @p a and @p b name the same object, whatever their L2 generations.
bool same_l1_object(const symbol2t &a, const symbol2t &b);

#endif
