#ifndef CPROVER_GOTO_PROGRAM_H
#define CPROVER_GOTO_PROGRAM_H

/*! \defgroup gr_goto_programs Goto programs */

#include <cassert>
#include <optional>
#include <ostream>
#include <set>
#include <utility>
#include <vector>
#include <irep2/irep2_utils.h>
#include <util/irep/location.h>
#include <util/symtab/namespace.h>
#include <util/irep/std_code.h>

#define forall_goto_program_instructions(it, program)                          \
  for (goto_programt::instructionst::const_iterator it =                       \
         (program).instructions.begin();                                       \
       it != (program).instructions.end();                                     \
       it++)

#define Forall_goto_program_instructions(it, program)                          \
  for (goto_programt::instructionst::iterator it =                             \
         (program).instructions.begin();                                       \
       it != (program).instructions.end();                                     \
       it++)

typedef enum
{
  NO_INSTRUCTION_TYPE = 0,
  GOTO = 1,           // branch, possibly guarded
  ASSUME = 2,         // non-failing guarded self loop
  ASSERT = 3,         // assertions
  OTHER = 4,          // anything else
  SKIP = 5,           // just advance the PC
  LOCATION = 8,       // semantically like SKIP
  END_FUNCTION = 9,   // exit point of a function
  ATOMIC_BEGIN = 10,  // marks a block without interleavings
  ATOMIC_END = 11,    // end of a block without interleavings
  RETURN = 12,        // return from a function
  ASSIGN = 13,        // assignment lhs:=rhs
  DECL = 14,          // declare a local variable
  DEAD = 15,          // marks the end-of-live of a local variable
  FUNCTION_CALL = 16, // call a function
  THROW = 17,         // throw an exception
  CATCH = 18,         // catch an exception
  // 19 and 20 were THROW_DECL / THROW_DECL_END, removed in favour of
  // function-level exception-specification metadata. The numeric values are
  // left as a gap so the remaining kinds keep their GOTO-binary encoding (and
  // the in-repo v1 binary fixtures keep loading). A pre-removal binary that
  // actually contains 19/20 -- only produced from C++ exception-spec code by an
  // older ESBMC -- has no handler and fails loudly at the symex_step default,
  // like any other unsupported instruction in a cross-version binary.
  LOOP_INVARIANT = 21 // loop invariant
} goto_program_instruction_typet;

std::ostream &operator<<(std::ostream &, goto_program_instruction_typet);

/// Comment on the GOTO and SKIP that bracket a loop invariant operand's side
/// effects, which run only when the operand is evaluated (#12290).
inline constexpr const char *guarded_effects_marker =
  "loop invariant guarded side effects";

/*! \brief A generic container class for a control flow graph
           for one function, in the form of a goto-program
    \ingroup gr_goto_programs
*/
class goto_programt
{
public:
  /*! \brief copy constructor
      \param[in] src the goto program to copy from
  */
  goto_programt(const goto_programt &src)
  {
    // CBMC didn't permit copy-construction, instead requiring calling
    // copy_from instead. While explicit is better than implicit though,
    // the only implication of allowing this is the occasional performance
    // loss, which is best identified by a profiler.
    copy_from(src);
    update();
  }

  /*! \brief assignment operator
      \param[in] src the goto program to copy from
  */
  goto_programt &operator=(const goto_programt &src)
  {
    // DO NOT COPY ME! I HAVE POINTERS IN ME!
    instructions.clear();
    copy_from(src);
    update();
    return *this;
  }

  bool hide;

  /*! \brief Container for an instruction of the goto-program
   */
  class instructiont
  {
  public:
    expr2tc code;

    //! function this belongs to
    irep_idt function;

    //! the location of the instruction in the source file
    locationt location;

    //! what kind of instruction?
    goto_program_instruction_typet type;

    //! guard for gotos, assume, assert
    expr2tc guard;

    //! Loop-contract payload (invariants + assigns-clause targets). Only
    //! loop_invariant instructions ever carry it, so it lives in a lazily
    //! allocated side struct rather than costing 48 bytes (two empty
    //! std::lists) on every instruction in the program.
    struct loop_contract_datat
    {
      std::list<expr2tc> invariants;
      std::list<expr2tc> assigns_targets; // for frame rule enforcement
      expr2tc decreases;                  // the loop's variant, if any
    };
    std::unique_ptr<loop_contract_datat> loop_contract_data;

    loop_contract_datat &loop_contract_payload()
    {
      if (!loop_contract_data)
        loop_contract_data = std::make_unique<loop_contract_datat>();
      return *loop_contract_data;
    }

    //! the targets for gotos and catch
    typedef std::list<class instructiont>::iterator targett;
    typedef std::list<class instructiont>::const_iterator const_targett;
    typedef std::list<targett> targetst;
    typedef std::list<const_targett> const_targetst;

    targetst targets;

    /// Returns the first (and only) successor for the usual case of a single
    /// target
    targett get_target() const
    {
      assert(targets.size() == 1);
      return targets.front();
    }

    /// Sets the first (and only) successor for the usual case of a single
    /// target
    void set_target(targett t)
    {
      targets.clear();
      targets.push_back(t);
    }

    bool has_target() const
    {
      return !targets.empty();
    }

    //! goto target labels
    typedef std::list<irep_idt> labelst;
    labelst labels;

    // for k-induction
    bool inductive_step_instruction;

    bool inductive_assertion;

    // Set by optimize_guarded_gotos when "IF !cond GOTO skip; GOTO target" is
    // folded into "IF cond GOTO target". The guard is then the positive source
    // condition, so GOTO-taken means the branch body (original target) IS
    // reached.
    bool flipped_guard;

    // Set on the nondet assignments a loop-invariant schema emits: the
    // standalone --loop-invariant-check havoc in place of a loop, and the
    // combined pass's verification-branch havoc. A claim violated on a path
    // that runs one of them is checked against the invariant's
    // over-approximation, so the violation means the invariant is too weak to
    // carry the claim, not that the program can reach the state (issues #7480,
    // #10641). A boolean rather than a test on location.comment(), which is
    // user-visible text rather than an interface.
    bool loop_invariant_havoc;

    // Set by goto_k_induction on the back edge of a loop whose havoc covers
    // every state the loop reaches. The inductive step then assumes that
    // loop exits at the unwinding bound, despite --partial-loops (#1320).
    bool exits_at_bound;

    // Set by goto_k_induction on a call or assignment whose pointers the
    // inductive step need not resolve. Any other that symex cannot resolve may
    // have lost its target to a havoc of the step.
    bool may_stay_unresolved;

    // Set by goto_k_induction on a claim it restates at a loop head for the
    // inductive step, and on each copy: the node the claim first occupied,
    // whose property both report as. Compared, never dereferenced.
    const instructiont *restates = nullptr;

    // The same nonzero number on an instruction of a loop body and on the copy
    // that --loop-invariant makes of it for its verification branch. Each is
    // checked on its own, but the report joins their rows, also once clear()
    // has settled one.
    unsigned copy_group = 0;

    // The pass that placed a LOOP_INVARIANT marker, if one did. Such a marker
    // sits immediately before its own loop head, so the extractor binds it
    // only there (#7690).
    enum class invariant_ownert : unsigned char
    {
      user,
      synthesis,
      cbmc_contract
    };
    invariant_ownert invariant_owner;

    // Set by convert_switch: decimal strings of all case constants whose
    // target is this GOTO, used by witness waypoint matching.  Contains more
    // than one entry when multiple case labels fall through to the same body.
    std::vector<std::string> switch_case_ids;

    //! is this node a branch target?
    bool is_target() const
    {
      return target_number != unsigned(-1);
    }

    //! clear the node
    void clear(goto_program_instruction_typet _type)
    {
      type = _type;
      targets.clear();
      guard = gen_true_expr();
      code = expr2tc();
      loop_contract_data.reset();
      inductive_step_instruction = false;
      inductive_assertion = false;
      flipped_guard = false;
      loop_invariant_havoc = false;
      exits_at_bound = false;
      may_stay_unresolved = false;
      restates = nullptr;
      invariant_owner = invariant_ownert::user;
    }

    void make_goto()
    {
      clear(GOTO);
    }

    void make_location(const locationt &l)
    {
      clear(LOCATION);
      location = l;
    }

    void make_return()
    {
      clear(RETURN);
    }

    void make_function_call(const expr2tc &_code)
    {
      clear(FUNCTION_CALL);
      code = _code;
    }

    void make_skip()
    {
      clear(SKIP);
    }

    void make_throw()
    {
      clear(THROW);
    }

    void make_catch()
    {
      clear(CATCH);
    }

    void make_assertion(const expr2tc &g)
    {
      clear(ASSERT);
      guard = g;
    }

    void make_assumption(const expr2tc &g)
    {
      clear(ASSUME);
      guard = g;
    }

    void make_assignment()
    {
      clear(ASSIGN);
    }

    void make_other()
    {
      clear(OTHER);
    }

    void make_decl()
    {
      clear(DECL);
    }

    void make_dead()
    {
      clear(DEAD);
    }

    void make_atomic_begin()
    {
      clear(ATOMIC_BEGIN);
    }

    void make_atomic_end()
    {
      clear(ATOMIC_END);
    }

    void make_goto(targett _target)
    {
      make_goto();
      targets.push_back(_target);
    }

    void make_goto(targett _target, const expr2tc &g)
    {
      make_goto(_target);
      guard = g;
    }

    bool is_goto() const
    {
      return type == GOTO;
    }

    bool is_return() const
    {
      return type == RETURN;
    }

    bool is_assign() const
    {
      return type == ASSIGN;
    }

    bool is_function_call() const
    {
      return type == FUNCTION_CALL;
    }

    bool is_throw() const
    {
      return type == THROW;
    }

    bool is_catch() const
    {
      return type == CATCH;
    }

    bool is_skip() const
    {
      return type == SKIP;
    }

    bool is_location() const
    {
      return type == LOCATION;
    }

    bool is_other() const
    {
      return type == OTHER;
    }

    bool is_decl() const
    {
      return type == DECL;
    }

    bool is_assume() const
    {
      return type == ASSUME;
    }

    bool is_assert() const
    {
      return type == ASSERT;
    }

    bool is_loop_invariant() const
    {
      return type == LOOP_INVARIANT;
    }

    bool is_atomic_begin() const
    {
      return type == ATOMIC_BEGIN;
    }

    bool is_atomic_end() const
    {
      return type == ATOMIC_END;
    }

    bool is_end_function() const
    {
      return type == END_FUNCTION;
    }

    instructiont()
      : location(static_cast<const locationt &>(get_nil_irep())),
        type(NO_INSTRUCTION_TYPE),
        inductive_step_instruction(false),
        inductive_assertion(false),
        flipped_guard(false),
        loop_invariant_havoc(false),
        exits_at_bound(false),
        may_stay_unresolved(false),
        invariant_owner(invariant_ownert::user),
        location_number(0),
        loop_number(unsigned(0)),
        pragma_unroll_count(0),
        target_number(unsigned(-1))
    {
      guard = gen_true_expr();
    }

    instructiont(goto_program_instruction_typet _type)
      : location(static_cast<const locationt &>(get_nil_irep())),
        type(_type),
        inductive_step_instruction(false),
        inductive_assertion(false),
        flipped_guard(false),
        loop_invariant_havoc(false),
        exits_at_bound(false),
        may_stay_unresolved(false),
        invariant_owner(invariant_ownert::user),
        location_number(0),
        loop_number(unsigned(0)),
        pragma_unroll_count(0),
        target_number(unsigned(-1))
    {
      guard = gen_true_expr();
    }

    instructiont(const instructiont &other)
      : code(other.code),
        function(other.function),
        location(other.location),
        type(other.type),
        guard(other.guard),
        // Deep-copy the loop-contract payload. Without this, copying a
        // LOOP_INVARIANT instruction silently drops its invariants and
        // assigns-clause targets.
        loop_contract_data(
          other.loop_contract_data
            ? std::make_unique<loop_contract_datat>(*other.loop_contract_data)
            : nullptr),
        targets(other.targets),
        labels(other.labels),
        inductive_step_instruction(other.inductive_step_instruction),
        inductive_assertion(other.inductive_assertion),
        flipped_guard(other.flipped_guard),
        loop_invariant_havoc(other.loop_invariant_havoc),
        exits_at_bound(other.exits_at_bound),
        may_stay_unresolved(other.may_stay_unresolved),
        restates(other.restates),
        copy_group(other.copy_group),
        invariant_owner(other.invariant_owner),
        switch_case_ids(other.switch_case_ids),
        location_number(other.location_number),
        loop_number(other.loop_number),
        pragma_unroll_count(other.pragma_unroll_count),
        source_loop(other.source_loop),
        target_number(other.target_number),
        scope_id(other.scope_id),
        parent_scope_id(other.parent_scope_id)
    {
    }

    instructiont &operator=(const instructiont &other)
    {
      instructiont(other).swap(*this);
      return *this;
    }

    instructiont(instructiont &&other)
      : code(std::move(other.code)),
        function(std::move(other.function)),
        location(std::move(other.location)),
        type(other.type),
        guard(std::move(other.guard)),
        // Move the loop-contract payload — same reasoning as the copy
        // ctor; without this, move-constructing a LOOP_INVARIANT
        // instruction loses its invariants.
        loop_contract_data(std::move(other.loop_contract_data)),
        targets(std::move(other.targets)),
        labels(std::move(other.labels)),
        inductive_step_instruction(other.inductive_step_instruction),
        inductive_assertion(other.inductive_assertion),
        flipped_guard(other.flipped_guard),
        loop_invariant_havoc(other.loop_invariant_havoc),
        exits_at_bound(other.exits_at_bound),
        may_stay_unresolved(other.may_stay_unresolved),
        restates(other.restates),
        copy_group(other.copy_group),
        invariant_owner(other.invariant_owner),
        switch_case_ids(std::move(other.switch_case_ids)),
        location_number(other.location_number),
        loop_number(other.loop_number),
        pragma_unroll_count(other.pragma_unroll_count),
        source_loop(std::move(other.source_loop)),
        target_number(other.target_number),
        scope_id(other.scope_id),
        parent_scope_id(other.parent_scope_id)
    {
    }

    instructiont &operator=(instructiont &&other)
    {
      swap(other);
      return *this;
    }

    //! swap two instructions
    void swap(instructiont &instruction)
    {
      if (this == &instruction)
        return;

      instruction.code.swap(code);
      instruction.location.swap(location);
      std::swap(instruction.type, type);
      instruction.guard.swap(guard);
      instruction.targets.swap(targets);
      // Swap the labels too — copy-assign goes through
      // `instructiont(other).swap(*this)`, so without swapping
      // labels here the assignment preserves the LHS's labels
      // instead of taking the RHS's.
      instruction.labels.swap(labels);
      loop_contract_data.swap(instruction.loop_contract_data);
      instruction.function.swap(function);
      std::swap(
        inductive_step_instruction, instruction.inductive_step_instruction);
      std::swap(inductive_assertion, instruction.inductive_assertion);
      std::swap(flipped_guard, instruction.flipped_guard);
      std::swap(loop_invariant_havoc, instruction.loop_invariant_havoc);
      std::swap(exits_at_bound, instruction.exits_at_bound);
      std::swap(may_stay_unresolved, instruction.may_stay_unresolved);
      std::swap(restates, instruction.restates);
      std::swap(copy_group, instruction.copy_group);
      std::swap(invariant_owner, instruction.invariant_owner);
      instruction.switch_case_ids.swap(switch_case_ids);
      // Swap location_number too — same copy-assign-through-swap
      // reasoning as for labels.
      std::swap(instruction.location_number, location_number);
      std::swap(instruction.loop_number, loop_number);
      std::swap(instruction.pragma_unroll_count, pragma_unroll_count);
      std::swap(instruction.source_loop, source_loop);
      std::swap(target_number, instruction.target_number);
      std::swap(scope_id, instruction.scope_id);
      std::swap(parent_scope_id, instruction.parent_scope_id);
    }

    void add_loop_invariant(const expr2tc &invariant)
    {
      assert(is_loop_invariant());
      loop_contract_payload().invariants.push_back(invariant);
    }
    std::list<expr2tc> get_loop_invariants() const
    {
      return loop_contract_data ? loop_contract_data->invariants
                                : std::list<expr2tc>{};
    }

    void add_loop_assigns_target(const expr2tc &target)
    {
      assert(is_loop_invariant());
      loop_contract_payload().assigns_targets.push_back(target);
    }
    std::list<expr2tc> get_loop_assigns_targets() const
    {
      return loop_contract_data ? loop_contract_data->assigns_targets
                                : std::list<expr2tc>{};
    }

    void set_loop_decreases(const expr2tc &variant)
    {
      assert(is_loop_invariant());
      loop_contract_payload().decreases = variant;
    }
    expr2tc get_loop_decreases() const
    {
      return loop_contract_data ? loop_contract_data->decreases : expr2tc();
    }

    //! A globally unique number to identify a program location.
    //! It's guaranteed to be ordered in program order within
    //! one goto_program.
    unsigned location_number;

    //! Number unique per function to identify loops
    unsigned loop_number;

    //! Pragma-specified unroll count (0 = not specified, UINT_MAX = unlimited)
    unsigned pragma_unroll_count;

    //! The function and index that CBMC names this back edge's loop by, set
    //! when a CBMC goto-binary is read. Later passes may remove other loops of
    //! the function or inline it, so neither can be recomputed (#14392).
    std::optional<std::pair<irep_idt, unsigned>> source_loop;

    //! A number to identify branch targets.
    //! This is -1 if it's not a target.
    unsigned target_number;

    //! Id of the scope within which a variable is declared (i.e., DECL).
    //! It does not have a lot of meaning for other types of instructions.
    unsigned int scope_id = 0;

    //! Id of the parent scope for the current "scope_id".
    unsigned int parent_scope_id = 0;

    //! Returns true if the instruction is a backwards branch.
    bool is_backwards_goto() const
    {
      if (!is_goto())
        return false;

      for (auto target : targets)
        if (target->location_number <= location_number)
          return true;

      return false;
    }

    bool operator<(const class instructiont i1) const
    {
      if (function < i1.function)
        return true;

      if (location_number < i1.location_number)
        return true;

      return false;
    }

    void dump() const;

    void output_instruction(
      const class namespacet &ns,
      const irep_idt &identifier,
      std::ostream &out,
      bool show_location = true) const;
  };

  typedef std::list<class instructiont> instructionst;

  typedef instructionst::iterator targett;
  typedef instructionst::const_iterator const_targett;
  typedef std::list<targett> targetst;
  typedef std::list<const_targett> const_targetst;

  //! The list of instructions in the goto program
  instructionst instructions;

  void get_successors(const_targett target, const_targetst &successors) const;

  /// Insertion that preserves jumps to "target".
  void insert_swap(targett target)
  {
    assert(target != instructions.end());
    const auto next = std::next(target);
    instructions.insert(next, instructiont())->swap(*target);
  }

  //! Insertion that preserves jumps to "target".
  //! The instruction is destroyed.
  void insert_swap(targett target, instructiont &instruction)
  {
    insert_swap(target);
    target->swap(instruction);
  }

  //! Insertion that preserves jumps to "target".
  //! The program p is destroyed.
  void insert_swap(targett target, goto_programt &p)
  {
    assert(target != instructions.end());
    if (p.instructions.empty())
      return;
    insert_swap(target, p.instructions.front());
    auto next = std::next(target);
    p.instructions.erase(p.instructions.begin());
    instructions.splice(next, p.instructions);
  }

  //! Insertion before the given target
  //! \return newly inserted location
  targett insert(targett target)
  {
    return instructions.insert(target, instructiont());
  }

  //! Appends the given program, which is destroyed
  void destructive_append(goto_programt &p)
  {
    instructions.splice(instructions.end(), p.instructions);
  }

  //! Inserts the given program at the given location.
  //! The program is destroyed.
  void destructive_insert(targett target, goto_programt &p)
  {
    instructions.splice(target, p.instructions);
  }

  //! Adds an instruction at the end.
  //! \return The newly added instruction.
  targett add_instruction()
  {
    instructions.emplace_back();
    targett tmp = instructions.end();
    return --tmp;
  }

  //! Adds a copy of the given instruction at the end.
  //! \return The newly added instruction.
  targett add_instruction(instructiont &instruction)
  {
    instructions.emplace_back(instruction);
    targett tmp = instructions.end();
    return --tmp;
  }

  //! Adds an instruction of given type at the end.
  //! \return The newly added instruction.
  targett add_instruction(goto_program_instruction_typet type)
  {
    instructions.emplace_back(type);
    targett tmp = instructions.end();
    return --tmp;
  }

  //! Output goto program to given stream
  void dump() const;

  //! Output goto-program to given stream
  std::ostream &output(
    const namespacet &ns,
    const irep_idt &identifier,
    std::ostream &out) const;

  /// Sets the `function` member of each instruction if not yet set, or
  /// unconditionally when \p force is true (e.g. to re-tag a body copied from
  /// another function, as contract renaming does).
  /// Note that a goto program need not be a goto function and therefore,
  /// we cannot do this in update(), but only at the level of
  /// of goto_functionst where goto programs are guaranteed to be
  /// named functions.
  void
  update_instructions_function(const irep_idt &function_id, bool force = false)
  {
    for (auto &instruction : instructions)
    {
      if (force || instruction.function.empty())
      {
        instruction.function = function_id;
      }
    }
  }

  //! Compute the target numbers
  void compute_target_numbers();

  //! Compute location numbers
  void compute_location_numbers(unsigned &nr)
  {
    for (auto &instruction : instructions)
      instruction.location_number = nr++;
  }

  //! Compute location numbers
  void compute_location_numbers()
  {
    unsigned nr = 0;
    compute_location_numbers(nr);
  }

  //! Compute loop numbers
  void compute_loop_numbers(unsigned int &num);

  //! Update all indices
  void update();

  //! Is the program empty?
  bool empty() const
  {
    return instructions.empty();
  }

  //! Constructor
  goto_programt() : hide(false)
  {
  }
  virtual ~goto_programt() = default;

  //! Swap the goto program
  void swap(goto_programt &program)
  {
    program.instructions.swap(instructions);
  }

  //! Clear the goto program
  void clear()
  {
    instructions.clear();
  }

  //! Copy a full goto program, preserving targets
  void copy_from(const goto_programt &src);

  typedef std::set<irep_idt> decl_identifierst;
  /// get the variables in decl statements
  void get_decl_identifiers(decl_identifierst &decl_identifiers) const;
};

bool operator<(
  goto_programt::const_targett i1,
  goto_programt::const_targett i2);

/// Whether \p it is the last case test of a switch, so failing it takes the
/// default. convert_switch emits the tests back to back, separated only by
/// checks on the switch value, and ends them with the default jump (or the
/// SKIP that optimize_guarded_gotos leaves of it).
inline bool is_last_switch_case_test(goto_programt::const_targett it)
{
  if (it->switch_case_ids.empty())
    return false;
  do
    ++it;
  while (it->is_assert() || it->is_assume());
  return !it->is_goto() || it->switch_case_ids.empty();
}

struct const_target_hash
{
  std::size_t operator()(const goto_programt::const_targett t) const
  {
    using hash_typet = decltype(&(*t));
    return std::hash<hash_typet>{}(&(*t));
  }
};

/// Functor to check whether iterators from different collections point at the
/// same object.
struct pointee_address_equalt
{
  template <class A, class B>
  bool operator()(const A &a, const B &b) const
  {
    return &(*a) == &(*b);
  }
};

#endif
