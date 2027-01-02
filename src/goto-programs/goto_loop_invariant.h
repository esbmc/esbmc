#ifndef GOTO_PROGRAMS_GOTO_LOOP_INVARIANT_H_
#define GOTO_PROGRAMS_GOTO_LOOP_INVARIANT_H_

#include <goto-programs/goto_functions.h>
#include <goto-programs/goto_loops.h>
#include <irep2/irep2_guard.h>
#include <util/symtab/context.h>
#include <irep2/irep2_expr.h>
#include <optional>
#include <set>
#include <unordered_set>
#include <vector>

namespace loop_invariant
{
/// Instructions with no effect a caller needs to account for: no write to a
/// tracked variable, no control-flow or heap/external effect. Shared by two
/// scans that both need exactly this and nothing more -- the window between a
/// synthesised marker and the loop head it was emitted for, and
/// goto_invariant_synthesis's reading of a loop body.
bool is_inert_scan_instruction(goto_programt::const_targett t);
} // namespace loop_invariant

// Forward declaration: full definition is in frame_enforcer.h (included in
// .cpp)
class frame_enforcert;

/// \brief Entry point: process loop invariants for all functions.
/// When use_frame_rule is true, enables the observational frame rule
/// (Snapshot → Havoc → Assume) for enhanced inductive verification.
void goto_loop_invariant(
  goto_functionst &goto_functions,
  contextt &context,
  bool use_frame_rule);

/**
 * Combined loop-invariant + k-induction mode.
 *
 * Inserts a non-deterministic "Branch 1" verification block immediately
 * before each annotated loop.  Branch 1 checks that the user-supplied
 * invariant is actually inductive (base case + inductive step), using
 * specially tagged ASSERT instructions so the verifier can distinguish
 * invariant failures from ordinary program assertion failures.
 *
 * The original loop is left untouched for subsequent transformation by
 * goto_k_induction (Branch 2), which adds ASSUME(invariant) after its
 * nondet-assign step to tighten the inductive-step search space.
 */
void goto_loop_invariant_combined(
  goto_functionst &goto_functions,
  contextt &context);

/// The loop invariants whose base case and inductive step are both still
/// claims of @p goto_functions, each as its loop's location and C text. A run
/// that discharges every claim has proved them, so a correctness witness may
/// state them (#10853); one that is not plain C is left out.
std::vector<std::pair<locationt, std::string>> checked_loop_invariants(
  const goto_functionst &goto_functions,
  const namespacet &ns);

class goto_loop_invariantt : public goto_loopst
{
public:
  /// Maximum number of instructions to search backwards from the loop head
  /// when locating the LOOP_INVARIANT instruction.  A typical for-loop init
  /// (DECL + ASSIGN for the counter) contributes 2 steps, leaving ample room
  /// for up to ~4 extra declarations before the invariant.  This is the only
  /// definition: goto_loop_invariant.cpp's free functions name it qualified,
  /// so extract_invariants_near, extract_loop_assigns and
  /// extract_and_remove_side_effects search the same window, and so does
  /// goto_synthesise_loop_invariants when deciding whether a loop already
  /// carries a user-written invariant.
  static constexpr size_t kMaxInvariantSearchBack = 10;

  goto_loop_invariantt(
    const irep_idt &_function_name,
    goto_functionst &_goto_functions,
    goto_functiont &_goto_function,
    contextt &_context,
    bool _use_frame_rule)
    : goto_loopst(
        _function_name,
        _goto_functions,
        _goto_function,
        loop_walkt::cycling),
      context(_context),
      use_frame_rule(_use_frame_rule),
      writes_checked(
        pointers_checked && config.options.get_bool_option("loop-write-check"))
  {
    if (!function_loops.empty())
      goto_loop_invariant();
  }

protected:
  /// For a derived pass, which drives the transformation itself.
  goto_loop_invariantt(
    const irep_idt &_function_name,
    goto_functionst &_goto_functions,
    goto_functiont &_goto_function,
    contextt &_context)
    : goto_loopst(_function_name, _goto_functions, _goto_function),
      context(_context),
      use_frame_rule(false),
      writes_checked(false),
      assume_comment("loop invariant assume (verification branch)")
  {
  }

  contextt &context;
  bool use_frame_rule;
  /// Whether a claim reports a write that symex drops because its pointer has
  /// no target. config.options predates the --no-standard-checks expansion.
  const bool pointers_checked =
    !config.options.get_bool_option("no-pointer-check") &&
    !config.options.get_bool_option("no-standard-checks");
  /// --loop-write-check reports a write outside the havoc as an unmet claim.
  bool writes_checked;
  const char *assume_comment = "loop invariant step case";
  /// The claim number of the current loop's first invariant.
  unsigned first_claim = 0;
  /// The id of the current loop's write region, and the next one to hand out
  /// (--loop-write-check).
  unsigned region_id = 0;
  unsigned next_region_id = 1;

  /// Frame enforcer shared between the havoc step (ASSUME) and the inductive
  /// step (ASSERT compliance check) for the currently-processed loop.
  /// Allocated in insert_havoc_and_assume_before_condition, freed in
  /// convert_loop_with_invariant after insert_inductive_step_and_termination.
  frame_enforcert *active_frame_enforcer = nullptr;
  /// Back edges an enclosing loop's contract already checks and cuts.
  std::set<const goto_programt::instructiont *> absorbed_back_edges;
  /// Assigns targets for the current loop (mirrors loop_assigns passed to
  /// insert_havoc_and_assume_before_condition, kept for use in the ASSERT
  /// step).
  std::vector<expr2tc> active_loop_assigns;
  /// The current loop's variant (__ESBMC_loop_decreases) and the copy of its
  /// value taken at the start of the abstract iteration; nil without one.
  expr2tc active_variant;
  expr2tc active_variant_old;
  void snapshot_variant(goto_programt &dest, const locationt &location);
  /// Copies the current value of \p value into a fresh variable.
  expr2tc snapshot(
    const expr2tc &value,
    const std::string &prefix,
    const locationt &location,
    goto_programt &dest);
  goto_programt save_pointers(
    const loopst &loop,
    const locationt &location,
    goto_programt &dest);
  void check_variant(
    goto_programt &dest,
    const expr2tc &exit_cond,
    const locationt &location);
  /// Largest pointee, in bits, the havoc will cover. Measured on
  /// quantified_array_invariant: 128 bits is free, 4096 bits costs eight
  /// seconds there and under a second in github_11986, and 16384 bits nine
  /// minutes.
  static constexpr unsigned kMaxHavocPointeeBits = 4096;

  void goto_loop_invariant();

  void convert_loop_with_invariant(loopst &loop);

  // Extract loop invariants from LOOP_INVARIANT instructions
  std::vector<expr2tc> extract_loop_invariants(const loopst &loop);

  // Extract loop assigns targets from LOOP_INVARIANT instructions
  std::vector<expr2tc> extract_loop_assigns(const loopst &loop);

  /**
   * Collect DECL/FUNCTION_CALL instructions immediately before LOOP_INVARIANT
   * that define temporaries used in the invariant.  Remove them from the GOTO
   * program and place them in @p side_effects_out for re-insertion before each
   * ASSERT/ASSUME so they are re-evaluated with the havoc'd variables.
   */
  void extract_and_remove_side_effects(
    goto_programt::targett loop_head,
    const loopst &loop,
    const std::vector<expr2tc> &invariants,
    goto_programt &side_effects_out);

  // Insert ASSERT invariant before loop, preceded by the __ESBMC_old captures
  // and the side_effects
  void insert_assert_before_loop(
    goto_programt::targett &loop_head,
    const std::vector<expr2tc> &invariants,
    const goto_programt &old_captures,
    const goto_programt &side_effects);

  static type2tc havoc_pointee_type(const expr2tc &ptr, const namespacet &ns);

  /// Pointers to the objects the loop writes through a pointer, to havoc at
  /// its head; nothing when the havoc cannot reach them all, which leaves the
  /// loop to the unwinder.
  std::optional<std::vector<expr2tc>> written_targets(const loopst &loop);

  /// Whether symex may find the target of a later write in a value of \p type:
  /// a pointer, or an integer that the program may turn into one.
  bool holds_target(const type2tc &type) const;
  /// Whether some integer is cast to a pointer, once holds_target needs it.
  mutable std::optional<bool> integers_become_pointers;

  /// Whether the havoc of \p loop, whose written_targets are \p targets, may
  /// take the target from a pointer with no claim to report the writes that
  /// are then lost, in this iteration or later.
  bool loses_writes(
    const loopst &loop,
    const std::optional<std::vector<expr2tc>> &targets) const;

  /// Havoc the objects \p targets point to, or, when it is null, what the loop
  /// contract's assigns clause names.
  void havoc_pointees(
    const std::vector<expr2tc> *targets,
    const std::vector<expr2tc> &loop_assigns,
    const locationt &loc,
    goto_programt &dest);

  /// Make the havoc intrinsic \p function known to later passes.
  void declare_havoc(const expr2tc &function);

  /// Havoc what a loop contract's assigns clause names.
  void havoc_declared(
    const std::vector<expr2tc> &targets,
    const locationt &loc,
    goto_programt &dest);

  /// Assume in \p dest, after the havoc, what the frame rule keeps of the state
  /// before the loop. At \p head, which starts every iteration, \p invariants
  /// hold, and no others if \p complete. \p targets is as for
  /// insert_havoc_and_assume_before_condition.
  void assume_frame(
    const loopst &loop,
    goto_programt::const_targett head,
    std::vector<expr2tc> invariants,
    bool complete,
    const std::vector<expr2tc> &loop_assigns,
    const std::vector<expr2tc> *targets,
    goto_programt &dest);

  /// Append to \p dest the havoc of all \p loop writes and the assumption of
  /// \p invariants, with \p side_effects between the two. It belongs right
  /// before \p loop_head, which must be the loop head's own instruction, so
  /// that everything the guard evaluates runs after the havoc.
  void insert_havoc_and_assume_before_condition(
    goto_programt &dest,
    goto_programt::const_targett loop_head,
    const loopst &loop,
    const std::vector<expr2tc> &invariants,
    const std::vector<expr2tc> &loop_assigns,
    const goto_programt &side_effects,
    const std::vector<expr2tc> *targets);

  // Insert inductive step verification and loop termination
  // (prepends side_effects before the ASSERT)
  void insert_inductive_step_and_termination(
    const loopst &loop,
    goto_programt::targett loop_exit,
    const std::vector<expr2tc> &invariants,
    const goto_programt &side_effects);
};

// ---------------------------------------------------------------------------
// Combined mode: Branch 1 invariant verification pass
// ---------------------------------------------------------------------------

/**
 * Handles the Branch 1 (invariant inductivity check) for one function in
 * the combined --loop-invariant + --k-induction mode.
 *
 * For each loop that carries a LOOP_INVARIANT annotation the pass inserts
 * a non-deterministic verification branch *before* the original loop:
 *
 *   IF !nondet_bool() GOTO original_loop_head   [skip Branch 1]
 *   ASSERT(INV)          [base case  – tagged property="invariant-base-case"]
 *   HAVOC(all the loop writes)
 *   ASSUME(INV)
 *   ASSUME(loop_entry_cond)
 *   <copy of one loop-body iteration>
 *   ASSERT(INV)          [step case – tagged
 * property="invariant-inductive-step"] ASSUME(false)        [terminate Branch 1
 * – never fall through] original_loop_head:  [unchanged; k-induction will
 * transform this]
 *
 * The branch uses std::list::splice() rather than insert_swap() so that
 * existing backward-GOTO targets (which point to original_loop_head) are
 * not disturbed.
 */
class goto_loop_invariant_combinedt : public goto_loop_invariantt
{
public:
  goto_loop_invariant_combinedt(
    const irep_idt &_function_name,
    goto_functionst &_goto_functions,
    goto_functiont &_goto_function,
    contextt &_context)
    : goto_loop_invariantt(
        _function_name,
        _goto_functions,
        _goto_function,
        _context)
  {
    if (!function_loops.empty())
      process_loops_combined();
  }

private:
  void process_loops_combined();

  /// Insert the Branch 1 verification block before @p loop.
  void insert_invariant_verification_branch(loopst &loop);

  /**
   * Copy the loop body instructions (from @p body_begin up to, but not
   * including, @p loop_exit) into @p out. Intra-loop jump targets are remapped
   * to the copied instructions. A jump to @p loop_head ends the copied
   * iteration, falling through or jumping to @p loop_exit ends it under the
   * back edge's continue condition, and a jump out of the loop ends the branch.
   * @p body_begin is the instruction after the loop head when the head is the
   * loop's guard, which ASSUME(entry_cond) models instead, and the head itself
   * otherwise -- a do-while head is a body instruction (issue #7494).
   */
  void copy_loop_body(
    goto_programt::targett loop_head,
    goto_programt::targett body_begin,
    goto_programt::targett loop_exit,
    goto_programt &out) const;
};

#endif /* GOTO_PROGRAMS_GOTO_LOOP_INVARIANT_H_ */
