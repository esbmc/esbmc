/// \file frame_enforcer.h
/// \brief Observational frame-rule enforcement for verification.
///
/// This module implements the "Snapshot → Havoc → Assume/Assert(Unchanged ==
/// Snapshot)" pattern used in two contexts:
///
/// 1. Loop invariants (ASSUME mode): Bridges the inductive gap in k-induction
///    by assuming unassigned variables retain pre-havoc values.
///
/// 2. Function contracts (ASSERT mode): Checks assigns clause compliance by
///    asserting that variables NOT in the assigns set are unchanged after
///    the function call.
///
/// Key operations:
/// 1. materialize_snapshots: Capture pre-state before havoc/call
/// 2. enforce_frame_rule: Constrain/check post-state for unassigned variables
/// 3. replace_old_with_snapshots: Support old() references in invariants
/// 4. collect_global_variables: Gather all accessible globals from symbol table

#ifndef GOTO_PROGRAMS_FRAME_ENFORCER_H
#define GOTO_PROGRAMS_FRAME_ENFORCER_H

#include <goto-programs/goto_program.h>
#include <util/symtab/context.h>
#include <irep2/irep2_expr.h>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <vector>

/// Enforcement mode: ASSUME constrains search space (loops), ASSERT checks
/// compliance (contracts)
enum class frame_modet
{
  ASSUME,
  ASSERT
};

class frame_enforcert
{
public:
  /// \brief Snapshot entry: maps an original expression to its snapshot symbol
  struct snapshot_entryt
  {
    expr2tc original_expr; ///< The variable being snapshotted (e.g., "i")
    expr2tc snapshot_sym;  ///< The snapshot symbol (e.g.,
                           ///< "__ESBMC_frame_snap_loop_0_i")
  };

  frame_enforcert(contextt &_context);

  /// \brief Materialize snapshots for a set of variables.
  /// Generates DECL + ASSIGN instructions that capture the current value of
  /// each variable into a fresh snapshot symbol. Call this BEFORE havoc/call.
  ///
  /// \param vars_to_snapshot Variables to create snapshots for
  /// \param dest GOTO program to append snapshot instructions to
  /// \param loc Source location for generated instructions
  /// \param scope_prefix Unique prefix for snapshot symbol names (e.g.,
  /// "loop_0")
  void materialize_snapshots(
    const std::vector<expr2tc> &vars_to_snapshot,
    goto_programt &dest,
    const locationt &loc,
    const std::string &scope_prefix);

  /// \brief Capture the pointer each `*p` or `p->field` target goes through.
  /// ASSERT mode then excuses the named member of a snapshotted variable the
  /// pointer denoted on entry. Call after materialize_snapshots, before the
  /// call.
  void capture_pointee_targets(
    const std::vector<expr2tc> &explicit_assigns,
    goto_programt &dest,
    const locationt &loc);

  /// \brief Give what holds whenever the loop starts an iteration.
  /// An index that the loop changes, `a[i]` in a loop that steps `i`, names
  /// another element in every iteration. With these conditions ASSUME mode
  /// keeps the elements that no iteration can name; without them it assumes
  /// nothing of such an array. Call after materialize_snapshots, and only for a
  /// loop that changes nothing but the snapshotted variables. \p complete is
  /// false where more holds than \p conditions say.
  void set_iteration_conditions(
    const std::vector<expr2tc> &conditions,
    bool complete);

  /// \brief Enforce frame rule with configurable mode.
  /// For each snapshotted variable NOT in explicit_assigns, generates either
  /// ASSUME(var == snapshot_var) or ASSERT(var == snapshot_var).
  ///
  /// ASSUME mode (loops): constrains search space for k-induction
  /// ASSERT mode (contracts): checks assigns clause compliance
  /// An array whose ASSUME is withheld, or whose named elements differ between
  /// iterations, is snapshotted again there, and a later ASSERT on the same
  /// enforcer compares it against that post-havoc copy.
  ///
  /// \param explicit_assigns Variables explicitly allowed to change
  /// \param dest GOTO program to append instructions to
  /// \param loc Source location for generated instructions
  /// \param mode ASSUME for loops (default), ASSERT for contracts
  void enforce_frame_rule(
    const std::vector<expr2tc> &explicit_assigns,
    goto_programt &dest,
    const locationt &loc,
    frame_modet mode = frame_modet::ASSUME);

  /// \brief The condition that an assigns target reached through a pointer on
  /// entry may name member \p path of the \p pointee that \p ptr points at, or
  /// anything of it if \p path is empty. Targets through a pointer for which
  /// \p excluded holds do not count. Call after capture_pointee_targets.
  expr2tc named_by_pointer(
    const expr2tc &ptr,
    const type2tc &pointee,
    const std::vector<irep_idt> &path,
    const std::function<bool(const expr2tc &)> &excluded) const;

  /// \brief Replace old() references in an expression with snapshot variables.
  /// Walks the expression tree and replaces any symbol matching a snapshotted
  /// variable's original with the corresponding snapshot symbol.
  ///
  /// \param expr Expression potentially containing old() references
  /// \return Expression with old() replaced by snapshot symbols
  expr2tc replace_old_with_snapshots(const expr2tc &expr) const;

  /// \brief Rewrite \p expr to denote what it denoted before the havoc or call,
  ///        by substituting each snapshotted symbol for its snapshot.
  /// Unlike replace_old_with_snapshots this does not look for an old() marker:
  /// it is for expressions that are implicitly pre-state, such as the index of
  /// an assigns target.
  expr2tc in_pre_state(const expr2tc &expr) const;

  /// \brief Collect all accessible global variables from the symbol table.
  /// Returns symbol2tc expressions for all static-lifetime lvalue symbols,
  /// excluding __ESBMC_* internal symbols, functions, and types.
  ///
  /// \param context Symbol table to scan
  /// \return Vector of symbol2tc expressions for global variables
  static std::vector<expr2tc> collect_global_variables(const contextt &context);

  /// \brief Classification of assigns targets into direct, pointer, and
  /// struct-field categories. Used to separate structurally-matchable targets
  /// from pointer-typed targets that require aliasing disjunctions, and from
  /// direct struct field targets that require per-field compliance checking.
  struct classified_assignst
  {
    std::vector<expr2tc>
      direct_targets; ///< Non-pointer targets matched structurally
    std::vector<expr2tc>
      pointer_targets; ///< Pointer-typed targets from *ptr pattern
    /// Direct struct field targets: maps global struct symbol name to the set
    /// of field names explicitly assigned.  Used to generate per-field
    /// compliance assertions instead of a coarse whole-struct assertion.
    /// Example: __ESBMC_assigns(global_pt.x) →
    /// struct_field_targets["global_pt"] = {"x"}
    std::map<irep_idt, std::set<irep_idt>> struct_field_targets;
    /// Pointer-struct-field targets: maps pointer symbol name to the member
    /// paths explicitly assigned through that pointer.
    /// Example: __ESBMC_assigns(ctx->count, ctx->pos.x) →
    /// ptr_field_targets["ctx"] = {{"count"}, {"pos", "x"}}
    /// A path through a second pointer, `ctx->sub->a`, names no member of *ctx.
    std::map<irep_idt, std::set<std::vector<irep_idt>>> ptr_field_targets;
    /// Array-element targets: maps an array symbol name to the indices the
    /// clause names. Used to assert every *other* element unchanged instead of
    /// the whole array, which any write falsifies.
    /// Example: __ESBMC_assigns(global[i]) → array_elem_targets["global"] = {i}
    std::map<irep_idt, std::vector<expr2tc>> array_elem_targets;
  };

  /// \brief Classify assigns targets into direct and pointer categories.
  /// - Pointer-typed symbols (from Clang simplifying &(*ptr) to ptr) →
  /// pointer_targets
  /// - Dereference expressions → extract pointer operand → pointer_targets
  /// - Everything else → direct_targets
  static classified_assignst
  classify_assigns_targets(const std::vector<expr2tc> &explicit_assigns);

private:
  contextt &context;

  /// Active snapshot entries from the most recent materialize_snapshots call
  std::vector<snapshot_entryt> active_snapshots;

  /// Arrays whose post-havoc frame was withheld, snapshotted after the havoc
  /// for the compliance assertion.
  std::vector<snapshot_entryt> post_havoc_snapshots;

  /// An assigns target reached through a pointer.
  struct pointee_targett
  {
    expr2tc ptr;                ///< The pointer
    expr2tc entry_ptr;          ///< Its value on entry
    std::vector<irep_idt> path; ///< Members named in its pointee, or empty
  };
  std::vector<pointee_targett> pointee_targets;

  std::string snapshot_prefix;

  /// The iteration conditions that can be evaluated on any values, and whether
  /// these are all of them.
  struct iteration_conditionst
  {
    std::vector<expr2tc> usable;
    bool complete;
    void add(const expr2tc &condition);
  };
  std::optional<iteration_conditionst> iteration_conditions;

  /// The variables that indices of assigns targets read and the loop changes,
  /// with their values at the start of the iteration.
  std::vector<snapshot_entryt> iteration_start;

  /// Replace each index of an assigns target by its value on entry.
  void read_indices_at_entry(classified_assignst &classified) const;

  /// Frame \p var, whose baseline is \p snap, if it is an array of which the
  /// clause names elements. Returns false if that is left to the caller.
  bool frame_named_elements(
    classified_assignst &classified,
    const expr2tc &var,
    const expr2tc &snap,
    frame_modet mode,
    goto_programt &dest,
    const locationt &loc);

  /// Take from \p classified the indices into \p var that the loop changes.
  std::vector<expr2tc> take_moving_indices(
    classified_assignst &classified,
    const expr2tc &var) const;

  /// Whether the iteration conditions say which elements \p indices can name.
  bool bounds_named_elements(const std::vector<expr2tc> &indices) const;

  /// The condition that \p element is what one of \p indices names in some
  /// iteration, whose state is declared in \p dest.
  expr2tc named_in_some_iteration(
    const std::vector<expr2tc> &indices,
    const expr2tc &element,
    goto_programt &dest,
    const locationt &loc);

  /// Keep the values that \p var and what \p indices read have now, after the
  /// havoc, for the compliance check of the iteration.
  void start_iteration(
    const expr2tc &var,
    const std::vector<expr2tc> &indices,
    goto_programt &dest,
    const locationt &loc);

  /// \p expr with each variable of \p values replaced by the value it has
  /// there.
  static expr2tc
  with_values(const expr2tc &expr, const std::vector<snapshot_entryt> &values);

  expr2tc capture(
    const expr2tc &var,
    goto_programt &dest,
    const locationt &loc,
    const std::string &comment);

  /// The snapshot @p entry's variable is compared with: its latest post-havoc
  /// snapshot in ASSERT mode if there is one, else its pre-state snapshot.
  expr2tc frame_baseline(const snapshot_entryt &entry, frame_modet mode) const;

  /// Counter for generating unique snapshot names
  size_t snapshot_counter;

  /// \brief Create a snapshot symbol in the symbol table.
  /// Follows the same pattern as contracts.cpp create_snapshot_variable:
  /// symbolt → context.move_symbol_to_context → symbol2tc
  ///
  /// \param original Expression to snapshot (determines type)
  /// \param prefix Scope prefix for naming
  /// \param index Unique index within this scope
  /// \return symbol2tc expression for the snapshot variable
  expr2tc create_snapshot_symbol(
    const expr2tc &original,
    const std::string &prefix,
    size_t index);
};

#endif /* GOTO_PROGRAMS_FRAME_ENFORCER_H */
