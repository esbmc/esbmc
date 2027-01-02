#include <goto-programs/goto_k_induction.h>
#include <algorithm>
#include <array>
#include <functional>
#include <goto-programs/goto_loops.h>
#include <goto-programs/loopst.h>
#include <goto-programs/remove_no_op.h>
#include <goto-programs/write_footprint.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_guard.h>
#include <pointer-analysis/andersen.h>
#include <util/config/config.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/base/prefix.h>
#include <util/irep/std_expr.h>
#include <util/irep/migrate.h>
#include <util/symtab/symbol_generator.h>
#include <util/message/message.h>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace
{
using instructiont = goto_programt::instructiont;
// Keyed on the place of the branch in the loop body, so a branch visited twice
// contributes one conjunct to the emitted ASSUME, and a test comes before the
// reads it protects.
using guardst = std::map<size_t, guard2tc>;

/// Cached result of expanding a forward GOTO branch during the entry-
/// condition collection. The boolean is the recursion's return value at
/// this branch (`false_branch && true_branch`, i.e. true iff both
/// subbranches reach the loop end); the guardst is the set of guards
/// that should be merged into the caller's local guardst when this
/// cache entry fires. Storing only the boolean (the legacy design)
/// silently dropped these guards on every cache hit, weakening the
/// entry-condition assume.
struct branch_cache_entryt
{
  bool reaches;
  guardst guards_to_merge;
};
using marked_branchst =
  std::unordered_map<const instructiont *, branch_cache_entryt>;

/// Each forward jump's guard over the values the variables hold at the loop
/// head, where the inductive step assumes it; nil when the body may have
/// changed what the guard reads in a way the guard cannot be rewritten over.
using head_guardst = std::unordered_map<const instructiont *, expr2tc>;

/// What the body has written so far, walking it from the head in order.
struct head_valuest
{
  /// Each written symbol's value over the head's values; nil when unknown.
  std::unordered_map<irep_idt, expr2tc, irep_id_hash> written;
  /// A call or a write through a pointer may have changed any symbol but the
  /// function's own locals whose address no code takes.
  bool opaque = false;
  const std::unordered_set<irep_idt, irep_id_hash> &frame_private;

  expr2tc at_head(const expr2tc &e) const
  {
    if (is_sideeffect2t(e))
      return expr2tc();
    if (is_address_of2t(e))
      return is_symbol2t(to_address_of2t(e).ptr_obj) ? e : expr2tc();
    // A pointer may reach anything but the frame's private locals.
    if (
      is_dereference2t(e) &&
      (opaque ||
       std::any_of(written.begin(), written.end(), [this](const auto &w) {
         return !frame_private.contains(w.first);
       })))
      return expr2tc();
    if (is_symbol2t(e))
    {
      const irep_idt &name = to_symbol2t(e).thename;
      const auto it = written.find(name);
      if (it != written.end())
        return it->second;
      return opaque && !frame_private.contains(name) ? expr2tc() : e;
    }
    expr2tc result = e;
    bool known = true;
    result->Foreach_operand([&](expr2tc &op) {
      if (known && !is_nil_expr(op))
      {
        op = at_head(op);
        known = !is_nil_expr(op);
      }
    });
    return known ? result : expr2tc();
  }
};

/// Calls @p write with each symbol @p instr may write, or with nil when it may
/// write what a pointer reaches or anything a callee can.
void for_each_write(
  const instructiont &instr,
  const std::function<void(const expr2tc &)> &write)
{
  if (instr.is_assign())
  {
    expr2tc base = to_code_assign2t(instr.code).target;
    while (is_index2t(base) || is_member2t(base) || is_typecast2t(base))
      base = is_index2t(base)    ? to_index2t(base).source_value
             : is_member2t(base) ? to_member2t(base).source_value
                                 : to_typecast2t(base).from;
    write(is_symbol2t(base) ? base : expr2tc());
  }
  else if (instr.is_decl())
    write(symbol2tc(get_empty_type(), to_code_decl2t(instr.code).value));
  else if (instr.is_function_call())
  {
    const expr2tc &ret = to_code_function_call2t(instr.code).ret;
    if (!is_nil_expr(ret) && is_symbol2t(ret))
      write(ret);
    write(expr2tc());
  }
  else if (
    !instr.is_goto() && !instr.is_skip() && !instr.is_location() &&
    instr.type != DEAD && !instr.is_assert() && !instr.is_assume())
    write(expr2tc());
}

/// What the inductive step may assume about the state at a loop head.
struct head_conditionst
{
  /// Each forward jump's guard over the head's values; nil when the body may
  /// have changed what it reads in a way it cannot be rewritten over.
  head_guardst guards;
  /// The jumps that leave the loop: they cannot reach its back edge again but
  /// through its head.
  std::unordered_set<const instructiont *> exits;
  /// Conditions an exit test leaves holding at every head but the first.
  std::vector<expr2tc> invariants;
  /// Each instruction's place from the head to the back edge. An earlier
  /// loop's transformation may have put a havoc block, still numbered 0, where
  /// a jump lands, so location numbers cannot tell a back jump.
  std::unordered_map<const instructiont *, size_t> positions;
  /// What reaches the back edge without passing the head again. Code past the
  /// back edge may jump back into the body.
  std::unordered_set<const instructiont *> rejoins;

  bool jumps_back(const instructiont &jump) const
  {
    const auto target = positions.find(&*jump.targets.front());
    return target != positions.end() && target->second <= positions.at(&jump);
  }
};

/// Rewrites each forward jump's guard in [@p loop_head, @p loop_exit) over the
/// head's values. A value is substituted only while every instruction walked
/// so far runs whenever the jump does; past an inner jump the writes may not
/// have happened, so what they write becomes unknown.
///
/// Without @p rewrite, no guard after the body's first write is kept.
///
/// An exit test every iteration passes, that reads what the body wrote before
/// it but nothing the body writes after it, also holds at every later head:
/// the iteration that reaches the back edge did not exit there.
head_conditionst head_guards(
  const goto_programt &body,
  const goto_programt::targett &loop_head,
  const goto_programt::targett &loop_exit,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
  bool rewrite)
{
  head_conditionst result;
  for (auto it = loop_head;; ++it)
  {
    result.positions.emplace(&*it, result.positions.size());
    if (it == loop_exit)
      break;
  }

  std::unordered_map<const instructiont *, std::vector<const instructiont *>>
    predecessors;
  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
  {
    goto_programt::const_targetst successors;
    body.get_successors(it, successors);
    for (const auto &successor : successors)
      if (successor != body.instructions.end())
        predecessors[&*successor].push_back(&*it);
  }
  std::unordered_set<const instructiont *> &rejoins = result.rejoins;
  std::vector<const instructiont *> work{&*loop_exit};
  while (!work.empty())
  {
    const instructiont *node = work.back();
    work.pop_back();
    if (rejoins.insert(node).second && node != &*loop_head)
      for (const instructiont *p : predecessors[node])
        work.push_back(p);
  }

  std::unordered_set<irep_idt, irep_id_hash> frame_private;
  for (const auto &instr : body.instructions)
    if (instr.is_decl())
    {
      const irep_idt &name = to_code_decl2t(instr.code).value;
      if (!address_taken.contains(name))
        frame_private.insert(name);
    }

  // An inner loop repeats the writes between its head and its back edge.
  bool straight = true;
  for (auto it = loop_head; it != loop_exit; ++it)
    if (it->is_goto() && result.jumps_back(*it))
      straight = false;

  head_valuest values{{}, false, frame_private};
  std::vector<goto_programt::targett> exits;
  std::unordered_set<irep_idt, irep_id_hash> declared;
  bool wrote = false;
  for (auto it = loop_head; it != loop_exit; ++it)
  {
    if (it->is_goto())
    {
      const bool leaves = !rejoins.contains(&*it->targets.front());
      if (!result.jumps_back(*it))
      {
        expr2tc g = rewrite || !wrote ? values.at_head(it->guard) : expr2tc();
        if (straight && leaves && !is_nil_expr(g) && g != it->guard)
          exits.push_back(it);
        if (leaves && rewrite)
          result.exits.insert(&*it);
        result.guards[&*it] = std::move(g);
      }
      if (!leaves)
        straight = false;
      continue;
    }
    wrote = wrote || (!it->is_skip() && !it->is_location() &&
                      it->type != DEAD && !it->is_assert() && !it->is_assume());
    if (it->is_decl())
      declared.insert(to_code_decl2t(it->code).value);
    else if (it->is_assign() && is_symbol2t(to_code_assign2t(it->code).target))
    {
      const code_assign2t &assign = to_code_assign2t(it->code);
      values.written[to_symbol2t(assign.target).thename] =
        straight ? values.at_head(assign.source) : expr2tc();
      continue;
    }
    for_each_write(*it, [&](const expr2tc &symbol) {
      if (is_nil_expr(symbol))
        values.opaque = true;
      else
        values.written[to_symbol2t(symbol).thename] = expr2tc();
    });
  }

  // What the body may write between each exit test and the back edge.
  std::unordered_set<irep_idt, irep_id_hash> written_after;
  bool opaque_after = false;
  auto exit = exits.rbegin();
  for (auto it = loop_exit; exit != exits.rend();)
  {
    --it;
    if (it == *exit)
    {
      bool holds = true;
      for_each_subexpr(it->guard, [&](const expr2tc &e) {
        holds = holds && !is_dereference2t(e);
        if (!is_symbol2t(e))
          return;
        const irep_idt &name = to_symbol2t(e).thename;
        holds = holds && !written_after.contains(name) &&
                !declared.contains(name) &&
                (!opaque_after || frame_private.contains(name));
      });
      if (holds)
        result.invariants.push_back(not2tc(it->guard));
      ++exit;
    }
    for_each_write(*it, [&](const expr2tc &symbol) {
      if (is_nil_expr(symbol))
        opaque_after = true;
      else
        written_after.insert(to_symbol2t(symbol).thename);
    });
  }
  return result;
}

/// Walk the loop body and collect, into @p guards, the conditions under
/// which control flows from @p loop_head to @p loop_exit. Used by
/// transform_loop to derive the entry condition of the loop (the
/// conjunction of every IF-branch guard taken along a body-reaching
/// path). @p cache is a loop-scoped memoisation table keyed on the
/// IF itself; transform_loop builds a fresh one per loop. Keying on
/// location_number instead collides on every instruction a previous
/// loop's transformation spliced in: those carry 0 until
/// goto_functionst::update() runs.
bool get_entry_cond_rec(
  const goto_programt::targett &loop_head,
  const goto_programt::targett &loop_exit,
  const head_conditionst &conditions,
  guardst &guards,
  marked_branchst &cache)
{
  // Let's walk the loop and collect the constraints to enter the
  // loop. This might be messy because of side-effects

  // We jumped outside the loop, don't collect this constraint. A jump that
  // comes back into the body adds none either, and program order cannot walk
  // it.
  if (!conditions.positions.contains(&*loop_head))
    return !conditions.rejoins.contains(&*loop_head);

  goto_programt::targett tmp_head = loop_head;
  for (; tmp_head != loop_exit; tmp_head++)
  {
    auto it = cache.find(&*tmp_head);
    if (it != cache.end())
    {
      // Re-inject the guards the first visit collected here. Storing
      // only `reaches` lost these guards on every cache hit and silently
      // weakened the entry-condition assume.
      guards.insert(
        it->second.guards_to_merge.begin(), it->second.guards_to_merge.end());
      return it->second.reaches;
    }

    /* TODO: disable this for now, it will be used for termination evaluation
     * in the future.

    // Return, assume(0) and assert(0) stop the execution, so ignore these
    // branches too
    if(tmp_head->is_return())
      return true;

    if(tmp_head->is_assume() || tmp_head->is_assert())
      if(is_false(tmp_head->guard))
        return true;
    */

    if (tmp_head->is_goto() && !conditions.jumps_back(*tmp_head))
    {
      // The guard is assumed at the head, so it must read the head's values:
      // `x++; if (x != 5) break;` assumes x + 1 == 5 there, not x == 5.
      expr2tc g = conditions.guards.at(&*tmp_head);
      if (is_nil_expr(g))
      {
        // An exit the head's values cannot express adds no condition.
        if (conditions.exits.contains(&*tmp_head))
          continue;
        return false;
      }
      simplify(g);

      // If the guard is false, we can skip it right away
      if (is_false(g))
        continue;

      // We need to walk the branches and collect constraints that force
      // the path inside the loop and reach the end of the loop body

      auto *const branch = &*tmp_head;
      const size_t position = conditions.positions.at(branch);

      // Walk the true branch
      bool true_branch = true;
      guardst true_branch_guard;
      if (!is_false(g))
      {
        true_branch_guard[position].add(g);
        true_branch = get_entry_cond_rec(
          tmp_head->targets.front(),
          loop_exit,
          conditions,
          true_branch_guard,
          cache);
      }

      // Walk the false branch
      bool false_branch = true;
      guardst false_branch_guard;
      if (!is_true(g))
      {
        goto_programt::targett new_tmp_head = tmp_head;
        make_not(g);
        false_branch_guard[position].add(g);
        false_branch = get_entry_cond_rec(
          ++new_tmp_head, loop_exit, conditions, false_branch_guard, cache);
      }

      // Cache: store BOTH the recursion's reach-status at this branch
      // AND the guards that should be re-injected on a later cache hit.
      branch_cache_entryt entry;
      entry.reaches = false_branch && true_branch;

      // If both sides reach the end of the loop or if neither reaches it
      // we can ignore them
      if (!(false_branch ^ true_branch))
      {
        cache[branch] = std::move(entry);
        return false_branch && true_branch;
      }

      // At least only one of the branches reach the end of the loop, so
      // collect the guards from the non-reaching side.
      if (!true_branch)
      {
        guards.insert(true_branch_guard.begin(), true_branch_guard.end());
        entry.guards_to_merge = std::move(true_branch_guard);
        cache[branch] = std::move(entry);
        return false;
      }

      if (!false_branch)
      {
        guards.insert(false_branch_guard.begin(), false_branch_guard.end());
        entry.guards_to_merge = std::move(false_branch_guard);
        cache[branch] = std::move(entry);
        return false;
      }
    }
  }

  return false;
}

/// loop_varst is an unordered_set hashed by irep2_hash, which folds in
/// irep_idt::hash() -- the string's interning sequence number, not its text.
/// Iteration order therefore depends on what else has been interned earlier in
/// the run, so an unrelated pass that interns a string permutes these havocs
/// (docs/roadmap/scope-clang-c-irep2.md §13). Order by printed form, which is
/// stable across runs; the assignments are mutually independent, so only the
/// order changes.
std::vector<expr2tc> ordered(const loopst::loop_varst &vars)
{
  std::vector<expr2tc> ordered(vars.begin(), vars.end());
  std::sort(
    ordered.begin(), ordered.end(), [](const expr2tc &a, const expr2tc &b) {
      return a->pretty() < b->pretty();
    });
  return ordered;
}

/// What the inductive step havocs for the modified variables of \p loop: a
/// symbol the loop writes only through member chains is replaced by them.
std::vector<expr2tc>
havoc_targets(const loopst &loop, const write_footprintt &footprint)
{
  std::vector<expr2tc> targets;
  for (const expr2tc &var : ordered(loop.get_modified_loop_vars()))
  {
    const loopst::loop_varst *partial = loop.partial_writes(var);
    if (!partial)
    {
      if (const auto *fields = footprint.partial_writes(var))
        targets.insert(targets.end(), fields->begin(), fields->end());
      else
        targets.push_back(var);
      continue;
    }
    const std::vector<expr2tc> chains = ordered(*partial);
    targets.insert(targets.end(), chains.begin(), chains.end());
  }
  return targets;
}

using pinst = std::vector<std::pair<expr2tc, expr2tc>>;

/// What the inductive step havocs at a loop head and on each other edge into
/// the loop.
struct havocst
{
  /// Pointers whose objects are havoced whole (see derivationst).
  std::vector<expr2tc> through;
  std::vector<expr2tc> vars;
  /// Assignments that follow the havocs and give back to a havoced pointer
  /// the objects it may point to (see pin_havoced_pointers).
  pinst pins;
};

/// With \p flag, each havoc takes effect only where \p flag holds.
void add_havoc_assigns(
  goto_programt &dest,
  const havocst &havocs,
  const locationt &location,
  const expr2tc &flag = expr2tc())
{
  const type2tc void_ptr = pointer_type2tc(get_empty_type());
  const expr2tc havoc_object = havoc_object_function();
  // A call cannot be guarded by an if2t, so jump over the object havocs.
  goto_programt::targett skip_objects = dest.instructions.end();
  if (!is_nil_expr(flag) && !havocs.through.empty())
  {
    skip_objects = dest.add_instruction(GOTO);
    skip_objects->inductive_step_instruction = true;
    skip_objects->guard = not2tc(flag);
    skip_objects->location = location;
  }
  // Ahead of the assignments, which interval analysis reads back from the
  // loop head.
  for (const expr2tc &ptr : havocs.through)
  {
    goto_programt::targett t = dest.add_instruction(FUNCTION_CALL);
    t->inductive_step_instruction = true;
    t->code = code_function_call2tc(
      expr2tc(),
      havoc_object,
      std::vector<expr2tc>{typecast2tc(void_ptr, ptr)});
    t->location = location;
  }
  if (skip_objects != dest.instructions.end())
  {
    goto_programt::targett t = dest.add_instruction(SKIP);
    t->inductive_step_instruction = true;
    t->location = location;
    skip_objects->targets.push_back(t);
  }

  const auto add = [&](const expr2tc &lhs, const expr2tc &rhs) {
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->inductive_step_instruction = true;
    t->code = code_assign2tc(
      lhs, is_nil_expr(flag) ? rhs : if2tc(lhs->type, flag, rhs, lhs));
    t->location = location;
  };
  for (auto const &lhs : havocs.vars)
    add(lhs, gen_nondet(lhs->type));
  for (auto const &[lhs, rhs] : havocs.pins)
    add(lhs, rhs);
}

void make_nondet_assign(
  goto_functiont &goto_function,
  goto_programt::targett &loop_head,
  const havocst &havocs,
  const expr2tc &flag,
  const expr2tc &entry,
  const std::vector<std::pair<expr2tc, expr2tc>> &held)
{
  goto_programt dest;
  for (const auto &[held_flag, invariant] : held)
  {
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->inductive_step_instruction = true;
    t->code = code_assign2tc(held_flag, invariant);
    t->location = loop_head->location;
  }
  if (!is_nil_expr(flag))
  {
    goto_programt::targett t = dest.add_instruction(ASSIGN);
    t->inductive_step_instruction = true;
    t->code = code_assign2tc(flag, entry);
    t->location = loop_head->location;
  }
  add_havoc_assigns(dest, havocs, loop_head->location, flag);
  const size_t inserted = dest.instructions.size();
  goto_function.body.insert_swap(loop_head, dest);

  // insert_swap leaves loop_head on the first inserted instruction, so put it
  // back on the original head: exactly `inserted` forward, and never the old
  // "walk while inductive_step_instruction" heuristic, which also swallowed an
  // ASSUME a previous pass had left after the head and so retargeted the back
  // edge past the loop's exit IF.
  std::advance(loop_head, inserted);
}

bool contains_rec(const expr2tc &expr, const loopst::loop_varst &vars)
{
  // Check this node first: if it's a tracked symbol or pointee, we're done.
  if (vars.contains(expr))
    return true;

  // Otherwise recurse into operands and stop at the first match.
  bool res = false;
  expr->foreach_operand([&vars, &res](const expr2tc &e) {
    if (res || is_nil_expr(e))
      return;
    res = contains_rec(e, vars);
  });
  return res;
}

void remove_unrelated_loop_cond(guardst &guards, const loopst &loop)
{
  auto const &loop_vars = loop.get_modified_loop_vars();
  if (loop_vars.empty())
  {
    guards.clear();
    return;
  }

  guardst::iterator g = guards.begin();
  while (g != guards.end())
  {
    expr2tc g_expr = g->second.as_expr();

    if (!contains_rec(g_expr, loop_vars))
      g = guards.erase(g);
    else
      ++g;
  }
}

/// The conjunction of the loop-entry guards, or nil when there is none to
/// assume.
expr2tc entry_condition(const guardst &guards)
{
  guard2tc combined;
  for (auto const &kv : guards)
  {
    expr2tc loop_cond = kv.second.as_expr();

    if (is_nil_expr(loop_cond) || is_true(loop_cond))
      continue;

    // A guard that simplifies to false would make the assume kill the
    // path even before the loop. Preserve the legacy "bail out" choice:
    // any unresolved false among the branch guards skips the whole
    // entry-cond instrumentation.
    if (is_false(loop_cond))
      return expr2tc();

    combined.add(loop_cond);
  }

  expr2tc combined_expr = combined.as_expr();
  if (
    is_nil_expr(combined_expr) || is_true(combined_expr) ||
    is_false(combined_expr))
    return expr2tc();
  return combined_expr;
}

/// Fresh Booleans recording whether the state before a loop enters it.
struct entry_flagst
{
  /// Where the flags go; null when every loop is assumed to be entered.
  contextt *context;
  /// Each flagged loop's head and its flag, when the caller wants them.
  loop_entry_flagst *entered;
  symbol_generator names{"c:@__ESBMC_kind_entry$"};

  expr2tc fresh()
  {
    symbolt &symbol = names.new_symbol(*context, get_bool_type());
    symbol.static_lifetime = true;
    return symbol2tc(get_bool_type(), symbol.id);
  }
};

void assume_loop_entry_cond_before_loop(
  goto_functiont &goto_function,
  goto_programt::targett &loop_head,
  const expr2tc &combined_expr,
  const expr2tc &flag,
  const std::vector<std::pair<expr2tc, expr2tc>> &held)
{
  // Combine all per-branch loop-entry guards into one ASSUME and
  // insert it via raw `insert(loop_head, ...)` immediately before the
  // loop_head IF. This runs *after* make_nondet_assign in
  // transform_loop, so the layout becomes
  //
  //   flag = head test            [inductive_step]   <- make_nondet_assign
  //   x = flag ? NONDET : x       [inductive_step]   <- make_nondet_assign
  //   ASSUME(!flag || entry_cond) [inductive_step]   <- this insert
  //   loop_head: IF !cond GOTO exit                  <- original IF
  //   body
  //   GOTO loop_head  -> back-edge targets the IF
  //   exit:
  //
  // Two properties matter for soundness/precision:
  //   1. The ASSUME comes *after* the NONDET havocs, so it constrains
  //      the just-havoced state (the actual inductive-hypothesis pin),
  //      not the pre-loop concrete values. Without a flag (no head test,
  //      or a loop that writes through a pointer) the havocs and the
  //      ASSUME are unconditional.
  //   2. The ASSUME sits *before* loop_head and is reached only via
  //      fall-through from the havocs. The back-edge
  //      (retarget_back_edge retargets it at loop_head, the
  //      IF) skips both the havocs and the ASSUME on every iteration
  //      after the first, so the natural exit on `cond` is never
  //      blocked by a re-firing entry-cond assume.
  //
  // The legacy `insert_swap(tmp_head, ASSUME)` placement (one ASSUME
  // per branch, swapped *at* the branch instruction) was unsound
  // for the loop_head IF because insert_swap pins external jumps to
  // the iterator: back-edges then landed on the ASSUME and re-fired
  // it on every iteration, killing the natural-exit path in IS and
  // producing vacuous UNSAT proofs (e.g. SV-COMP
  // sll_of_sll_nondet_append-2). The earlier fix that combined the
  // ASSUME and placed it *after* loop_head fixed SLL but over-
  // constrained loops where the body modifies a loop-exit variable
  // (e.g. `i++` in array_3-1): the back-edge re-evaluated the
  // ASSUME on the iteration where the body's increment had pushed
  // the variable past the exit condition, again killing a natural
  // path.
  //
  // Iterate the collected guards directly instead of walking the
  // instruction range and looking each one up: after
  // make_nondet_assign's insert_swap the walk-and-lookup approach
  // missed every guard, so the combined entry condition came out empty
  // and no ASSUME was inserted, regressing post-loop assertions in
  // loop-invariants, incremental-smt, witnesses_validate and
  // esbmc-solidity (issue #4846).
  expr2tc guard = is_nil_expr(combined_expr) || is_nil_expr(flag)
                    ? combined_expr
                    : or2tc(not2tc(flag), combined_expr);
  for (const auto &[held_flag, invariant] : held)
  {
    const expr2tc kept = or2tc(not2tc(held_flag), invariant);
    guard = is_nil_expr(guard) ? kept : and2tc(guard, kept);
  }
  if (is_nil_expr(guard))
    return;

  goto_programt::instructiont instruction;
  instruction.type = ASSUME;
  instruction.guard = guard;
  instruction.inductive_step_instruction = true;
  instruction.location = loop_head->location;
  // The head may be the ASSUME of an interval bound, which this is not.
  instruction.location.remove("comment");
  // The program makes none of these reads here. Without the flag, a failed read
  // could make the ASSUME drop a state the loop is entered in. Overwrites what
  // the head's location may carry from another loop.
  instruction.location.set(
    "#kind_entry",
    !is_nil_expr(flag) && !config.options.get_bool_option("termination"));
  goto_function.body.instructions.insert(loop_head, instruction);
}

void retarget_back_edge(
  goto_programt::targett &loop_head,
  goto_programt::targett &loop_exit)
{
  loop_exit->targets.clear();
  loop_exit->targets.push_front(loop_head);
}

/// Whether control reaches the loop's back edge from @p from without leaving
/// @p loop_range. The program-order range between the head and the back edge
/// over-approximates the loop body: a block that only jumps out of the loop
/// can sit inside the range, and havocing an edge into that block would
/// clobber the loop's variables on a path that never runs the loop.
/// @p continue_past_failed_assertions follows a path through a false ASSERT,
/// which get_successors ends; set it when claims past a violation are checked.
bool reaches_back_edge(
  const goto_programt &body,
  goto_programt::const_targett from,
  const std::unordered_set<const instructiont *> &loop_range,
  const instructiont *back_edge,
  bool continue_past_failed_assertions)
{
  std::unordered_set<const instructiont *> seen;
  std::vector<goto_programt::const_targett> work{from};
  while (!work.empty())
  {
    const goto_programt::const_targett it = work.back();
    work.pop_back();
    if (&*it == back_edge)
      return true;
    if (!loop_range.contains(&*it) || !seen.insert(&*it).second)
      continue;

    goto_programt::const_targetst successors;
    body.get_successors(it, successors);
    if (
      continue_past_failed_assertions && it->is_assert() && successors.empty())
      successors.push_back(std::next(it));
    work.insert(work.end(), successors.begin(), successors.end());
  }
  return false;
}

/// The jumps that enter the loop somewhere other than its head: a rotated
/// (bottom-test) loop is entered at its test rather than at its head, and a
/// switch dispatches through trampolines that jump past the head into the
/// middle of the body. Without a havoc on those edges the inductive step
/// symexes the concrete initial state and truncates at k instead of inducting
/// (#7565). Jumps to the head are already covered: insert_swap pins those to
/// the havoc block it writes there.
///
/// Only unconditional jumps can be havoced. The havocs go in front of the jump
/// itself, so every execution reaching them goes on to enter the loop; a
/// conditional jump also falls through to a non-entry path, so splitting that
/// edge would need a trampoline block, and the new edges would have to be
/// revalidated against goto_loopst and remove_unreachable. A conditional entry
/// disables the inductive step instead (see goto_k_induction).
std::vector<goto_programt::targett> collect_entry_jumps(
  goto_programt &body,
  const loopst &loop,
  bool continue_past_failed_assertions)
{
  std::unordered_set<const instructiont *> loop_range;
  for (goto_programt::targett it = loop.get_original_loop_head();
       it != body.instructions.end();
       ++it)
  {
    loop_range.insert(&*it);
    if (it == loop.get_original_loop_exit())
      break;
  }
  const instructiont *back_edge = &*loop.get_original_loop_exit();

  std::vector<goto_programt::targett> jumps;
  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
  {
    if (loop_range.contains(&*it) || !it->is_goto())
      continue;
    for (const auto &target : it->targets)
      if (
        target != loop.get_original_loop_head() &&
        loop_range.contains(&*target) &&
        reaches_back_edge(
          body, target, loop_range, back_edge, continue_past_failed_assertions))
      {
        jumps.push_back(it);
        break;
      }
  }
  return jumps;
}

/// Havoc the loop's modified variables on each edge in @p jumps, by splicing
/// the assignments in front of the jump. insert_swap keeps them on every
/// incoming edge, and because nothing but assignments is added the control
/// flow graph is unchanged -- no block to place, no edge for loop detection
/// to mistake for a back edge, and nothing for remove_unreachable to strip.
/// Every other edge into the jump crosses the havocs too, which on an
/// irreducible CFG costs precision but never soundness: a nondet assignment
/// subsumes the concrete one it replaces.
void havoc_entry_jumps(
  goto_programt &body,
  const havocst &havocs,
  const std::vector<goto_programt::targett> &jumps)
{
  for (const goto_programt::targett &jump : jumps)
  {
    // Only the loop head is insert_swapped between collection and here, and
    // collect_entry_jumps excluded it, so the iterator still holds the GOTO.
    assert(jump->is_goto() && is_true(jump->guard));
    goto_programt dest;
    add_havoc_assigns(dest, havocs, jump->location);
    body.insert_swap(jump, dest);
  }
}

/// Per-loop k-induction transformation: havoc each loop's modified
/// variables and inject an ASSUME of the loop entry condition right
/// before the loop head.
void transform_loop(
  entry_flagst &entry_flags,
  goto_functiont &goto_function,
  loopst &loop,
  const havocst &havocs,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
  bool continue_past_failed_assertions)
{
  goto_programt::targett loop_head = loop.get_original_loop_head();
  goto_programt::targett loop_exit = loop.get_original_loop_exit();

  std::vector<goto_programt::targett> entry_jumps = collect_entry_jumps(
    goto_function.body, loop, continue_past_failed_assertions);
  std::erase_if(entry_jumps, [](const goto_programt::targett &jump) {
    return !is_true(jump->guard);
  });

  // Loop-scoped cache for get_entry_cond_rec. Nested loops in the same
  // function don't reuse entries because we construct a fresh cache per
  // call.
  marked_branchst cache;
  guardst guards;
  const bool can_flag = entry_flags.context != nullptr;
  const head_conditionst at_head = head_guards(
    goto_function.body, loop_head, loop_exit, address_taken, can_flag);
  get_entry_cond_rec(loop_head, loop_exit, at_head, guards, cache);

  // Remove loop conditions not related to the written variables
  remove_unrelated_loop_cond(guards, loop);

  // Order matters: the flag reads the state before the havocs, and the
  // entry-cond ASSUME constrains the state *after* them, so we emit the
  // flag and the havocs first and then place the ASSUME just before
  // loop_head.
  // make_nondet_assign also rewinds loop_head back onto the original
  // loop head (post its advance-by-`inserted` step), so by the time
  // assume_loop_entry_cond_before_loop runs the iterator is correct
  // and the ASSUME ends up between the havocs and the IF.

  // A state before the loop that fails the entry condition leaves the loop in
  // its first iteration, so it keeps its values and the entry assumption does
  // not apply to it: assuming it there would drop every path that leaves early
  // (#10154). Every guard is over the head's values, so the state before the
  // loop can be tested; without a flag, guards after a write are not kept.
  const expr2tc entry = entry_condition(guards);
  const expr2tc flag =
    can_flag && !is_nil_expr(entry) ? entry_flags.fresh() : expr2tc();

  // The first head sees the state before the loop, so an invariant that holds
  // there holds at every head. A jump into the body starts elsewhere.
  std::vector<std::pair<expr2tc, expr2tc>> held;
  if (can_flag && entry_jumps.empty())
    for (const expr2tc &invariant : at_head.invariants)
      held.emplace_back(entry_flags.fresh(), invariant);

  // Create the nondet assignments on the beginning of the loop
  make_nondet_assign(goto_function, loop_head, havocs, flag, entry, held);
  // A jump into the body leaves the flag as the last pass over the head set it.
  if (entry_flags.entered && !is_nil_expr(flag) && entry_jumps.empty())
    (*entry_flags.entered)[&*loop_head] = flag;

  // Assume the loop entry condition before going into the loop
  assume_loop_entry_cond_before_loop(
    goto_function, loop_head, entry, flag, held);

  retarget_back_edge(loop_head, loop_exit);

  havoc_entry_jumps(goto_function.body, havocs, entry_jumps);
}

/// What a pointer may point to: the named objects, and whether it may also
/// reach the heap or anything at all.
struct targetst
{
  loopst::loop_varst named;
  bool heap = false;
  bool anything = false;
  bool nondet = false;
};

targetst targets_of(
  andersent &points_to,
  goto_programt::const_targett location,
  const expr2tc &ptr)
{
  value_setst::valuest values;
  points_to.get_values(location, ptr, values);
  targetst t;
  for (const expr2tc &v : values)
  {
    const expr2tc object =
      is_object_descriptor2t(v) ? to_object_descriptor2t(v).object : expr2tc();
    if (is_nil_expr(object))
      t.anything = true;
    else if (andersent::is_nondet_object(object))
      t.nondet = true;
    else if (is_symbol2t(object) && check_var_name(object))
      t.named.insert(object);
    else if (is_dynamic_object2t(object))
      t.heap = true;
    else
      t.anything = true;
  }
  return t;
}

targetst
targets_of(andersent &points_to, const loopst &loop, const expr2tc &ptr)
{
  return targets_of(points_to, loop.get_original_loop_head(), ptr);
}

/// Whether a pointer may hold the address of an object or function that symex
/// can resolve.
bool may_have_target(const targetst &t)
{
  return !t.named.empty() || t.heap || t.anything;
}

/// Whether the program compares an unconstrained pointer with one that may hold
/// an address. Symex resolves the first to that target under an assumption that
/// they are equal, and the points-to sets do not.
bool compares_nondet_with_address(
  const goto_functionst &goto_functions,
  andersent &points_to)
{
  bool found = false;
  forall_goto_functions (it, goto_functions)
    forall_goto_program_instructions (i, it->second.body)
      for (const expr2tc &e : {i->code, i->guard})
        for_each_subexpr(e, [&](const expr2tc &sub) {
          if (found || (!is_equality2t(sub) && !is_notequal2t(sub)))
            return;
          const targetst x = targets_of(points_to, i, *sub->get_sub_expr(0));
          const targetst y = targets_of(points_to, i, *sub->get_sub_expr(1));
          found = (x.nondet && may_have_target(y)) ||
                  (y.nondet && may_have_target(x));
        });
  return found;
}

/// Marks the calls and writes through pointers that no target flows into, which
/// symex skips in the base case too. See also mark_writes_in_loop.
void mark_without_target(goto_functionst &goto_functions, andersent &points_to)
{
  const bool nondet_resolves =
    compares_nondet_with_address(goto_functions, points_to);
  // Such a call also writes through globals.
  const bool havocs_unknown_calls =
    config.options.get_bool_option("havoc-undefined-functions");
  Forall_goto_functions (it, goto_functions)
    Forall_goto_program_instructions (i, it->second.body)
    {
      bool resolves = false;
      const auto add_pointer = [&](const expr2tc &pointer) {
        const targetst t = targets_of(points_to, i, pointer);
        resolves |= may_have_target(t) || (t.nondet && nondet_resolves);
      };
      const auto add_dereferences = [&](const expr2tc &e) {
        for_each_subexpr(e, [&](const expr2tc &sub) {
          if (is_dereference2t(sub))
            add_pointer(to_dereference2t(sub).value);
        });
      };
      if (i->is_assign())
        add_dereferences(to_code_assign2t(i->code).target);
      else if (i->is_function_call())
      {
        const code_function_call2t &call = to_code_function_call2t(i->code);
        if (is_dereference2t(call.function))
          add_pointer(to_dereference2t(call.function).value);
        else if (havocs_unknown_calls)
          continue;
        else
        {
          // An intrinsic may write through its arguments.
          add_dereferences(call.ret);
          for (const expr2tc &operand : call.operands)
            if (!is_nil_expr(operand) && is_pointer_type(operand))
              add_pointer(operand);
        }
      }
      else
        continue;
      i->may_stay_unresolved = !resolves;
    }
}

bool names(const loopst::loop_varst &vars, const irep_idt &name)
{
  return std::any_of(vars.begin(), vars.end(), [&name](const expr2tc &v) {
    return is_symbol2t(v) && to_symbol2t(v).thename == name;
  });
}

/// Whether an expression has no side effect but a nondet value.
bool only_nondet_effects(const expr2tc &e)
{
  bool pure = true;
  for_each_subexpr(e, [&pure](const expr2tc &sub) {
    pure &= !is_sideeffect2t(sub) ||
            to_sideeffect2t(sub).kind == sideeffect2t::allockind::nondet;
  });
  return pure;
}

/// Whether \p lvalue is a part of a variable goto_loopst tracks or one
/// declared in the scanned range.
bool writes_tracked_variable(
  expr2tc lvalue,
  const std::unordered_set<irep_idt, irep_id_hash> &declared)
{
  lvalue = whole_object(lvalue);
  return check_var_name(lvalue) ||
         (is_symbol2t(lvalue) &&
          declared.contains(to_symbol2t(lvalue).thename));
}

/// Whether every path through \p body stops at an ASSUME(false) before its end,
/// as in the library models of abort() and exit().
bool never_returns(const goto_programt &body)
{
  std::unordered_set<const goto_programt::instructiont *> seen;
  std::vector<goto_programt::const_targett> work{body.instructions.begin()};
  while (!work.empty())
  {
    const goto_programt::const_targett it = work.back();
    work.pop_back();
    if (!seen.insert(&*it).second || (it->is_assume() && is_false(it->guard)))
      continue;
    if (it->is_end_function())
      return false;
    goto_programt::const_targetst next;
    body.get_successors(it, next);
    work.insert(work.end(), next.begin(), next.end());
  }
  return true;
}

/// Whether the instructions in [\p it, \p end], and every function they call,
/// change only variables goto_loopst records as modified: no write through a
/// pointer or to a model variable, no allocation or free, no intrinsic.
bool changes_only_tracked_variables(
  const goto_functionst &goto_functions,
  goto_programt::const_targett it,
  goto_programt::const_targett end,
  std::unordered_set<irep_idt, irep_id_hash> &visited)
{
  std::unordered_set<irep_idt, irep_id_hash> declared;
  for (;; ++it)
  {
    switch (it->type)
    {
    case DECL:
      declared.insert(to_code_decl2t(it->code).value);
      break;
    case GOTO:
    case ASSUME:
    case ASSERT:
    case SKIP:
    case LOCATION:
    case DEAD:
    case END_FUNCTION:
      break;
    case RETURN:
      if (!only_nondet_effects(it->code))
        return false;
      break;
    case ASSIGN:
    {
      const code_assign2t &assign = to_code_assign2t(it->code);
      if (
        !writes_tracked_variable(assign.target, declared) ||
        !only_nondet_effects(assign.source))
        return false;
      break;
    }
    case FUNCTION_CALL:
    {
      const code_function_call2t &call = to_code_function_call2t(it->code);
      if (
        !is_symbol2t(call.function) ||
        (!is_nil_expr(call.ret) &&
         !writes_tracked_variable(call.ret, declared)) ||
        !std::all_of(
          call.operands.begin(), call.operands.end(), only_nondet_effects))
        return false;
      const irep_idt &name = to_symbol2t(call.function).thename;
      const auto callee = goto_functions.function_map.find(name);
      if (
        callee == goto_functions.function_map.end() ||
        !callee->second.body_available)
        return false;
      const goto_programt &body = callee->second.body;
      // The path ends in the callee, as in abort(), so its writes reach no
      // later state.
      if (never_returns(body))
        break;
      if (
        visited.insert(name).second && !changes_only_tracked_variables(
                                         goto_functions,
                                         body.instructions.begin(),
                                         std::prev(body.instructions.end()),
                                         visited))
        return false;
      break;
    }
    default:
      return false;
    }
    if (it == end)
      return true;
  }
}

/// Where the program's loops and direct calls are, and so which instructions
/// may run inside a loop. Symex disables the step on a call through a
/// function pointer, on recursion and on a thread, so only direct calls run a
/// function.
class loop_shapest
{
public:
  explicit loop_shapest(const goto_functionst &goto_functions);

  /// Whether the instruction at \p location of \p function may run inside
  /// some loop: one of its own function, or one that calls it.
  bool in_loop(const irep_idt &function, unsigned location) const;

  bool called_from_loop(const irep_idt &function) const
  {
    return called_in_loop.contains(function);
  }

  /// Whether it is inside a loop of \p function itself.
  bool in_own_loop(const irep_idt &function, unsigned location) const
  {
    return shapes.at(function).in_loop(location);
  }

private:
  /// A body's loops (see loop_members) and direct calls, by location number.
  struct shapet
  {
    std::vector<std::unordered_set<unsigned>> loops;
    std::vector<std::pair<unsigned, irep_idt>> calls;

    bool in_loop(unsigned location) const
    {
      return std::any_of(
        loops.begin(),
        loops.end(),
        [location](const std::unordered_set<unsigned> &loop) {
          return loop.contains(location);
        });
    }
  };

  using functionst = std::unordered_set<irep_idt, irep_id_hash>;

  functionst reached_from(std::vector<irep_idt> functions) const;

  std::unordered_map<irep_idt, shapet, irep_id_hash> shapes;
  /// The functions some loop may call.
  functionst called_in_loop;
};

loop_shapest::loop_shapest(const goto_functionst &goto_functions)
{
  forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available)
      continue;
    shapet &shape = shapes[it->first];
    const goto_programt &body = it->second.body;
    for (auto instr = body.instructions.begin();
         instr != body.instructions.end();
         ++instr)
    {
      const unsigned loc = instr->location_number;
      if (instr->is_goto())
        for (const auto &target : instr->targets)
          if (target->location_number <= loc)
          {
            std::unordered_set<unsigned> &loop = shape.loops.emplace_back();
            for (const instructiont *member : loop_members(body, target, instr))
              loop.insert(member->location_number);
          }
      if (
        instr->is_function_call() &&
        is_symbol2t(to_code_function_call2t(instr->code).function))
      {
        const irep_idt &callee =
          to_symbol2t(to_code_function_call2t(instr->code).function).thename;
        shape.calls.emplace_back(loc, callee);
      }
    }
  }

  std::vector<irep_idt> called;
  for (const auto &[function, shape] : shapes)
    for (const auto &[location, callee] : shape.calls)
      if (shape.in_loop(location))
        called.push_back(callee);
  called_in_loop = reached_from(std::move(called));
}

/// \p functions and what they call in turn, of those with a body.
loop_shapest::functionst
loop_shapest::reached_from(std::vector<irep_idt> functions) const
{
  functionst reached;
  while (!functions.empty())
  {
    const irep_idt f = functions.back();
    functions.pop_back();
    const auto it = shapes.find(f);
    if (it == shapes.end() || !reached.insert(f).second)
      continue;
    for (const auto &call : it->second.calls)
      functions.push_back(call.second);
  }
  return reached;
}

bool loop_shapest::in_loop(const irep_idt &function, unsigned location) const
{
  return called_from_loop(function) || in_own_loop(function, location);
}

/// What a pointer the loop writes through is computed from: the pointers in
/// scope at the loop head that it is an offset of, and the named objects whose
/// address it takes.
struct rootst
{
  loopst::loop_varst pointers;
  /// Those read before the loop: the head holds what they held then only
  /// while nothing kills them on the way (see dead_at_head).
  loopst::loop_varst read_before;
  loopst::loop_varst objects;
  /// Whether it is, in part, an object allocated in the iteration.
  bool allocated = false;
  /// Whether it may, in part, reach no object symex resolves: it is
  /// unconstrained, or made from an integer that holds no address.
  bool unresolved = false;

  bool empty() const
  {
    return pointers.empty() && objects.empty() && !allocated;
  }

  void merge(const rootst &other)
  {
    pointers.insert(other.pointers.begin(), other.pointers.end());
    read_before.insert(other.read_before.begin(), other.read_before.end());
    objects.insert(other.objects.begin(), other.objects.end());
    allocated |= other.allocated;
    unresolved |= other.unresolved;
  }
};

/// A loop's body, by location number, and the variables the inductive step's
/// havoc of which nothing reads: every path from the head or an unconditional
/// jump into the body assigns them whole before reading them, no loop nested
/// in the body assigns them, and no path from an exit reads them before
/// assigning them. None in a loop a conditional jump enters, which gets no
/// havoc. Read in the iteration, those hold what the body assigned them,
/// provided a call writes no variable whose address is not taken.
struct iterationt
{
  unsigned head = 0;
  unsigned back = 0;
  std::unordered_set<irep_idt, irep_id_hash> reassigned;
  /// Whether no jump enters the body from outside [head, back], so that all an
  /// iteration runs in the loop's function lies there.
  bool closed = false;

  bool contains(unsigned location) const
  {
    return head <= location && location <= back;
  }
};

/// Traces a value back through the locals, parameters and results of called
/// functions, which every call starts afresh, to what the loop head holds. A
/// global that no loop assigns, or a local of the loop's function that none
/// of its loops assigns, whose address nothing takes is never havoced and
/// keeps one value throughout the loop, so every object a write derived from
/// it reaches is one it points to at the head. So is a pointer that every loop
/// of its function only offsets: the step havocs it within the object it holds
/// at the head (see keeps_object). Either needs a value at the head symex
/// resolves (see settled). A local the loop reassigns before every read is
/// traced through its assignments in the body. An object allocated on
/// the way was allocated in the same iteration, which the step executes, so it
/// needs no havoc.
class derivationst
{
public:
  /// \p unsettled: the variables some loop of their function assigns without
  /// reassigning them before every read (see iterationt).
  derivationst(
    const goto_functionst &goto_functions,
    const loop_shapest &shapes,
    std::unordered_set<irep_idt, irep_id_hash> unsettled,
    const contextt *context);

  /// Whether an integer variable or load may hold no address, by the
  /// points-to sets.
  using addresslesst = std::function<bool(const expr2tc &)>;

  /// Adds to \p out what \p value, written in a loop of \p function, derives
  /// from. Returns false when the trace cannot bound it.
  bool roots(
    const irep_idt &function,
    const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
    const iterationt &iteration,
    const addresslesst &addressless,
    const expr2tc &value,
    rootst &out) const;

  /// Whether \p symbol, a pointer local to \p function whose address nothing
  /// takes, keeps its object in every loop of the function: each assigns it
  /// only offsets of itself.
  bool keeps_object(
    const irep_idt &function,
    const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
    const addresslesst &addressless,
    const expr2tc &symbol) const;

  /// Whether symex resolves the objects \p value, read at a loop head of
  /// \p function, may point to.
  bool settled(
    const irep_idt &function,
    const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
    const addresslesst &addressless,
    const expr2tc &value) const;

  /// Whether some loop may assign \p symbol, and so some inductive step
  /// havoc it.
  bool assigned_in_loop(const irep_idt &symbol) const
  {
    return looped.contains(symbol);
  }

  /// Whether \p symbol is a local or parameter of a function other than
  /// \p function, which every call of that function declares afresh.
  bool local_elsewhere(const irep_idt &symbol, const irep_idt &function) const
  {
    const auto it = owner.find(symbol);
    return it != owner.end() && it->second != function;
  }

  std::vector<expr2tc> pointer_sources(const expr2tc &symbol) const
  {
    const irep_idt &name = to_symbol2t(symbol).thename;
    const auto it = defs.find(name);
    if (
      it == defs.end() || pointer_address_taken.contains(name) ||
      (!owner.contains(name) && looped.contains(name)))
      return {};
    std::vector<expr2tc> values;
    for (const deft &d : it->second)
    {
      if (is_nil_expr(d.value) || d.in_own_loop)
        return {};
      if (
        d.argument_source &&
        !pointer_address_taken.contains(to_symbol2t(d.value).thename))
        values.push_back(*d.argument_source);
      else
        values.push_back(d.value);
    }
    return values;
  }

private:
  /// An assignment to a symbol: a value, the result of a call to \p callee,
  /// or neither, for a write to part of the symbol or a call through a
  /// function pointer.
  struct deft
  {
    expr2tc value;
    irep_idt callee;
    unsigned location;
    bool in_own_loop = false;
    /// The function whose call passes the value to a parameter, if any.
    irep_idt caller = {};
    // Borrowed from the preceding GOTO assignment, only for write footprints.
    const expr2tc *argument_source = nullptr;
  };

  struct tracedt
  {
    rootst roots;
    bool traced;
  };
  using memot = std::unordered_map<irep_idt, tracedt, irep_id_hash>;

  struct queryt
  {
    const irep_idt &function;
    const std::unordered_set<irep_idt, irep_id_hash> &address_taken;
    const iterationt &iteration;
    const addresslesst &addressless;
    rootst &out;
    /// Both by whether the trace left the iteration.
    std::array<std::unordered_set<irep_idt, irep_id_hash>, 2> &visiting;
    std::array<memot, 2> &memo;
    /// Short-circuits on a symbol still being traced, after which what the
    /// symbols on the way computed is partial and not memoised.
    unsigned &cycles;
    /// Steps left before the trace gives up and rejects, which a cycle
    /// through many symbols, defeating the memo, would otherwise make
    /// exponential.
    std::size_t &budget;
    /// Whether the trace has left the iteration for what the loop's function
    /// computed before the loop.
    bool outside;

    queryt sub(rootst &roots, bool leaves = false) const
    {
      return {
        function,
        address_taken,
        iteration,
        addressless,
        roots,
        visiting,
        memo,
        cycles,
        budget,
        outside || leaves};
    }
  };

  void
  define(const expr2tc &lhs, const deft &def, bool in_loop, bool in_own_loop);
  void record(
    const goto_functionst &goto_functions,
    const irep_idt &function,
    goto_programt::const_targett it,
    goto_programt::const_targett begin,
    bool in_loop,
    bool in_own_loop,
    const contextt *context);

  bool query(
    const irep_idt &function,
    const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
    const iterationt &iteration,
    const addresslesst &addressless,
    rootst &out,
    const std::function<bool(queryt &)> &f) const;
  bool trace(queryt &q, const expr2tc &value) const;
  /// Whether \p value is \p name moved by offsets that hold no address.
  bool offsets(queryt &q, const expr2tc &value, const irep_idt &name) const;
  /// Adds \p symbol to the roots if the head holds what the trace read.
  bool root(queryt &q, const expr2tc &symbol) const;
  /// Whether symex resolves the objects \p value may point to: no load from
  /// memory feeds it, nor a variable a step havoc leaves unconstrained.
  bool settled(
    queryt &q,
    const expr2tc &value,
    std::unordered_set<irep_idt, irep_id_hash> &seen) const;
  bool settled_def(
    queryt &q,
    const deft &def,
    std::unordered_set<irep_idt, irep_id_hash> &seen) const;
  bool trace_address(queryt &q, expr2tc object) const;
  bool trace_symbol(queryt &q, const expr2tc &symbol) const;
  bool trace_def(queryt &q, const deft &def) const;
  /// Whether an address may flow into \p value, of a type that holds none.
  bool may_hold_address(
    const queryt &q,
    const expr2tc &value,
    std::unordered_set<irep_idt, irep_id_hash> &seen) const;
  /// Traces what \p name holds with \p trace, once per query, leaving the
  /// iteration if \p leaves.
  bool trace_once(
    queryt &q,
    const irep_idt &name,
    bool leaves,
    const std::function<bool(queryt &)> &trace) const;

  std::unordered_map<irep_idt, std::vector<deft>, irep_id_hash> defs;
  /// What each function returns.
  std::unordered_map<irep_idt, std::vector<expr2tc>, irep_id_hash> returns;
  /// The function each local and parameter belongs to.
  std::unordered_map<irep_idt, irep_idt, irep_id_hash> owner;
  std::unordered_set<irep_idt, irep_id_hash> looped;
  /// Assigned inside a loop of its own function, which a caller's loop cannot
  /// do to a local: every call declares it afresh.
  std::unordered_set<irep_idt, irep_id_hash> looped_here;
  std::unordered_set<irep_idt, irep_id_hash> unsettled;
  std::unordered_set<irep_idt, irep_id_hash> pointer_address_taken;
};

void derivationst::define(
  const expr2tc &lhs,
  const deft &def,
  bool in_loop,
  bool in_own_loop)
{
  if (is_nil_expr(lhs))
    return;
  if (is_if2t(lhs))
  {
    define(
      to_if2t(lhs).true_value, {{}, {}, def.location}, in_loop, in_own_loop);
    define(
      to_if2t(lhs).false_value, {{}, {}, def.location}, in_loop, in_own_loop);
    return;
  }

  // p[i] writes through p, not to it.
  bool through_pointer = false;
  expr2tc symbol = lhs;
  while (is_member2t(symbol) || is_index2t(symbol) || is_typecast2t(symbol))
  {
    through_pointer |=
      is_index2t(symbol) && is_pointer_type(to_index2t(symbol).source_value);
    symbol = *symbol->get_sub_expr(0);
  }
  if (!is_symbol2t(symbol))
    return;
  const irep_idt &name = to_symbol2t(symbol).thename;
  if (!through_pointer)
    defs[name]
      .emplace_back(symbol == lhs ? def : deft{{}, {}, def.location})
      .in_own_loop = in_own_loop;
  if (in_loop)
    looped.insert(name);
  if (in_own_loop)
    looped_here.insert(name);
}

const code_assign2t *local_pointer_copy(
  goto_programt::const_targett call,
  goto_programt::const_targett begin,
  const contextt *context)
{
  if (!context || call->is_target() || call == begin)
    return nullptr;
  const auto previous = std::prev(call);
  if (!previous->is_assign())
    return nullptr;
  const auto &copy = to_code_assign2t(previous->code);
  if (
    !is_symbol2t(copy.target) || !is_symbol2t(copy.source) ||
    !is_pointer_type(copy.target->type) ||
    copy.target->type != copy.source->type)
    return nullptr;
  const auto *local = context->find_symbol(to_symbol2t(copy.target).thename);
  const auto *source = context->find_symbol(to_symbol2t(copy.source).thename);
  if (
    !local || local->static_lifetime || local->get_type().cmt_volatile() ||
    !source || source->get_type().cmt_volatile())
    return nullptr;
  return &copy;
}

void derivationst::record(
  const goto_functionst &goto_functions,
  const irep_idt &function,
  goto_programt::const_targett it,
  goto_programt::const_targett begin,
  bool in_loop,
  bool in_own_loop,
  const contextt *context)
{
  const instructiont &instr = *it;
  get_address_taken(instr.code, pointer_address_taken);
  get_address_taken(instr.guard, pointer_address_taken);
  if (instr.is_decl())
  {
    const code_decl2t &decl = to_code_decl2t(instr.code);
    owner.emplace(decl.value, function);
    if (!is_nil_expr(decl.init))
      define(
        symbol2tc(decl.type, decl.value),
        {decl.init, {}, instr.location_number},
        in_loop,
        in_own_loop);
  }
  else if (instr.is_assign())
    define(
      to_code_assign2t(instr.code).target,
      {to_code_assign2t(instr.code).source, {}, instr.location_number},
      in_loop,
      in_own_loop);
  else if (instr.is_return())
    returns[function].push_back(to_code_return2t(instr.code).operand);
  else if (instr.is_function_call())
  {
    const code_function_call2t &call = to_code_function_call2t(instr.code);
    const irep_idt name =
      is_symbol2t(call.function) ? to_symbol2t(call.function).thename : "";
    define(
      call.ret, {expr2tc(), name, instr.location_number}, in_loop, in_own_loop);
    const auto callee = goto_functions.function_map.find(name);
    if (
      callee == goto_functions.function_map.end() ||
      !is_code_type(callee->second.type))
      return;
    const auto &names = to_code_type(callee->second.type).argument_names;
    const auto *copy = local_pointer_copy(it, begin, context);
    for (size_t i = 0; i < std::min(names.size(), call.operands.size()); ++i)
    {
      const expr2tc &arg = call.operands[i];
      auto &def =
        defs[names[i]].emplace_back(arg, irep_idt{}, instr.location_number);
      def.caller = function;
      if (copy && copy->target == arg)
        def.argument_source = &copy->source;
    }
  }
}

derivationst::derivationst(
  const goto_functionst &goto_functions,
  const loop_shapest &shapes,
  std::unordered_set<irep_idt, irep_id_hash> unsettled,
  const contextt *context)
  : unsettled(std::move(unsettled))
{
  forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available)
      continue;
    if (is_code_type(it->second.type))
      for (const irep_idt &arg : to_code_type(it->second.type).argument_names)
        owner.emplace(arg, it->first);
    const bool caller_in_loop = shapes.called_from_loop(it->first);
    const auto &body = it->second.body.instructions;
    for (auto pc = body.begin(); pc != body.end(); ++pc)
    {
      const bool defines_symbol =
        pc->is_assign() ||
        (pc->is_decl() && !is_nil_expr(to_code_decl2t(pc->code).init)) ||
        (pc->is_function_call() &&
         !is_nil_expr(to_code_function_call2t(pc->code).ret));
      const bool own =
        defines_symbol && shapes.in_own_loop(it->first, pc->location_number);
      record(
        goto_functions,
        it->first,
        pc,
        body.begin(),
        caller_in_loop || own,
        own,
        context);
    }
  }
}

bool derivationst::roots(
  const irep_idt &function,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
  const iterationt &iteration,
  const addresslesst &addressless,
  const expr2tc &value,
  rootst &out) const
{
  return query(
    function, address_taken, iteration, addressless, out, [&](queryt &q) {
      return trace(q, value);
    });
}

bool derivationst::keeps_object(
  const irep_idt &function,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
  const addresslesst &addressless,
  const expr2tc &symbol) const
{
  if (
    !is_symbol2t(symbol) || !is_pointer_type(symbol) ||
    !carries_address(symbol->type))
    return false;
  const irep_idt &name = to_symbol2t(symbol).thename;
  const auto own = owner.find(name);
  const auto it = defs.find(name);
  if (
    own == owner.end() || own->second != function ||
    address_taken.contains(name) || it == defs.end())
    return false;
  rootst out;
  return query(
    function, address_taken, iterationt(), addressless, out, [&](queryt &q) {
      return std::all_of(
        it->second.begin(), it->second.end(), [&](const deft &d) {
          return !d.in_own_loop ||
                 (!is_nil_expr(d.value) && offsets(q, d.value, name));
        });
    });
}

bool derivationst::query(
  const irep_idt &function,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
  const iterationt &iteration,
  const addresslesst &addressless,
  rootst &out,
  const std::function<bool(queryt &)> &f) const
{
  std::array<std::unordered_set<irep_idt, irep_id_hash>, 2> visiting;
  std::array<memot, 2> memo;
  unsigned cycles = 0;
  std::size_t budget = 100000;
  queryt q{
    function,
    address_taken,
    iteration,
    addressless,
    out,
    visiting,
    memo,
    cycles,
    budget,
    false};
  return f(q);
}

bool derivationst::offsets(
  queryt &q,
  const expr2tc &value,
  const irep_idt &name) const
{
  if (is_typecast2t(value) && carries_address(value->type))
    return offsets(q, to_typecast2t(value).from, name);
  if (is_symbol2t(value))
    return to_symbol2t(value).thename == name;
  if (is_if2t(value))
    return offsets(q, to_if2t(value).true_value, name) &&
           offsets(q, to_if2t(value).false_value, name);
  if (!is_add2t(value) && !is_sub2t(value))
    return false;
  const expr2tc &a = *value->get_sub_expr(0);
  const expr2tc &b = *value->get_sub_expr(1);
  const auto addressless = [&](const expr2tc &offset) {
    std::unordered_set<irep_idt, irep_id_hash> seen;
    return !may_hold_address(q, offset, seen);
  };
  return (offsets(q, a, name) && addressless(b)) ||
         (is_add2t(value) && offsets(q, b, name) && addressless(a));
}

/// Whether \p e holds no address but those its operands hold.
bool computes_from_operands(const expr2tc &e)
{
  switch (e->expr_id)
  {
  case expr2t::if_id:
  case expr2t::bitand_id:
  case expr2t::bitor_id:
  case expr2t::bitxor_id:
  case expr2t::bitnot_id:
  case expr2t::shl_id:
  case expr2t::ashr_id:
  case expr2t::lshr_id:
    return true;
  default:
    return is_arith_expr(e);
  }
}

/// A trace that left the iteration read the root before the loop, so it needs
/// the root's only assignment, run once: the head holds what that assigns. A
/// global's or a callee's assignment can run again between the read and the
/// loop.
bool derivationst::root(queryt &q, const expr2tc &symbol) const
{
  const irep_idt &name = to_symbol2t(symbol).thename;
  const auto it = defs.find(name);
  const auto own = owner.find(name);
  if (
    q.outside && ((it != defs.end() && it->second.size() > 1) ||
                  own == owner.end() || own->second != q.function))
    return false;
  std::unordered_set<irep_idt, irep_id_hash> seen;
  if (!settled(q, symbol, seen))
    return false;
  q.out.pointers.insert(symbol);
  if (q.outside)
    q.out.read_before.insert(symbol);
  return true;
}

bool derivationst::settled(
  queryt &q,
  const expr2tc &value,
  std::unordered_set<irep_idt, irep_id_hash> &seen) const
{
  if (q.budget == 0)
    return false;
  --q.budget;
  if (is_nil_expr(value) || is_constant_int2t(value))
    return true;
  if (is_bv_type(value->type) && q.addressless(value))
    return true;
  if (!carries_address(value->type))
  {
    std::unordered_set<irep_idt, irep_id_hash> visited;
    return !may_hold_address(q, value, visited);
  }
  if (is_address_of2t(value))
  {
    expr2tc object = to_address_of2t(value).ptr_obj;
    while (is_member2t(object) || is_index2t(object))
      object = *object->get_sub_expr(0);
    return !is_dereference2t(object) ||
           settled(q, to_dereference2t(object).value, seen);
  }
  if (is_sideeffect2t(value))
    return allocates(value) ||
           to_sideeffect2t(value).kind == sideeffect2t::allockind::nondet;
  if (is_symbol2t(value))
  {
    const irep_idt &name = to_symbol2t(value).thename;
    if (name == "NULL")
      return true;
    if (q.address_taken.contains(name))
      return false;
    if (!seen.insert(name).second)
      return true;
    // An assignment a loop makes leaves the variable unconstrained after the
    // step's havoc, unless it only offsets a pointer the havoc keeps in its
    // object.
    const auto own = owner.find(name);
    const bool moves =
      (own == owner.end() ? looped : looped_here).contains(name);
    const bool kept =
      moves && own != owner.end() &&
      keeps_object(own->second, q.address_taken, q.addressless, value);
    if (moves && !kept)
      return false;
    const auto it = defs.find(name);
    return it == defs.end() ||
           std::all_of(
             it->second.begin(), it->second.end(), [&](const deft &d) {
               return (kept && d.in_own_loop) || settled_def(q, d, seen);
             });
  }
  if (is_typecast2t(value))
    return settled(q, to_typecast2t(value).from, seen);
  if (!computes_from_operands(value))
    return false;
  bool all = true;
  value->foreach_operand(
    [&](const expr2tc &op) { all = all && settled(q, op, seen); });
  return all;
}

bool derivationst::settled(
  const irep_idt &function,
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken,
  const addresslesst &addressless,
  const expr2tc &value) const
{
  rootst out;
  std::unordered_set<irep_idt, irep_id_hash> seen;
  return query(
    function, address_taken, iterationt(), addressless, out, [&](queryt &q) {
      return settled(q, value, seen);
    });
}

bool derivationst::settled_def(
  queryt &q,
  const deft &def,
  std::unordered_set<irep_idt, irep_id_hash> &seen) const
{
  if (!is_nil_expr(def.value))
    return settled(q, def.value, seen);
  if (def.callee.empty())
    return false;
  const auto it = returns.find(def.callee);
  if (it == returns.end())
    return !has_prefix(def.callee.as_string(), "c:@F@__ESBMC") &&
           !has_prefix(def.callee.as_string(), "c:@F@__builtin");
  return !seen.insert(def.callee).second ||
         std::all_of(
           it->second.begin(), it->second.end(), [&](const expr2tc &v) {
             return settled(q, v, seen);
           });
}

bool derivationst::trace(queryt &q, const expr2tc &value) const
{
  if (q.budget == 0)
    return false;
  --q.budget;
  if (is_nil_expr(value))
    return true;
  // An array used as a pointer stands for itself.
  if (is_array_type(value->type))
    return trace_address(q, value);
  if (is_constant_int2t(value))
    return true;
  // An integer that holds no address is an offset, whatever its value.
  if (is_bv_type(value->type) && q.addressless(value))
    return true;
  if (!carries_address(value->type))
  {
    // Symex still finds the object of an address an integer truncates.
    std::unordered_set<irep_idt, irep_id_hash> seen;
    return !may_hold_address(q, value, seen);
  }
  if (is_symbol2t(value))
    return trace_symbol(q, value);
  if (is_typecast2t(value))
  {
    const expr2tc &from = to_typecast2t(value).from;
    rootst roots;
    queryt sub = q.sub(roots);
    const bool traced = trace(sub, from);
    roots.unresolved |=
      is_pointer_type(value) && !is_pointer_type(from) && roots.empty() &&
      !(is_constant_int2t(from) && to_constant_int2t(from).value.is_zero());
    q.out.merge(roots);
    return traced;
  }
  if (is_address_of2t(value))
    return trace_address(q, to_address_of2t(value).ptr_obj);
  if (is_sideeffect2t(value))
  {
    // An unconstrained pointer reaches no object symex resolves. An object
    // allocated before the loop is one the step has to havoc.
    if (!allocates(value))
    {
      q.out.unresolved = true;
      return to_sideeffect2t(value).kind == sideeffect2t::allockind::nondet;
    }
    if (q.outside)
      return false;
    q.out.allocated = true;
    return true;
  }
  if (!computes_from_operands(value))
    return false;

  // Only an offset added to one address, or taken from it, keeps to that
  // address's object: the simplifier folds A + (B - A) to B
  // (add2t::do_simplify).
  bool traced = true;
  size_t operand = 0;
  size_t carriers = 0;
  value->foreach_operand([&](const expr2tc &op) {
    rootst roots;
    queryt sub = q.sub(roots);
    traced = traced && trace(sub, op);
    if (!roots.empty())
    {
      ++carriers;
      traced = traced && (is_if2t(value) || is_add2t(value) ||
                          (is_sub2t(value) && operand == 0));
    }
    q.out.merge(roots);
    ++operand;
  });
  return traced && (is_if2t(value) || carriers <= 1);
}

/// Traces the address of \p object, or of part of it.
bool derivationst::trace_address(queryt &q, expr2tc object) const
{
  while (is_member2t(object) || is_index2t(object))
    object = *object->get_sub_expr(0);
  if (is_dereference2t(object))
    return trace(q, to_dereference2t(object).value);
  if (is_symbol2t(object) && check_var_name(object))
  {
    q.out.objects.insert(object);
    return true;
  }
  // A string literal or NULL: nothing the loop may write.
  return is_constant_string2t(object) || is_null_object2t(object);
}

bool derivationst::trace_symbol(queryt &q, const expr2tc &symbol) const
{
  const irep_idt &name = to_symbol2t(symbol).thename;
  if (name == "NULL")
    return true;
  if (q.address_taken.contains(name))
    return false;

  const auto own = owner.find(name);
  const bool global = own == owner.end();
  const bool here = !global && own->second == q.function;
  const bool moves = (global ? looped : looped_here).contains(name);
  if (global || here)
  {
    // check_var_name also rejects goto_convert's temporaries, which are
    // assigned like any other local but are often dead at the loop head.
    const bool named = check_var_name(symbol);
    if (!named && !name.as_string().contains("::$tmp::"))
      return false;
    // An integer is no address of its own: what it was computed from is.
    if (!moves && is_pointer_type(symbol))
      return named && root(q, symbol);
    // Before the loop it holds none of what the body assigns.
    if (global || (moves && q.outside))
      return false;
    if (moves && !q.iteration.reassigned.contains(name))
      return named &&
             keeps_object(q.function, q.address_taken, q.addressless, symbol) &&
             root(q, symbol);
  }
  // The step havocs a callee's local at its loop's head, which the
  // assignments below do not show, unless nothing reads that havoc.
  else if (moves && unsettled.contains(name))
    return false;

  // What every assignment to it computes; for one the body reassigns, every
  // assignment in the body, and for one of the loop's function that no loop
  // assigns, what the function computed before the loop. A local never
  // assigned holds no address symex resolves.
  const bool in_body = here && moves;
  const auto it = defs.find(name);
  return it == defs.end() ||
         trace_once(q, name, here && !moves, [&](queryt &sub) {
           return std::all_of(
             it->second.begin(), it->second.end(), [&](const deft &d) {
               return (in_body && !q.iteration.contains(d.location)) ||
                      trace_def(sub, d);
             });
         });
}

bool derivationst::trace_once(
  queryt &q,
  const irep_idt &name,
  bool leaves,
  const std::function<bool(queryt &)> &trace) const
{
  const bool outside = q.outside || leaves;
  memot &memo = q.memo[outside];
  if (const auto m = memo.find(name); m != memo.end())
  {
    q.out.merge(m->second.roots);
    return m->second.traced;
  }
  if (!q.visiting[outside].insert(name).second)
  {
    ++q.cycles;
    return true;
  }
  const unsigned cycles = q.cycles;
  rootst roots;
  queryt sub = q.sub(roots, leaves);
  const bool traced = trace(sub);
  q.visiting[outside].erase(name);
  if (q.cycles == cycles)
    memo.emplace(name, tracedt{roots, traced});
  q.out.merge(roots);
  return traced;
}

bool derivationst::may_hold_address(
  const queryt &q,
  const expr2tc &value,
  std::unordered_set<irep_idt, irep_id_hash> &seen) const
{
  if (q.budget == 0)
    return true;
  --q.budget;
  if (is_nil_expr(value) || is_constant_int2t(value))
    return false;
  if (is_bv_type(value->type) && q.addressless(value))
    return false;
  if (
    (is_pointer_type(value->type) &&
     !is_code_type(to_pointer_type(value->type).subtype)) ||
    is_array_type(value->type) || is_address_of2t(value) ||
    is_dereference2t(value))
    return true;
  // A bool is 0 or 1, never an address.
  if (is_bool_type(value->type))
    return false;
  if (is_sideeffect2t(value))
    return to_sideeffect2t(value).kind != sideeffect2t::allockind::nondet;
  const auto holds = [&](const deft &d) {
    if (!is_nil_expr(d.value))
      return may_hold_address(q, d.value, seen);
    if (d.callee.empty())
      return true;
    const auto it = returns.find(d.callee);
    if (it == returns.end())
      return has_prefix(d.callee.as_string(), "c:@F@__ESBMC") ||
             has_prefix(d.callee.as_string(), "c:@F@__builtin");
    if (!seen.insert(d.callee).second)
      return false;
    return std::any_of(
      it->second.begin(), it->second.end(), [&](const expr2tc &v) {
        return may_hold_address(q, v, seen);
      });
  };
  if (is_symbol2t(value))
  {
    const irep_idt &name = to_symbol2t(value).thename;
    if (q.address_taken.contains(name))
      return true;
    if (!seen.insert(name).second)
      return false;
    const auto it = defs.find(name);
    return it != defs.end() &&
           std::any_of(it->second.begin(), it->second.end(), holds);
  }
  bool holds_one = false;
  value->foreach_operand([&](const expr2tc &op) {
    holds_one = holds_one || may_hold_address(q, op, seen);
  });
  return holds_one;
}

bool derivationst::trace_def(queryt &q, const deft &def) const
{
  // A parameter read in an iteration holds what a call of that iteration
  // passed.
  if (
    q.iteration.closed && !q.outside && def.caller == q.function &&
    !q.iteration.contains(def.location))
    return true;
  if (!is_nil_expr(def.value))
    return trace(q, def.value);
  if (def.callee.empty())
    return false;
  // A function without a body returns a nondet value, unless symex runs it.
  const auto it = returns.find(def.callee);
  if (it == returns.end())
  {
    q.out.unresolved = true;
    return !has_prefix(def.callee.as_string(), "c:@F@__ESBMC") &&
           !has_prefix(def.callee.as_string(), "c:@F@__builtin");
  }
  return trace_once(q, def.callee, false, [&](queryt &sub) {
    return std::all_of(
      it->second.begin(), it->second.end(), [&](const expr2tc &value) {
        return trace(sub, value);
      });
  });
}

/// What the storage \p lvalue designates may hold. A pointee `*p` has no node
/// of its own: it holds what the objects p points to hold.
targetst
held_by(andersent &points_to, const loopst &loop, const expr2tc &lvalue)
{
  if (!is_dereference2t(lvalue))
    return targets_of(points_to, loop, lvalue);

  value_setst::valuest objects;
  points_to.get_values(
    loop.get_original_loop_head(), to_dereference2t(lvalue).value, objects);
  targetst held;
  for (const expr2tc &v : objects)
  {
    const expr2tc object =
      is_object_descriptor2t(v) ? to_object_descriptor2t(v).object : expr2tc();
    if (is_nil_expr(object))
      held.anything = true;
    else if (!andersent::is_nondet_object(object))
    {
      const targetst t = targets_of(points_to, loop, object);
      held.named.insert(t.named.begin(), t.named.end());
      held.heap |= t.heap;
      held.anything |= t.anything;
      held.nondet |= t.nondet;
    }
  }
  return held;
}

/// Whether the variable or load \p value holds no address in any run: the
/// points-to sets give it none but the object an unconstrained pointer
/// reaches, whose address symex never resolves. An empty set counts, so this
/// relies on Andersen seeing every way symex writes memory.
bool holds_no_address(
  andersent &points_to,
  const loopst &loop,
  const expr2tc &value)
{
  if (!is_symbol2t(value) && !is_dereference2t(value))
    return false;
  const targetst t = held_by(points_to, loop, value);
  return t.named.empty() && !t.heap && !t.anything;
}

/// A loop's body in program order, and the position of each instruction.
struct loop_bodyt
{
  std::vector<goto_programt::const_targett> body;
  std::unordered_map<const instructiont *, size_t> index;

  explicit loop_bodyt(const loopst &loop)
  {
    for (goto_programt::const_targett it = loop.get_original_loop_head();; ++it)
    {
      index.emplace(&*it, body.size());
      body.push_back(it);
      if (it == loop.get_original_loop_exit())
        break;
    }
  }

  /// Where in the body \p target lands, if past the head.
  std::optional<size_t> inner(goto_programt::const_targett target) const
  {
    const auto f = index.find(&*target);
    if (f == index.end() || f->second == 0)
      return std::nullopt;
    return f->second;
  }
};

/// Adds to \p entries where jumps from outside enter the body. Returns false
/// on a conditional one, which the step does not havoc.
bool entered_from_outside(
  const goto_functiont &function,
  const loop_bodyt &loop,
  std::vector<size_t> &entries)
{
  for (const auto &instr : function.body.instructions)
  {
    if (loop.index.contains(&instr))
      continue;
    for (const auto &t : instr.targets)
      if (const auto f = loop.inner(t))
      {
        if (!is_true(instr.guard))
          return false;
        entries.push_back(*f);
      }
  }
  return true;
}

/// Adds to \p excluded what a loop nested in the body assigns: it havocs that
/// at its own head, unless check_var_name keeps it out of every havoc.
void exclude_nested_loops(
  const loop_bodyt &loop,
  const std::vector<irep_idt> &assigned,
  std::unordered_set<irep_idt, irep_id_hash> &excluded)
{
  for (size_t i = 0; i < loop.body.size(); ++i)
    for (const auto &t : loop.body[i]->targets)
      if (const auto f = loop.inner(t); f && *f <= i)
        for (size_t j = *f; j <= i; ++j)
          if (
            !assigned[j].empty() &&
            check_var_name(symbol2tc(get_empty_type(), assigned[j])))
            excluded.insert(assigned[j]);
}

/// The body positions control may reach next from position \p i.
std::vector<size_t> successors(const loop_bodyt &loop, size_t i)
{
  std::vector<size_t> next;
  const instructiont &instr = *loop.body[i];
  for (const auto &t : instr.targets)
    if (const auto f = loop.inner(t))
      next.push_back(*f);
  if (!(instr.is_goto() && is_true(instr.guard)) && i + 1 < loop.body.size())
    next.push_back(i + 1);
  return next;
}

/// Lowers \p in to its meet with \p out; returns whether it changed.
bool meet(std::vector<bool> &in, const std::vector<bool> &out)
{
  bool changed = false;
  for (size_t v = 0; v < out.size(); ++v)
    if (in[v] && !out[v])
    {
      in[v] = false;
      changed = true;
    }
  return changed;
}

/// For each body position, which of \p vars are assigned on every path to it
/// since an entry. The back edge to the head and every edge out of the loop
/// end the iteration.
std::vector<std::vector<bool>> must_assigned(
  const loop_bodyt &loop,
  const std::vector<irep_idt> &assigned,
  const std::unordered_map<irep_idt, size_t, irep_id_hash> &vars,
  std::vector<size_t> work)
{
  std::vector<std::vector<bool>> in(
    loop.body.size(), std::vector<bool>(vars.size(), true));
  for (size_t entry : work)
    in[entry].assign(vars.size(), false);
  while (!work.empty())
  {
    const size_t i = work.back();
    work.pop_back();
    std::vector<bool> out = in[i];
    if (!assigned[i].empty())
      out[vars.at(assigned[i])] = true;
    for (size_t n : successors(loop, i))
      if (meet(in[n], out))
        work.push_back(n);
  }
  return in;
}

/// Adds to \p excluded those of \p vars that code outside the loop may read on
/// a path from an exit before assigning them whole.
void exclude_read_after_exit(
  const goto_programt &program,
  const loop_bodyt &loop,
  const std::unordered_map<irep_idt, size_t, irep_id_hash> &vars,
  std::unordered_set<irep_idt, irep_id_hash> &excluded)
{
  std::unordered_map<const instructiont *, std::vector<bool>> assigned_since;
  for (const auto &it : loop.body)
    assigned_since.emplace(&*it, std::vector<bool>(vars.size(), false));
  std::vector<goto_programt::const_targett> work = loop.body;
  while (!work.empty())
  {
    const goto_programt::const_targett it = work.back();
    work.pop_back();
    std::vector<bool> out = assigned_since.at(&*it);
    if (!loop.index.contains(&*it))
    {
      std::vector<irep_idt> reads;
      irep_idt assigned;
      reads_and_assigns(*it, reads, assigned);
      for (const irep_idt &name : reads)
        if (const auto v = vars.find(name); v != vars.end() && !out[v->second])
          excluded.insert(name);
      if (const auto v = vars.find(assigned); v != vars.end())
        out[v->second] = true;
    }
    for (const auto &next : successors_of(program, it))
      if (
        meet(
          assigned_since
            .try_emplace(&*next, std::vector<bool>(vars.size(), true))
            .first->second,
          out))
        work.push_back(next);
  }
}

/// See iterationt. Call it before any loop of \p function is transformed.
iterationt iteration_of(const goto_functiont &function, const loopst &loop)
{
  iterationt iteration;
  iteration.head = loop.get_original_loop_head()->location_number;
  iteration.back = loop.get_original_loop_exit()->location_number;
  const loop_bodyt body(loop);

  // A jump into the body starts an iteration too; a conditional one disables
  // the inductive step (see collect_entry_jumps). Nothing that may be read past
  // an exit with the value it left with may be counted: the step can leave the
  // loop right after the havoc.
  std::vector<size_t> entries{0};
  if (!entered_from_outside(function, body, entries))
    return iteration;
  iteration.closed = entries.size() == 1;

  const size_t size = body.body.size();
  std::vector<std::vector<irep_idt>> reads(size);
  std::vector<irep_idt> assigned(size);
  std::unordered_map<irep_idt, size_t, irep_id_hash> vars;
  for (size_t i = 0; i < size; ++i)
  {
    reads_and_assigns(*body.body[i], reads[i], assigned[i]);
    if (!assigned[i].empty())
      vars.emplace(assigned[i], vars.size());
  }
  std::unordered_set<irep_idt, irep_id_hash> excluded;
  exclude_nested_loops(body, assigned, excluded);
  exclude_read_after_exit(function.body, body, vars, excluded);
  const auto in = must_assigned(body, assigned, vars, entries);

  for (const auto &var : vars)
    if (!excluded.contains(var.first))
      iteration.reassigned.insert(var.first);
  for (size_t i = 0; i < size; ++i)
    for (const irep_idt &name : reads[i])
      if (const auto v = vars.find(name); v != vars.end() && !in[i][v->second])
        iteration.reassigned.erase(name);
  return iteration;
}

/// A loop, and what its pointer writes are resolved with.
struct loop_writest
{
  loopst &loop;
  const irep_idt &function;
  const goto_programt &body;
  andersent &points_to;
  const derivationst &derivations;
  const write_footprintt &footprint;
  /// Whether symex drops a write through a pointer it cannot resolve, which a
  /// trace to an allocation or to an unresolved value relies on.
  bool drops_unresolved;
  /// Whether a trace to roots symex resolves covers a write. With pointer
  /// checks on it does not once a loop may free: the step keeps no record of
  /// what earlier iterations freed, and would find the pointer valid.
  bool derives;
  const std::unordered_set<irep_idt, irep_id_hash> &address_taken;
  const iterationt &iteration;
  /// Whether an uncovered write here disables the inductive step.
  bool decides;

  derivationst::addresslesst addressless() const
  {
    return [this](const expr2tc &value) {
      return holds_no_address(points_to, loop, value);
    };
  }
};

/// Whether \p name may be dead at the loop head: a DEAD of it reaches the head
/// on a path that does not declare it again.
bool dead_at_head(const loop_writest &w, const irep_idt &name)
{
  using targett = goto_programt::const_targett;
  std::unordered_map<const instructiont *, std::vector<targett>> preds;
  for (targett it = w.body.instructions.begin();
       it != w.body.instructions.end();
       ++it)
  {
    goto_programt::const_targetst successors;
    w.body.get_successors(it, successors);
    for (const targett &s : successors)
      preds[&*s].push_back(it);
  }
  const targett head = w.loop.get_original_loop_head();
  std::vector<targett> work{head};
  std::unordered_set<const instructiont *> seen{&*head};
  while (!work.empty())
  {
    const targett t = work.back();
    work.pop_back();
    for (const targett &p : preds[&*t])
    {
      if (!seen.insert(&*p).second)
        continue;
      if (p->type == DEAD && to_code_dead2t(p->code).value == name)
        return true;
      if (!p->is_decl() || to_code_decl2t(p->code).value != name)
        work.push_back(p);
    }
  }
  return false;
}

/// Whether symex resolves the objects \p ptr may point to at the loop head,
/// without which it drops a write through it.
bool settled_at_head(const loop_writest &w, const expr2tc &ptr)
{
  return w.derivations.settled(
    w.function, w.address_taken, w.addressless(), ptr);
}

/// What the inductive step havocs to cover a loop's writes through pointers.
struct covert
{
  /// Named objects, havoced by name.
  loopst::loop_varst objects;
  /// Pointers whose objects are havoced whole.
  loopst::loop_varst through;
  /// Whether a write may also reach any variable whose address is taken.
  bool anything = false;
  /// Named objects written through a pointer that is loaded from memory.
  loopst::loop_varst loaded;
  /// Whether every write derives from what symex resolves at the loop head.
  bool derived = true;
};

/// Adds to \p cover what a write through \p ptr may reach: the named objects
/// the points-to sets give it or, failing those, what it derives from.
bool cover_write(const loop_writest &w, const expr2tc &ptr, covert &cover)
{
  const targetst t = targets_of(w.points_to, w.loop, ptr);
  rootst roots;
  const char *underived = "";
  if (!w.derives)
    underived = "a loop may free memory, and pointer checks are on";
  else if (!w.derivations.roots(
             w.function,
             w.address_taken,
             w.iteration,
             w.addressless(),
             ptr,
             roots))
    underived = "no root at the head";
  else if (
    std::any_of(
      roots.read_before.begin(),
      roots.read_before.end(),
      [&w](const expr2tc &root) {
        return dead_at_head(w, to_symbol2t(root).thename);
      }))
    underived = "a root is dead at the head";
  else if (!w.drops_unresolved && (roots.allocated || roots.unresolved))
    underived = roots.allocated
                  ? "it may reach an object the iteration allocates, and "
                    "pointer or leak checks are on"
                  : "it may reach an object symex cannot resolve, and pointer "
                    "or leak checks are on";
  const bool derived = !*underived;
  cover.derived &= derived;
  // An unconstrained pointer writes no named object: symex sends such a write
  // to an invalid object. An empty set is different — no constraint reached
  // the pointer, so the analysis knows nothing about it.
  const bool named = !t.heap && !t.anything && (!t.named.empty() || t.nondet);
  if (!named && !derived)
  {
    if (messaget::state.target("k-induction", VerbosityLevel::Debug))
      log_debug(
        "k-induction",
        "cannot name what {} may point to at {}: {}{}; underived: {}",
        ptr->pretty(0),
        w.loop.get_original_loop_head()->location.as_string(),
        t.anything ? "anything"
        : t.heap   ? "heap"
                   : "nothing",
        w.decides ? "" : " (does not decide the step)",
        underived);
    return false;
  }

  cover.objects.insert(t.named.begin(), t.named.end());
  if (named)
  {
    if (!derived)
      cover.loaded.insert(t.named.begin(), t.named.end());
    return true;
  }
  cover.anything |= t.anything;
  cover.objects.insert(roots.objects.begin(), roots.objects.end());
  cover.through.insert(roots.pointers.begin(), roots.pointers.end());
  return true;
}

/// The step leaves a pointer loaded from an object it havocs whole unresolved
/// and drops a write through it, so no such object may hold an address the
/// loop writes through a loaded pointer.
bool havocs_stored_pointer(const loop_writest &w, const covert &cover)
{
  return std::any_of(
    cover.through.begin(), cover.through.end(), [&](const expr2tc &ptr) {
      const targetst held =
        held_by(w.points_to, w.loop, dereference2tc(get_empty_type(), ptr));
      return std::any_of(
        held.named.begin(), held.named.end(), [&](const expr2tc &object) {
          return cover.loaded.contains(object);
        });
    });
}

/// A write through one pointee may move another's pointer (`*pp = r` moves
/// p): the named pointers the loop's pointees may move. One reaching anything
/// can only move a pointer whose address is taken somewhere, which \p cover
/// records.
loopst::loop_varst clobbered_by_pointees(const loop_writest &w, covert &cover)
{
  loopst::loop_varst clobbered;
  for (const expr2tc &pointee : w.loop.get_written_pointees())
  {
    const targetst t =
      targets_of(w.points_to, w.loop, to_dereference2t(pointee).value);
    clobbered.insert(t.named.begin(), t.named.end());
    cover.anything |= t.anything;
  }
  return clobbered;
}

/// With \p derived, every pointer the loop writes through derives from one that
/// symex resolves at the head, and leaves its object only where the havoc moves
/// it out of bounds: marks the writes as free to stay unresolved.
void mark_writes_in_loop(const loop_writest &w, bool derived)
{
  const auto head = w.loop.get_original_loop_head();
  const auto back_edge = w.loop.get_original_loop_exit();
  const auto members = loop_members(w.body, head, back_edge);
  for (auto it = head; it != back_edge; ++it)
    if (derived && it->is_assign() && members.contains(&*it))
      it->may_stay_unresolved = true;
}

/// The inductive step havocs only its loop's modified variables, so storage
/// the loop writes through a pointer would keep its pre-loop value and the
/// step would prove too much (#5224). Add that storage to the modified
/// variables: `*p` itself for a write inside `*p` while no loop moves `p`,
/// otherwise the named objects the whole-program points-to sets resolve the
/// written pointer to. Failing those, the pointer is traced to loop-head
/// pointers, added to \p through, whose objects are to be havoced whole.
/// Returns false, and the caller disables the inductive step, when nothing
/// covers a write.
bool havoc_written_objects(const loop_writest &w, loopst::loop_varst &through)
{
  loopst &loop = w.loop;
  if (loop.unnamed_pointer_write())
    return false;

  covert cover;
  for (const expr2tc &ptr : loop.get_written_pointers())
    if (!cover_write(w, ptr, cover))
      return false;

  const loopst::loop_varst clobbered = clobbered_by_pointees(w, cover);

  // check_var_name also filters the modified set, so a pointer it rejects may
  // be reassigned unseen. A pointer another loop assigns is havoced there,
  // and a havoc through it here would reach nothing.
  std::vector<expr2tc> pointees(
    loop.get_written_pointees().begin(), loop.get_written_pointees().end());
  const auto moves = [&](const expr2tc &pointee) {
    const expr2tc &ptr = to_dereference2t(pointee).value;
    const irep_idt &name = to_symbol2t(ptr).thename;
    return !check_var_name(ptr) || names(loop.get_modified_loop_vars(), name) ||
           w.derivations.assigned_in_loop(name) || names(cover.objects, name) ||
           names(clobbered, name) ||
           (cover.anything && w.address_taken.contains(name)) ||
           !settled_at_head(w, ptr);
  };
  for (auto it = std::find_if(pointees.begin(), pointees.end(), moves);
       it != pointees.end();
       it = std::find_if(pointees.begin(), pointees.end(), moves))
  {
    if (!cover_write(w, to_dereference2t(*it).value, cover))
      return false;
    pointees.erase(it);
  }

  if (havocs_stored_pointer(w, cover))
    return false;

  for (const expr2tc &obj : cover.objects)
    loop.add_modified_var_to_loop(obj);
  for (const expr2tc &pointee : pointees)
    loop.add_modified_var_to_loop(pointee);
  through = std::move(cover.through);
  mark_writes_in_loop(w, cover.derived);
  return true;
}

/// \p ptr at any offset into the object it points to.
expr2tc at_any_offset(const expr2tc &ptr)
{
  const type2tc bytes = pointer_type2tc(get_uint8_type());
  return add2tc(
    bytes, typecast2tc(bytes, ptr), gen_nondet(signed_size_type2()));
}

/// A value of \p type with the provenance \p t allows: an address into one of
/// its named objects at any offset, NULL, or, when the pointer may be
/// unconstrained, anything. The offset is unbounded, so an integer keeps its
/// full range.
expr2tc pinned_value(const type2tc &type, const targetst &t)
{
  const type2tc bytes = pointer_type2tc(get_uint8_type());
  std::vector<expr2tc> named(t.named.begin(), t.named.end());
  std::sort(named.begin(), named.end(), [](const expr2tc &a, const expr2tc &b) {
    return a->pretty() < b->pretty();
  });
  expr2tc value = t.nondet ? gen_nondet(bytes) : gen_zero(bytes);
  for (const expr2tc &obj : named)
    value = if2tc(
      bytes,
      gen_nondet(get_bool_type()),
      at_any_offset(address_of2tc(obj->type, obj)),
      value);
  return typecast2tc(type, value);
}

/// Whether storage of \p type, which carries_address rejects, has room for the
/// bytes of a pointer: a program may keep one in a double or a char array.
bool fits_address(const type2tc &type)
{
  if (is_array_type(type))
  {
    const array_type2t &array = to_array_type(type);
    return array.size_is_infinite || !is_constant_int2t(array.array_size) ||
           type->get_width() >= config.ansi_c.pointer_width();
  }
  return is_fractional_type(type) &&
         type->get_width() >= config.ansi_c.pointer_width();
}

/// Adds to \p pins an assignment of a \p t value to each address \p lvalue
/// stores. Returns false when one sits in an array element or a union member,
/// which no single assignment reaches, or in storage of another type.
bool pin(const expr2tc &lvalue, const targetst &t, pinst &pins)
{
  const type2tc &type = lvalue->type;
  if (is_struct_type(type))
  {
    const struct_type2t &s = to_struct_type(type);
    for (size_t i = 0; i < s.members.size(); ++i)
      if (!pin(member2tc(s.members[i], lvalue, s.member_names[i]), t, pins))
        return false;
    return true;
  }
  if (!carries_address(type))
    return !fits_address(type);
  if (!is_pointer_type(type) && !is_bv_type(type))
    return false;
  pins.emplace_back(lvalue, pinned_value(type, t));
  return true;
}

/// Symex resolves a dereference of a havoced, hence nondet, pointer to an
/// invalid object, so a write through it would be dropped and the inductive
/// step would prove too much. Pin each havoced value that may hold a named
/// address back to the objects the points-to sets give it. One that may also
/// hold a heap or unknown address needs no pin: by inclusion it never reaches
/// a pointer the loop writes through, or havoc_written_objects would have
/// refused that pointer. A local of a function the loop calls needs none
/// either: every call declares it afresh, so the step never reads its havoced
/// value. Returns false when a value cannot be pinned.
bool pin_havoced_pointers(
  const loop_writest &w,
  pinst &pins,
  bool keep_pinned = false)
{
  const pinst earlier = pins;
  for (const expr2tc &var : ordered(w.loop.get_modified_loop_vars()))
  {
    if (
      is_symbol2t(var) &&
      w.derivations.local_elsewhere(to_symbol2t(var).thename, w.function))
      continue;
    if (
      keep_pinned &&
      std::any_of(earlier.begin(), earlier.end(), [&](const auto &p) {
        return p.first == var;
      }))
      continue;
    const targetst t = held_by(w.points_to, w.loop, var);
    if (t.named.empty() || t.heap || t.anything)
      continue;
    if (!pin(var, t, pins))
      return false;
  }
  return true;
}

/// Whether some reachable function runs code that \p does at an instruction
/// that may run inside a loop, its own or a caller's.
bool loop_may(
  const goto_functionst &goto_functions,
  const loop_shapest &shapes,
  const std::unordered_set<irep_idt, irep_id_hash> &reachable,
  const std::function<bool(const expr2tc &)> &does)
{
  forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available || !reachable.contains(it->first))
      continue;
    for (const auto &instr : it->second.body.instructions)
      if (does(instr.code) && shapes.in_loop(it->first, instr.location_number))
        return true;
  }
  return false;
}

/// Adds to \p taken the variables whose storage \p obj, the operand of an
/// address-of, may lie in. A dereference reads its pointer, so `&p->f` takes
/// no address of `p` (#9788); an address-of inside it is found by the caller.
void addressed_symbols(
  const expr2tc &obj,
  std::unordered_set<irep_idt, irep_id_hash> &taken)
{
  if (is_member2t(obj))
    addressed_symbols(to_member2t(obj).source_value, taken);
  else if (is_index2t(obj))
    addressed_symbols(to_index2t(obj).source_value, taken);
  else if (!is_dereference2t(obj))
    for_each_subexpr(obj, [&taken](const expr2tc &o) {
      if (is_symbol2t(o))
        taken.insert(to_symbol2t(o).thename);
    });
}

/// The variables whose address the program takes anywhere.
std::unordered_set<irep_idt, irep_id_hash>
address_taken_symbols(const goto_functionst &goto_functions)
{
  std::unordered_set<irep_idt, irep_id_hash> taken;
  forall_goto_functions (it, goto_functions)
    for (const auto &instr : it->second.body.instructions)
      for (const expr2tc &e : {instr.code, instr.guard})
        for_each_subexpr(e, [&taken](const expr2tc &sub) {
          if (is_address_of2t(sub))
            addressed_symbols(to_address_of2t(sub).ptr_obj, taken);
        });
  return taken;
}

/// True iff the program contains a reachable call to __VERIFIER_nondet_memory
/// in user (non-hidden) code. That intrinsic havocs a caller object with fresh
/// nondeterminism through a pointer (`*(p + i) = nondet_uchar()` over memory
/// with no nameable symbol) — the opaque "havoc_memory" analogue of the
/// per-element user nondet-array builder loops the SV-COMP "havoc_object" shape
/// uses. The inductive step cannot generalise such an input, so a reachable
/// call makes it unsound: it proves unsafe programs SAFE (the
/// SoftwareSystems-Intel-TDX-Module-ReachSafety `*_havoc_memory` tasks). The
/// model body is linked into *every* program, so gate on an actual call, not
/// on its always-present loop. See #5593 (recurrence of #5224 / #5230).
bool calls_nondet_memory(const goto_functionst &goto_functions)
{
  forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available || it->second.body.hide)
      continue;
    for (const auto &instr : it->second.body.instructions)
    {
      if (!instr.is_function_call())
        continue;
      const code_function_call2t &call = to_code_function_call2t(instr.code);
      if (
        is_symbol2t(call.function) &&
        to_symbol2t(call.function).thename == "c:@F@__VERIFIER_nondet_memory")
        return true;
    }
  }
  return false;
}
} // namespace

/// Havocs what the loop of \p w writes and transforms it for the inductive
/// step. Returns false when a write through a pointer stays uncovered.
/// The storage a list-model loop writes through list pointers: for each list
/// pointer, its scalar fields and the pointer fields it writes elements
/// through. Keyed by the pointer as an expression of the scope it is read in.
struct list_writest
{
  /// `p->g` for each scalar field written.
  std::set<expr2tc> scalars;
  /// `p->f` for each pointer field whose pointee's elements are written.
  std::set<expr2tc> elements;
  /// For each local pointer declared in the range and set only from calls
  /// that return an address inside `p->f`'s pointee, those fields `p->f`.
  std::map<irep_idt, std::set<expr2tc>> into;
  /// Locals assigned in the range by anything else.
  std::set<irep_idt> poisoned;
  /// Locals declared in the range.
  std::set<irep_idt> declared;
  /// Locals written through in the range, to be resolved with `into`.
  std::set<irep_idt> written_through;
  /// Every local some range here resolved a write through, whose address
  /// must never be taken.
  std::set<irep_idt> through_locals;
  /// The fields `p->f` this function returns an address inside, when every
  /// return does; empty otherwise.
  std::set<expr2tc> returns_into;
  bool returns_other = false;
};

/// `p` for `p->f`.
const expr2tc &list_pointer(const expr2tc &field)
{
  return to_dereference2t(to_member2t(field).source_value).value;
}

/// The names a function declares or takes as parameters: storage of its own
/// frame, which no other function writes unless its address is taken.
std::set<irep_idt> frame_names(const goto_functiont &fn)
{
  std::set<irep_idt> names;
  if (!is_nil_type(fn.type) && is_code_type(fn.type))
    for (const irep_idt &n : to_code_type(fn.type).argument_names)
      names.insert(n);
  for (const auto &i : fn.body.instructions)
    if (i.is_decl())
      names.insert(to_code_decl2t(i.code).value);
  return names;
}

/// `p` for `p->f` with \p p a symbol and `f` a field of `*p`.
expr2tc field_base(const expr2tc &e, irep_idt &field)
{
  if (!is_member2t(e))
    return expr2tc();
  const member2t &m = to_member2t(e);
  if (!is_dereference2t(m.source_value))
    return expr2tc();
  const expr2tc &ptr = to_dereference2t(m.source_value).value;
  if (!is_symbol2t(ptr))
    return expr2tc();
  field = m.member;
  return ptr;
}

/// The pointer an element write goes through: `p->f` for a write to
/// `p->f[e]...` or `*(p->f + e)...`. Nil for anything else.
expr2tc element_base(expr2tc lhs)
{
  while (
    is_member2t(lhs) ||
    (is_index2t(lhs) && !is_pointer_type(to_index2t(lhs).source_value->type)))
    lhs = is_member2t(lhs) ? to_member2t(lhs).source_value
                           : to_index2t(lhs).source_value;
  expr2tc ptr;
  if (is_index2t(lhs))
    ptr = to_index2t(lhs).source_value;
  else if (is_dereference2t(lhs))
  {
    ptr = to_dereference2t(lhs).value;
    while (is_add2t(ptr) || is_typecast2t(ptr))
      ptr = is_add2t(ptr) ? (is_pointer_type(to_add2t(ptr).side_1->type)
                               ? to_add2t(ptr).side_1
                               : to_add2t(ptr).side_2)
                          : to_typecast2t(ptr).from;
  }
  else
    return expr2tc();
  irep_idt field;
  if (is_nil_expr(field_base(ptr, field)) || !is_pointer_type(ptr->type))
    return expr2tc();
  return ptr;
}

/// The local `t` a write to `t->g`, `*t` or `t[e]` goes through.
expr2tc written_through_local(expr2tc lhs)
{
  while (
    is_member2t(lhs) ||
    (is_index2t(lhs) && !is_pointer_type(to_index2t(lhs).source_value->type)))
    lhs = is_member2t(lhs) ? to_member2t(lhs).source_value
                           : to_index2t(lhs).source_value;
  expr2tc ptr;
  if (is_index2t(lhs))
    ptr = to_index2t(lhs).source_value;
  else if (is_dereference2t(lhs))
    ptr = to_dereference2t(lhs).value;
  else
    return expr2tc();
  while (is_add2t(ptr) || is_typecast2t(ptr))
    ptr = is_add2t(ptr) ? (is_pointer_type(to_add2t(ptr).side_1->type)
                             ? to_add2t(ptr).side_1
                             : to_add2t(ptr).side_2)
                        : to_typecast2t(ptr).from;
  return is_symbol2t(ptr) ? ptr : expr2tc();
}

/// Notes a write through a local `t`, resolved at the end of the range.
bool record_write_into(const expr2tc &lhs, list_writest &out)
{
  const expr2tc t = written_through_local(lhs);
  if (is_nil_expr(t))
    return false;
  out.written_through.insert(to_symbol2t(t).thename);
  return true;
}

/// Turns each write through a local into element writes through the fields
/// `p->f` it points inside. The local must be declared in the range and set
/// there only by calls returning an address inside those pointees.
bool resolve_writes_into(list_writest &out)
{
  const auto resolves = [&out](const irep_idt &t) {
    return out.into.contains(t) && !out.poisoned.contains(t) &&
           out.declared.contains(t);
  };
  // A field write `t->g` through such a local writes inside the pointee too.
  for (auto it = out.scalars.begin(); it != out.scalars.end();)
  {
    const irep_idt &t = to_symbol2t(list_pointer(*it)).thename;
    if (!resolves(t))
    {
      ++it;
      continue;
    }
    out.written_through.insert(t);
    it = out.scalars.erase(it);
  }
  for (const irep_idt &t : out.written_through)
  {
    auto it = out.into.find(t);
    if (
      it == out.into.end() || out.poisoned.contains(t) ||
      !out.declared.contains(t))
      return false;
    out.elements.insert(it->second.begin(), it->second.end());
    out.through_locals.insert(t);
  }
  return true;
}

/// Records the write to \p lhs in \p out. False when it is not a write to a
/// named variable, a scalar field `p->g`, or an element through a pointer
/// field `p->f[e]`, with `p` a symbol.
bool record_list_write(const expr2tc &lhs, list_writest &out)
{
  // A named write is the modified-variable havoc's, as for any loop.
  if (is_nil_expr(lhs) || is_symbol2t(lhs))
    return true;
  irep_idt field;
  const expr2tc base = field_base(lhs, field);
  if (!is_nil_expr(base))
  {
    // A pointer field written would move what an element write goes through.
    if (
      is_pointer_type(lhs->type) || is_struct_type(lhs->type) ||
      is_union_type(lhs->type) || is_array_type(lhs->type))
      return false;
    out.scalars.insert(lhs);
    return true;
  }
  const expr2tc through = element_base(lhs);
  if (is_nil_expr(through))
    return record_write_into(lhs, out);
  out.elements.insert(through);
  return true;
}

/// \p e with the symbols \p by maps replaced.
expr2tc rebind(const expr2tc &e, const std::map<irep_idt, expr2tc> &by)
{
  if (is_symbol2t(e))
  {
    auto it = by.find(to_symbol2t(e).thename);
    return it == by.end() ? e : it->second;
  }
  expr2tc copy = e;
  copy->Foreach_operand([&](expr2tc &op) {
    if (!is_nil_expr(op))
      op = rebind(op, by);
  });
  return copy;
}

bool list_writes_of_range(
  const goto_functionst &goto_functions,
  goto_programt::const_targett begin,
  goto_programt::const_targett end,
  std::vector<irep_idt> &in_progress,
  list_writest &out);

/// Restates a callee's list writes \p from in the caller, through the
/// arguments \p by gives its parameters. Only a parameter maps to the caller,
/// and only onto a symbol of the same type: a callee local pointing into a
/// list is not tracked.
bool bind_list_writes(
  const std::set<expr2tc> &from,
  const std::map<irep_idt, expr2tc> &by,
  std::set<expr2tc> &to)
{
  for (const expr2tc &field : from)
  {
    const expr2tc &ptr = list_pointer(field);
    const expr2tc arg = rebind(ptr, by);
    if (arg == ptr || !is_symbol2t(arg) || arg->type != ptr->type)
      return false;
    to.insert(rebind(field, by));
  }
  return true;
}

/// Notes in \p out where a call's result points, when the callee returns an
/// address inside a parameter's `p->f` pointee on every path.
void bind_returned_address(
  const code_function_call2t &call,
  const list_writest &callee,
  const std::map<irep_idt, expr2tc> &by,
  list_writest &out)
{
  if (is_nil_expr(call.ret) || !is_symbol2t(call.ret))
    return;
  const irep_idt &t = to_symbol2t(call.ret).thename;
  std::set<expr2tc> fields;
  if (
    callee.returns_other || callee.returns_into.empty() ||
    !bind_list_writes(callee.returns_into, by, fields))
  {
    out.poisoned.insert(t);
    return;
  }
  out.into[t].insert(fields.begin(), fields.end());
}

/// Records what a `return` hands back: an address inside `p->f`'s pointee
/// (`&p->f[e]` or `p->f + e`), or something else.
void record_return(const expr2tc &value, list_writest &out)
{
  if (is_nil_expr(value) || !is_pointer_type(value->type))
    return;
  expr2tc obj = value;
  if (is_address_of2t(obj))
    obj = to_address_of2t(obj).ptr_obj;
  else
    obj = dereference2tc(get_empty_type(), value);
  const expr2tc through = element_base(obj);
  if (is_nil_expr(through))
    out.returns_other = true;
  else
    out.returns_into.insert(through);
}

/// A bodyless intrinsic with no pointer argument cannot write through one.
bool writes_no_pointer_argument(const code_function_call2t &call)
{
  return std::none_of(
    call.operands.begin(), call.operands.end(), [](const expr2tc &a) {
      return is_pointer_type(a->type);
    });
}

/// The list writes of a call, restated in the caller: each pointer parameter
/// the callee writes through must receive a symbol, and the callee must never
/// reassign it.
bool list_writes_of_call(
  const goto_functionst &goto_functions,
  const code_function_call2t &call,
  std::vector<irep_idt> &in_progress,
  list_writest &out)
{
  if (
    !record_list_write(call.ret, out) || is_nil_expr(call.function) ||
    !is_symbol2t(call.function))
    return false;
  const irep_idt &name = to_symbol2t(call.function).thename;
  auto fn = goto_functions.function_map.find(name);
  if (fn == goto_functions.function_map.end() || !fn->second.body_available)
    return writes_no_pointer_argument(call);
  if (
    std::find(in_progress.begin(), in_progress.end(), name) !=
      in_progress.end() ||
    is_nil_type(fn->second.type) || !is_code_type(fn->second.type))
    return false;
  const auto &params = to_code_type(fn->second.type).argument_names;
  if (params.size() != call.operands.size())
    return false;
  list_writest callee;
  in_progress.push_back(name);
  const bool ok = list_writes_of_range(
    goto_functions,
    fn->second.body.instructions.begin(),
    fn->second.body.instructions.end(),
    in_progress,
    callee);
  in_progress.pop_back();
  if (!ok)
    return false;
  std::map<irep_idt, expr2tc> by;
  for (size_t i = 0; i < params.size(); i++)
    by[params[i]] = call.operands[i];
  if (
    !bind_list_writes(callee.scalars, by, out.scalars) ||
    !bind_list_writes(callee.elements, by, out.elements))
    return false;
  out.through_locals.insert(
    callee.through_locals.begin(), callee.through_locals.end());
  bind_returned_address(call, callee, by, out);
  return true;
}

/// Records an assignment to \p target; a local assigned here is poisoned
/// for resolving writes through it.
bool record_assign(
  const expr2tc &target,
  std::set<irep_idt> &assigned,
  list_writest &out)
{
  if (!record_list_write(target, out))
    return false;
  if (is_symbol2t(target))
  {
    assigned.insert(to_symbol2t(target).thename);
    out.poisoned.insert(to_symbol2t(target).thename);
  }
  return true;
}

/// Collects the list writes of [begin, end) of \p fn. False when an
/// instruction there may write anything else, or moves a list pointer.
bool list_writes_of_range(
  const goto_functionst &goto_functions,
  goto_programt::const_targett begin,
  goto_programt::const_targett end,
  std::vector<irep_idt> &in_progress,
  list_writest &out)
{
  std::set<irep_idt> assigned;
  for (auto it = begin; it != end; ++it)
  {
    switch (it->type)
    {
    case ASSIGN:
      if (!record_assign(to_code_assign2t(it->code).target, assigned, out))
        return false;
      break;
    case FUNCTION_CALL:
    {
      const code_function_call2t &call = to_code_function_call2t(it->code);
      if (!list_writes_of_call(goto_functions, call, in_progress, out))
        return false;
      if (!is_nil_expr(call.ret) && is_symbol2t(call.ret))
        assigned.insert(to_symbol2t(call.ret).thename);
      break;
    }
    case DECL:
      out.declared.insert(to_code_decl2t(it->code).value);
      break;
    case RETURN:
      record_return(to_code_return2t(it->code).operand, out);
      break;
    case OTHER:
      if (
        config.language.lid != language_idt::C ||
        !is_code_expression2t(it->code) || !only_nondet_effects(it->code))
        return false;
      break;
    case DEAD:
    case GOTO:
    case ASSUME:
    case ASSERT:
    case SKIP:
    case LOCATION:
    case END_FUNCTION:
      break;
    default:
      return false;
    }
  }
  if (!resolve_writes_into(out))
    return false;
  // A list pointer must hold one value throughout: written elements and
  // fields are then those of the objects it points to at the start.
  for (const auto *m : {&out.scalars, &out.elements})
    for (const expr2tc &field : *m)
      if (assigned.contains(to_symbol2t(list_pointer(field)).thename))
        return false;
  return true;
}

/// A loop whose only writes through pointers are to scalar fields `p->g` and to
/// elements `p->f[e]` through pointer fields, for pointers `p` that are
/// locals or parameters of its function, never address-taken and never
/// assigned in the loop, directly or by a callee it hands them to. Python's
/// list operations (`append`, `extend`, `[x] * n`, ...) and their models are
/// such loops: they write a list's size and its slot array. Havoc exactly that
/// at the loop head: each such field, and whole the object each written-through
/// field points to. No write in the loop moves `p` or any pointer field, so
/// the objects are the same in every iteration and the havoc over-approximates
/// every write. It acts on the objects symex resolves at the head, so lists
/// from one allocation site are havoced each on its own. Named variables the
/// loop writes are havoced as for any loop.
bool cover_field_writes(
  const goto_functionst &goto_functions,
  const goto_functiont &fn,
  const loop_writest &w,
  bool scalar_only,
  havocst &havocs)
{
  const auto head = w.loop.get_original_loop_head();
  const auto exit = w.loop.get_original_loop_exit();
  if (scalar_only && std::any_of(head, exit, [](const instructiont &i) {
        return i.is_function_call() || !only_nondet_effects(i.code);
      }))
    return false;

  list_writest writes;
  std::vector<irep_idt> in_progress{w.function};
  if (!list_writes_of_range(goto_functions, head, exit, in_progress, writes))
    return false;
  // The scalar fallback only adds field havocs. Every named assignment must
  // already be covered by the loop's ordinary havoc.
  if (
    scalar_only && (!writes.elements.empty() ||
                    std::any_of(
                      writes.poisoned.begin(),
                      writes.poisoned.end(),
                      [&w](const irep_idt &name) {
                        return !names(w.loop.get_modified_loop_vars(), name);
                      })))
    return false;
  const std::set<irep_idt> frame = frame_names(fn);
  for (const irep_idt &t : writes.through_locals)
    if (w.address_taken.contains(t))
      return false;
  for (const auto *m : {&writes.scalars, &writes.elements})
    for (const expr2tc &field : *m)
    {
      const expr2tc &pointer = list_pointer(field);
      const irep_idt &p = to_symbol2t(pointer).thename;
      if (
        !frame.contains(p) || w.address_taken.contains(p) ||
        names(w.loop.get_modified_loop_vars(), p))
        return false;
      if (
        scalar_only &&
        (!is_bv_type(field->type) || carries_address(field->type) ||
         !check_var_name(pointer) || w.derivations.assigned_in_loop(p) ||
         writes.declared.contains(p) || dead_at_head(w, p)))
        return false;
    }
  havocs.vars.assign(writes.scalars.begin(), writes.scalars.end());
  havocs.through.assign(writes.elements.begin(), writes.elements.end());
  return true;
}

/// Whether what the loop writes through pointers is covered: by the objects
/// and pointers havoc_written_objects resolves, or by the field havocs in
/// \p lists.
bool covers_pointer_writes(
  const goto_functionst &goto_functions,
  const goto_functiont &goto_function,
  const loop_writest &w,
  loopst::loop_varst &through,
  havocst &lists)
{
  // A function pointer nothing in the program sets has no callee that could
  // write: exit() links such a call for the atexit handlers.
  value_setst::valuest callees;
  for (const expr2tc &function : w.loop.get_indirect_callees())
    w.points_to.get_values(w.loop.get_original_loop_head(), function, callees);
  if (!callees.empty())
    return false;

  const bool scalar_only =
    config.language.lid == language_idt::C && w.drops_unresolved;
  return !w.loop.writes_through_pointer() ||
         havoc_written_objects(w, through) ||
         (w.decides &&
          (config.language.lid == language_idt::PYTHON || scalar_only) &&
          cover_field_writes(
            goto_functions, goto_function, w, scalar_only, lists));
}

/// The function @p i calls by name, if its body is available.
const goto_functiont *
direct_callee(const goto_functionst &functions, const instructiont &i)
{
  if (
    !i.is_function_call() ||
    !is_symbol2t(to_code_function_call2t(i.code).function))
    return nullptr;
  const auto f = functions.function_map.find(
    to_symbol2t(to_code_function_call2t(i.code).function).thename);
  return f != functions.function_map.end() && f->second.body_available
           ? &f->second
           : nullptr;
}

constexpr unsigned max_checker_depth = 8;

/// Whether a call to @p f fails on every path: it opens with ASSERT(false), or
/// with a call that does.
bool always_fails(
  const goto_functionst &functions,
  const goto_functiont *f,
  unsigned depth = 0)
{
  if (!f || depth > max_checker_depth)
    return false;
  // A switch opens a body with a LOCATION; END_FUNCTION ends the walk.
  auto first = f->body.instructions.begin();
  while (first->is_skip() || first->is_location())
    ++first;
  if (first->is_assert())
    return is_false(first->guard);
  return always_fails(functions, direct_callee(functions, *first), depth + 1);
}

/// Whether a call to @p f only checks: it asserts on some path, writes only its
/// own locals, and ends a path (an ASSUME, or a call into code not vetted here)
/// only right after a claim that always fails, so it removes no path on which
/// its claims hold. The SV-COMP `if (!c) { reach_error(); abort(); }` wrapper
/// is one.
bool only_checks(
  const goto_functionst &functions,
  const goto_functiont *f,
  unsigned depth = 0)
{
  if (!f || depth > max_checker_depth)
    return false;
  const auto locals = frame_names(*f);
  const auto is_local = [&locals](const expr2tc &e) {
    return is_nil_expr(e) ||
           (is_symbol2t(e) && locals.contains(to_symbol2t(e).thename));
  };

  bool asserts = false;
  bool failed = false; // the instruction before this one always fails
  for (const instructiont &i : f->body.instructions)
  {
    const bool after_failure = failed && !i.is_target();
    bool fails = false;
    bool allowed = true;
    switch (i.type)
    {
    case SKIP:
    case LOCATION:
      continue;
    case ASSERT:
      asserts = true;
      fails = is_false(i.guard);
      break;
    case FUNCTION_CALL:
    {
      const goto_functiont *callee = direct_callee(functions, i);
      fails = always_fails(functions, callee, depth + 1);
      allowed =
        fails || (is_local(to_code_function_call2t(i.code).ret) &&
                  (after_failure || only_checks(functions, callee, depth + 1)));
      asserts |= fails || !after_failure;
      break;
    }
    case ASSUME:
      allowed = after_failure || is_true(i.guard);
      break;
    case ASSIGN:
      allowed = is_local(to_code_assign2t(i.code).target);
      break;
    case GOTO:
      allowed = !i.is_backwards_goto();
      break;
    case DECL:
    case DEAD:
    case END_FUNCTION:
      break;
    default:
      return false;
    }
    if (!allowed)
      return false;
    failed = fails;
  }
  return asserts;
}

/// Calls @p f with each symbol whose value @p e reads; a typecast's rounding
/// mode is not one of them.
void for_each_read(
  const expr2tc &e,
  const std::function<void(const irep_idt &)> &f)
{
  if (is_nil_expr(e))
    return;
  if (is_symbol2t(e))
    f(to_symbol2t(e).thename);
  else if (is_typecast2t(e))
    for_each_read(to_typecast2t(e).from, f);
  else
    e->foreach_operand([&f](const expr2tc &op) { for_each_read(op, f); });
}

bool is_integral(const type2tc &t)
{
  return is_bool_type(t) || is_signedbv_type(t) || is_unsignedbv_type(t);
}

/// Strips casts between integral types, which keep 0 zero and 1 nonzero.
expr2tc strip_integral_casts(expr2tc e)
{
  while (is_typecast2t(e) && is_integral(e->type) &&
         is_integral(to_typecast2t(e).from->type))
    e = to_typecast2t(e).from;
  return e;
}

/// Whether @p guard is true for one value of a nondet temporary and false for
/// another, whatever the state: it tests such a temporary, which may be 0 or 1,
/// against zero.
bool decided_by_nondet(
  expr2tc guard,
  const std::unordered_set<irep_idt, irep_id_hash> &nondet)
{
  const auto is_nondet = [&nondet](const expr2tc &e) {
    const expr2tc v = strip_integral_casts(e);
    return is_symbol2t(v) && is_integral(v->type) &&
           nondet.contains(to_symbol2t(v).thename);
  };
  const auto is_zero = [](const expr2tc &e) {
    return is_constant_int2t(e) && to_constant_int2t(e).value.is_zero();
  };
  while (is_not2t(guard))
    guard = to_not2t(guard).value;
  guard = strip_integral_casts(guard);
  if (is_equality2t(guard) || is_notequal2t(guard))
  {
    const expr2tc &a = is_equality2t(guard) ? to_equality2t(guard).side_1
                                            : to_notequal2t(guard).side_1;
    const expr2tc &b = is_equality2t(guard) ? to_equality2t(guard).side_2
                                            : to_notequal2t(guard).side_2;
    return (is_nondet(a) && is_zero(b)) || (is_zero(a) && is_nondet(b));
  }
  return is_nondet(guard);
}

bool reads_any(
  const instructiont &i,
  const std::unordered_set<irep_idt, irep_id_hash> &names)
{
  bool reads = false;
  const auto read = [&](const irep_idt &name) { reads |= names.count(name); };
  for_each_read(i.guard, read);
  for_each_read(i.code, read);
  return reads;
}

/// Restates the claims after a loop at its head, for the inductive step, when
/// a nondet value decides the exit test: every head state may then leave the
/// loop and reach the claims unchanged, so the base case, checking them there,
/// also checks them at every head, and the step may take them as hypotheses.
/// This folds the exit obligation into the head candidate, as the
/// characteristic function of Yang et al., POPL 2026, Def. 4.3
/// (doi:10.1145/3776709) does. The copies are unconditional, so an exit test
/// a state can fail to pass, deterministic or never true, must not restate
/// them.
void restate_exit_claims(
  const goto_functionst &functions,
  goto_programt &body,
  goto_programt::targett back_edge)
{
  const goto_programt::targett head = back_edge->targets.front();
  const goto_programt::targett exit = std::next(back_edge);

  // The head may reach its exit test through temporaries it declares, such as
  // the result of a __VERIFIER_nondet_*() loop condition.
  std::unordered_set<irep_idt, irep_id_hash> declared;
  std::unordered_set<irep_idt, irep_id_hash> nondet;
  goto_programt::targett test = head;
  for (; !test->is_goto(); ++test)
  {
    switch (test->type)
    {
    case DECL:
      declared.insert(to_code_decl2t(test->code).value);
      break;
    case ASSIGN:
    {
      const code_assign2t &assign = to_code_assign2t(test->code);
      if (
        !is_symbol2t(assign.target) ||
        !declared.contains(to_symbol2t(assign.target).thename))
        return;
      const irep_idt &temp = to_symbol2t(assign.target).thename;
      const expr2tc source = strip_integral_casts(assign.source);
      nondet.erase(temp);
      if (
        is_sideeffect2t(source) &&
        to_sideeffect2t(source).kind == sideeffect2t::allockind::nondet)
        nondet.insert(temp);
      break;
    }
    case LOCATION:
    case DEAD:
      break;
    default:
      return;
    }
  }
  if (test->targets.front() != exit || !decided_by_nondet(test->guard, nondet))
    return;

  goto_programt restated;
  for (goto_programt::targett it = exit; it != body.instructions.end(); ++it)
  {
    bool claim = false;
    switch (it->type)
    {
    case LOCATION:
    case DEAD:
      continue;
    case ASSERT:
      claim = true;
      break;
    case FUNCTION_CALL:
      claim = is_nil_expr(to_code_function_call2t(it->code).ret) &&
              only_checks(functions, direct_callee(functions, *it));
      break;
    default:
      break;
    }
    if (!claim || reads_any(*it, declared))
      break;
    // The original carries the tag too, so a pass that moves its contents to
    // another node, as goto_programt::insert_swap does, keeps one property.
    it->restates = &*it;
    goto_programt::targett copy = restated.add_instruction();
    *copy = *it;
    copy->inductive_step_instruction = true;
    copy->labels.clear();
  }
  const auto count = restated.instructions.size();
  body.destructive_insert(head, restated);
  const goto_programt::targett first = std::prev(head, count);
  for (goto_programt::targett it = head; it != exit; ++it)
    std::replace(it->targets.begin(), it->targets.end(), head, first);
}

bool havoc_loop(
  entry_flagst &entry_flags,
  goto_functionst &goto_functions,
  goto_functiont &goto_function,
  const loop_writest &w,
  bool continue_past_failed_assertions)
{
  loopst &loop = w.loop;
  // Before the empty-modified-set skip: a loop that only writes through
  // pointers has no named modified variables until they are resolved.
  loopst::loop_varst through;
  havocst lists;
  bool covered =
    covers_pointer_writes(goto_functions, goto_function, w, through, lists);
  havocst havocs{ordered(through), lists.vars, {}};
  havocs.through.insert(
    havocs.through.end(), lists.through.begin(), lists.through.end());
  if (
    loop.get_modified_loop_vars().empty() && havocs.through.empty() &&
    havocs.vars.empty())
    return covered;

  for (const expr2tc &var : havoc_targets(loop, w.footprint))
    if (
      w.derivations.keeps_object(
        w.function, w.address_taken, w.addressless(), var))
      havocs.pins.emplace_back(var, typecast2tc(var->type, at_any_offset(var)));
    else
      havocs.vars.push_back(var);
  if (loop.writes_through_pointer())
  {
    if (!pin_havoced_pointers(w, havocs.pins))
      covered = false;
  }
  else
    // A dereference of an unpinned pointer resolves to an invalid object, so
    // the step checks no bounds there; the base case does. A pointer that
    // cannot be pinned stays as it was.
    pin_havoced_pointers(w, havocs.pins, true);
  // Symex answers the call by name, but goto_loopst, for the loops still to
  // come, and later passes resolve every call through function_map.
  if (!havocs.through.empty())
  {
    const expr2tc havoc_object = havoc_object_function();
    goto_functions.function_map[to_symbol2t(havoc_object).thename].type =
      havoc_object->type;
  }
  // When the havoc covers every state the loop changes, a run that leaves the
  // loop after n iterations leaves it in the step from its state k iterations
  // earlier, so the step need not follow the paths the bound cuts out of the
  // loop (#1320). A havoced pointer only approximates where it may point.
  std::unordered_set<irep_idt, irep_id_hash> visited;
  loop.get_original_loop_exit()->exits_at_bound =
    !loop.writes_through_pointer() && havocs.through.empty() &&
    havocs.pins.empty() &&
    std::none_of(
      havocs.vars.begin(),
      havocs.vars.end(),
      [](const expr2tc &v) { return carries_address(v->type, false); }) &&
    changes_only_tracked_variables(
      goto_functions,
      loop.get_original_loop_head(),
      loop.get_original_loop_exit(),
      visited);
  transform_loop(
    entry_flags,
    goto_function,
    loop,
    havocs,
    w.address_taken,
    continue_past_failed_assertions);
  if (w.decides)
    restate_exit_claims(
      goto_functions, goto_function.body, loop.get_original_loop_exit());
  return covered;
}

/// Whether a conditional jump enters a reachable, non-library loop past its
/// head. The step cannot havoc that edge (see collect_entry_jumps), so it would
/// run the loop from its concrete entry state (#7565). A jump that falls
/// through to the head is harmless: the havoc there starts from the same state
/// and covers every iteration the jump leads to.
bool enters_loop_conditionally(
  goto_functionst &goto_functions,
  const std::unordered_set<irep_idt, irep_id_hash> &reachable,
  bool continue_past_failed_assertions)
{
  Forall_goto_functions (it, goto_functions)
  {
    if (
      !it->second.body_available || it->second.body.hide ||
      !reachable.contains(it->first))
      continue;
    goto_loopst loops(it->first, goto_functions, it->second);
    for (const loopst &loop : loops.get_loops())
      for (const auto &jump : collect_entry_jumps(
             it->second.body, loop, continue_past_failed_assertions))
        if (
          !is_true(jump->guard) &&
          std::next(jump) != loop.get_original_loop_head())
        {
          log_warning(
            "k-induction cannot havoc a loop a conditional jump enters past "
            "its head. Disabling inductive step");
          return true;
        }
  }
  return false;
}

/// The locals and parameters some loop of their function havocs in the
/// inductive step and may read the havoc of.
std::unordered_set<irep_idt, irep_id_hash>
unsettled_by_loops(goto_functionst &goto_functions)
{
  std::unordered_set<irep_idt, irep_id_hash> unsettled;
  Forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available)
      continue;
    // A callee's local the loop havocs is declared afresh by every call.
    std::unordered_set<irep_idt, irep_id_hash> locals;
    if (is_code_type(it->second.type))
      for (const irep_idt &arg : to_code_type(it->second.type).argument_names)
        locals.insert(arg);
    for (const instructiont &instr : it->second.body.instructions)
      if (instr.is_decl())
        locals.insert(to_code_decl2t(instr.code).value);

    goto_loopst loops(it->first, goto_functions, it->second);
    for (const loopst &loop : loops.get_loops())
    {
      const iterationt iteration = iteration_of(it->second, loop);
      for (const expr2tc &var : loop.get_modified_loop_vars())
        if (
          is_symbol2t(var) && locals.contains(to_symbol2t(var).thename) &&
          !iteration.reassigned.contains(to_symbol2t(var).thename))
          unsettled.insert(to_symbol2t(var).thename);
    }
  }
  return unsettled;
}

bool goto_k_induction(
  goto_functionst &goto_functions,
  contextt *context,
  bool continue_past_failed_assertions,
  loop_entry_flagst *entered)
{
  entry_flagst entry_flags{context, entered};
  // Andersen and loop_shapest key on location numbers, which inlining
  // restarts in every function.
  goto_functions.update();

  // Build the points-to sets once, up front, on the pristine program: the
  // havoc a transformed loop gains would widen every later query to TOP.
  andersent points_to;
  points_to(goto_functions);
  mark_without_target(goto_functions, points_to);
  const auto reachable = reachable_functions(goto_functions);
  const auto address_taken = address_taken_symbols(goto_functions);
  const loop_shapest shapes(goto_functions);

  // Objects allocated in the iteration, and pointers that reach no object
  // symex resolves, need no havoc only while symex drops a write through a
  // pointer it cannot resolve: a pointer check claims that pointer valid, and
  // the step assumes the claims of its early iterations. A leak check would
  // also miss the objects that earlier iterations allocated. Roots that symex
  // resolves at the head need neither (#9788).
  const bool drops_unresolved =
    config.options.get_bool_option("no-pointer-check") &&
    !config.options.get_bool_option("memory-leak-check");
  const derivationst derivations(
    goto_functions, shapes, unsettled_by_loops(goto_functions), context);
  const bool derives = config.options.get_bool_option("no-pointer-check") ||
                       !loop_may(goto_functions, shapes, reachable, frees);

  const write_footprintt footprint(
    goto_functions,
    points_to,
    reachable,
    [&](const irep_idt &function, unsigned location) {
      return shapes.in_loop(function, location);
    },
    [&](const expr2tc &symbol) { return derivations.pointer_sources(symbol); });

  // A reachable __VERIFIER_nondet_memory call havocs a caller object the
  // inductive step cannot generalise, so its unsoundness is independent of any
  // loop shape — disable the inductive step up front. See #5593.
  bool disable_inductive_step = calls_nondet_memory(goto_functions);
  if (disable_inductive_step)
    log_warning(
      "k-induction cannot generalise the memory __VERIFIER_nondet_memory "
      "havocs. Disabling inductive step");
  // The leak check runs at the end of the program over the objects symex
  // allocated. The inductive step starts from a havoced state, so an object an
  // earlier iteration allocated and lost is not among them, and the step would
  // prove the leak absent.
  if (
    config.options.get_bool_option("memory-leak-check") &&
    loop_may(goto_functions, shapes, reachable, [](const expr2tc &code) {
      return allocates(code, true);
    }))
  {
    log_warning(
      "k-induction cannot check for leaks the objects a loop allocated in "
      "earlier iterations. Disabling inductive step");
    disable_inductive_step = true;
  }
  if (!derives)
  {
    log_warning(
      "k-induction cannot tell which objects a loop freed in earlier "
      "iterations. Disabling inductive step");
    disable_inductive_step = true;
  }
  disable_inductive_step |= enters_loop_conditionally(
    goto_functions, reachable, continue_past_failed_assertions);
  bool uncovered_write = false;
  Forall_goto_functions (it, goto_functions)
  {
    if (!it->second.body_available)
      continue;
    // A library model's loop counts like any other: the code after the call
    // reads what it wrote. One in a function nothing calls does not.
    const bool decides = reachable.count(it->first) != 0;
    // An exit path laid out before the back edge runs once, after the loop,
    // so its writes need no havoc (#11364).
    goto_loopst loops(
      it->first, goto_functions, it->second, loop_walkt::members);
    std::vector<iterationt> iterations;
    for (const loopst &loop : loops.get_loops())
      iterations.push_back(iteration_of(it->second, loop));
    auto iteration = iterations.cbegin();
    for (auto &loop : loops.get_loops())
      if (
        !havoc_loop(
          entry_flags,
          goto_functions,
          it->second,
          {loop,
           it->first,
           it->second.body,
           points_to,
           derivations,
           footprint,
           drops_unresolved,
           derives,
           address_taken,
           *iteration++,
           decides},
          continue_past_failed_assertions) &&
        decides)
        uncovered_write = true;
  }
  goto_functions.update();
  if (uncovered_write)
    log_warning(
      "k-induction cannot havoc what a loop writes through a pointer. "
      "Disabling inductive step");
  return disable_inductive_step || uncovered_write;
}
