#include <cassert>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <goto-symex/equation/slice.h>
#include <goto-symex/equation/symex_target_equation.h>

#include <langapi/language_ui.h>
#include <solvers/smtlib/smtlib_conv.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2.h>
#include <util/irep/migrate.h>
#include <util/base/prefix.h>
#include <util/irep/std_expr.h>

/// A (possibly typecast) SSA symbol, or pure arithmetic or a condition over
/// such leaves: neither changes meaning after its operands' assignments, so
/// a copy chain built from one is a stable renaming of the same value.
/// The computation form covers the operand-split idiom
/// `m = (mn >> 4) & 0x0F` a caller and a callee both derive from one
/// byte — without it their range checks never match and the callee's
/// already-decided branches fork anyway. Computation nodes are
/// restricted to bitvector types; symbol and constant leaves and the
/// peeled typecasts stay accepted as in the bare-copy base. The
/// restriction quarantines pointer-typed arithmetic in the chains —
/// the leading suspect in the wrong FAILED verdicts the unrestricted
/// form produced on the DebugOpt CI legs (cuda 003/024, python
/// github_2937).
static bool is_stable_value(const expr2tc &expr)
{
  const expr2tc *b = &expr;
  while (is_typecast2t(*b))
    b = &to_typecast2t(*b).from;
  if (is_symbol2t(*b) || is_constant_expr(*b))
    return true;
  if (!is_bv_type((*b)->type) && !is_bool_type((*b)->type))
    return false;
  switch ((*b)->expr_id)
  {
  case expr2t::bitand_id:
  case expr2t::bitor_id:
  case expr2t::bitxor_id:
  case expr2t::shl_id:
  case expr2t::lshr_id:
  case expr2t::ashr_id:
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  case expr2t::div_id:
  case expr2t::modulus_id:
  case expr2t::equality_id:
  case expr2t::notequal_id:
  case expr2t::lessthan_id:
  case expr2t::lessthanequal_id:
  case expr2t::greaterthan_id:
  case expr2t::greaterthanequal_id:
  case expr2t::not_id:
  case expr2t::and_id:
  case expr2t::or_id:
  case expr2t::if_id:
  {
    bool ok = true;
    (*b)->foreach_operand([&ok](const expr2tc &e) {
      if (ok && !is_stable_value(e))
        ok = false;
    });
    return ok;
  }
  default:
    return false;
  }
}

/// Flattened node count of @p expr, giving up once past @p limit.
static size_t count_nodes_up_to(const expr2tc &expr, size_t limit)
{
  size_t n = 1;
  expr->foreach_operand([&n, limit](const expr2tc &e) {
    if (n <= limit)
      n += count_nodes_up_to(e, limit);
  });
  return n;
}

bool goto_symext::chase_copies(expr2tc &expr) const
{
  if (is_nil_expr(expr))
    return false;

  if (is_symbol2t(expr))
  {
    const expr2tc *value =
      copy_definitions.find(irep_idt(to_symbol2t(expr).get_symbol_name()));
    if (!value)
      return false;
    expr = *value;
    return true;
  }

  bool changed = false;
  expr->Foreach_operand([this, &changed](expr2tc &e) {
    if (chase_copies(e))
      changed = true;
  });
  return changed;
}

void goto_symext::record_copy_definition(
  const expr2tc &renamed_lhs,
  const expr2tc &rhs)
{
  if (!is_symbol2t(renamed_lhs))
    return;
  const symbol2t &lhs_sym = to_symbol2t(renamed_lhs);
  if (
    lhs_sym.rlevel != symbol_renaming_level::level2 &&
    lhs_sym.rlevel != symbol_renaming_level::level2_global)
    return;

  // A stable value only: a (possibly typecast) symbol, or a pure
  // bitvector computation over such leaves. Anything else (an ite
  // from a guarded assignment, a dereference chain) is not a stable
  // renaming of one value and gets no entry. Bare constants are
  // already inlined by constant propagation and need no chase.
  if (!is_stable_value(rhs) || is_constant_expr(rhs))
    return;

  // Canonicalize so chains resolve in one substitution pass; keep the rhs
  // itself when that form is oversized, and drop it when it is oversized too
  // (see max_copy_definition_nodes).
  const auto oversized = [](const expr2tc &e) {
    return count_nodes_up_to(e, max_copy_definition_nodes) >
           max_copy_definition_nodes;
  };
  expr2tc value = rhs;
  if (chase_copies(value) && oversized(value))
    value = rhs;
  if (oversized(value))
    return;
  copy_definitions.set(
    irep_idt(to_symbol2t(renamed_lhs).get_symbol_name()), value);
}

void goto_symext::record_guard_definition(
  const expr2tc &guard_expr,
  const expr2tc &new_rhs)
{
  guard_definitions.set(
    irep_idt(to_symbol2t(guard_expr).get_symbol_name()), new_rhs);
}

expr2tc
goto_symext::expand_guard_symbols(const expr2tc &cond, size_t &budget) const
{
  if (budget == 0)
    return cond;
  --budget;
  if (is_and2t(cond) || is_or2t(cond))
  {
    const expr2tc side_1 = expand_guard_symbols(*cond->get_sub_expr(0), budget);
    const expr2tc side_2 = expand_guard_symbols(*cond->get_sub_expr(1), budget);
    return is_and2t(cond) ? and2tc(side_1, side_2) : or2tc(side_1, side_2);
  }
  const bool negated = is_not2t(cond);
  const expr2tc &leaf = negated ? to_not2t(cond).value : cond;
  const expr2tc *def =
    is_symbol2t(leaf)
      ? guard_definitions.find(irep_idt(to_symbol2t(leaf).get_symbol_name()))
      : nullptr;
  if (!def)
    return cond;
  if (!negated)
    return *def;
  // Under the caller's assumptions a cast fold in the definition would ask for
  // the path conditions again, and never return.
  const simplify_assumptions::sourcet none =
    [](const simplify_assumptions::visitort &) {};
  const simplify_assumptions::canonicalt canonical = canonicaliser();
  const simplify_assumptions no_conditions(none, canonical);
  expr2tc expanded = not2tc(*def);
  simplify(expanded);
  return expanded;
}

void goto_symext::for_each_path_condition(
  const std::function<void(const expr2tc &)> &visit) const
{
  // The newest conjuncts bound a loop's index, and a scan of the whole guard
  // per use would be quadratic.
  constexpr size_t max_scanned = 32, max_expanded = 256;
  const guard_seq &conjuncts = cur_state->guard.guard_list;
  const size_t end = conjuncts.size();
  const std::function<void(const expr2tc &)> split = [&](const expr2tc &cond) {
    if (is_and2t(cond))
    {
      split(to_and2t(cond).side_1);
      split(to_and2t(cond).side_2);
    }
    else
      visit(cond);
  };
  for (const auto &assumed : cur_state->assumed_conditions)
    if (
      assumed.guard.size() <= end &&
      conjuncts.prefix(assumed.guard.size()) == assumed.guard)
      split(assumed.condition);
  for (size_t i = end > max_scanned ? end - max_scanned : 0; i < end; ++i)
  {
    size_t budget = max_expanded;
    split(expand_guard_symbols(conjuncts[i], budget));
  }
}

/// Whether the accumulated path guard already decides @p new_guard:
/// TV_TRUE when a conjunct matches it, TV_FALSE when one matches its
/// negation, TV_UNKNOWN otherwise. Conjuncts are usually guard SYMBOLS
/// (possibly negated); level2 renaming never substitutes into an
/// already-L2 symbol, so their defining conditions are looked up in
/// guard_definitions instead. Both sides are rewritten onto the
/// canonical copy-chain basis — conditions from different scopes name
/// the same value through different symbol generations — and compared
/// structurally; comparison negations are canonicalized by the
/// simplifier. The rewritten forms are for matching only and never
/// reach the SSA equation.
tvt::tv_enumt goto_symext::path_guard_decides(
  const expr2tc &new_guard,
  bool already_false,
  bool already_true)
{
  if (already_false || already_true || cur_state->guard.is_true())
    return tvt::TV_UNKNOWN;

  expr2tc cmp_guard = new_guard;
  if (chase_copies(cmp_guard))
    do_simplify(cmp_guard);
  expr2tc neg_guard = not2tc(cmp_guard);
  do_simplify(neg_guard);

  // The first conjunct that matches either side decides.
  const conjunct_indext index = prefix_index(cur_state->guard);
  const size_t *pos = index.find(cmp_guard);
  const size_t *neg = index.find(neg_guard);
  if (pos && (!neg || *pos <= *neg))
    return tvt::TV_TRUE;
  return neg ? tvt::TV_FALSE : tvt::TV_UNKNOWN;
}

goto_symext::conjunct_indext goto_symext::prefix_index(const guard2tc &guard)
{
  // Descend the and-chain to the longest indexed prefix. A conjunct is
  // never an and2t (guard2tc::add unfolds them), so a chain node determines
  // its prefix.
  assert(!is_nil_expr(guard));
  std::vector<const expr2tc *> unindexed;
  conjunct_indext index;
  size_t covered = guard.guard_list.size();
  for (const expr2tc *node = &guard; covered > 0;)
  {
    if (const conjunct_indext *hit = guard_prefix_index.find(*node))
    {
      index = *hit;
      break;
    }
    unindexed.push_back(node);
    if (--covered > 0)
      node = &to_and2t(*node).side_1;
  }

  for (auto node = unindexed.rbegin(); node != unindexed.rend();
       ++node, ++covered)
  {
    assert(same_pointer(
      covered == 0 ? **node : to_and2t(**node).side_2,
      guard.guard_list[covered]));
    const expr2tc conjunct = rewrite_conjunct(guard.guard_list[covered]);
    if (!index.find(conjunct))
      index.set(conjunct, covered);
    guard_prefix_index.set(**node, index);
  }
  return index;
}

expr2tc goto_symext::rewrite_conjunct(const expr2tc &raw)
{
  bool negated = false;
  expr2tc conjunct = raw;
  if (is_not2t(conjunct))
  {
    negated = true;
    conjunct = to_not2t(conjunct).value;
  }
  const expr2tc *def = is_symbol2t(conjunct)
                         ? guard_definitions.find(
                             irep_idt(to_symbol2t(conjunct).get_symbol_name()))
                         : nullptr;
  if (def)
  {
    conjunct = *def;
    if (negated)
    {
      conjunct = not2tc(conjunct);
      do_simplify(conjunct);
    }
  }
  else
  {
    conjunct = raw;
    cur_state->rename(conjunct);
    do_simplify(conjunct);
  }
  if (chase_copies(conjunct))
    do_simplify(conjunct);

  return conjunct;
}

void goto_symext::symex_goto(const expr2tc &old_guard)
{
  const goto_programt::instructiont &instruction = *cur_state->source.pc;

  expr2tc new_guard = old_guard;
  cur_state->rename(new_guard);
  do_simplify(new_guard);

  /* Whether a branch is taken is control flow, not encoding, and the tests
   * below are syntactic: a guard --no-simplify left unfolded reads as neither
   * true nor false, so a bounded loop never exits and symex diverges (#6778).
   * `new_guard` itself still honours the flag, so the equation is unchanged. */
  const expr2tc decided = branch_decision_guard(new_guard);

  bool new_guard_false = (is_false(decided) || cur_state->guard.is_false());
  bool new_guard_true = is_true(decided);

  // Path-guard subsumption: a branch condition the accumulated path
  // guard already decides is not forked again. Without this, a
  // callee's own `x < 0` check downstream of a caller's
  // `if (x >= 0) return` leaves symex exploring the contradictory
  // region — allocators, GC, memmove models — for nothing.
  const tvt::tv_enumt path_decides =
    path_guard_decides(new_guard, new_guard_false, new_guard_true);
  new_guard_true |= path_decides == tvt::TV_TRUE;
  new_guard_false |= path_decides == tvt::TV_FALSE;

  // Self-check mode: each subsumption decision claims its own
  // soundness — a wrong TV_TRUE/TV_FALSE becomes a failed claim with a
  // trace, even where the final verdict would not flip.
  if (
    path_decides != tvt::TV_UNKNOWN &&
    options.get_bool_option("check-guard-subsumption"))
    claim(
      path_decides == tvt::TV_TRUE ? new_guard : not2tc(new_guard),
      "path-guard subsumption decision holds");

  // new_guard_false: the branch is provably not taken (guard simplifies to
  // false, or the current path is already dead). new_guard_true: the guard
  // simplifies to true. When neither is known and --smt-symex-guard is on,
  // ask the solver.
  if (
    !new_guard_false && !new_guard_true &&
    options.get_bool_option("smt-symex-guard"))
  {
    auto rte = std::dynamic_pointer_cast<runtime_encoded_equationt>(target);

    expr2tc question = equality2tc(gen_true_expr(), new_guard);
    try
    {
      tvt res = rte->ask_solver_question(question);

      if (res.is_false())
        new_guard_false = true;
      else if (res.is_true())
        new_guard_true = true;
    }
    catch (runtime_encoded_equationt::dual_unsat_exception &e)
    {
      // Both G and !G are unsatisfiable: the path assumptions contradict each
      // other, so the path is dead (same as is_assume_false).
      cur_state->guard.make_false();
      new_guard_false = true;
    }
  }

  goto_programt::const_targett goto_target = instruction.targets.front();

  bool forward =
    cur_state->source.pc->location_number < goto_target->location_number;

  // Interval-based guard check (default, disabled by
  // --no-interval-symex-guard). Only prune when the guard is provably TRUE
  // (loop can be unwound no further). Never force-enter a loop
  // (new_guard_false) via the interval domain: doing so omits the loop-entry
  // guard from the path condition, which lets the SMT solver pick values
  // outside the loop's feasible range and produce false positives. The flag
  // check lets --interval-symex-assert keep the domain without pruning.
  //
  // Restrict to loop GOTOs (loop_number != 0): the interval domain is a single
  // shared instance, so ASSIGN instructions inside branches contaminate it.
  // Non-loop if-statement GOTOs would be incorrectly pruned by stale values.
  //
  // Note: eval_boolean_expression already returns TV_UNKNOWN for any guard
  // containing floatbv-typed sub-expressions (via its contains_float check).
  if (
    !new_guard_false && !new_guard_true && interval_domain_state &&
    options.get_bool_option("interval-symex-guard") &&
    instruction.loop_number != 0)
  {
    tvt res = interval_domaint::eval_boolean_expression(
      old_guard, *interval_domain_state);
    if (res.is_true())
      new_guard_true = true;
  }

  const not2t *old_not = try_to_not2t(old_guard);
  if (
    options.get_option("witness-output-yaml") != "" && forward &&
    !is_constant(old_guard) && !(old_not && is_constant(old_not->value)))
  {
    // Normalize the branching condition so that cond=true always means
    // "the branch body was reached". For standard GOTOs (IF !cond GOTO skip)
    // new_guard already has this form. For flipped GOTOs produced by
    // optimize_guarded_gotos (IF cond GOTO target), the guard sense is
    // inverted, so we apply make_not to restore the canonical direction.
    expr2tc branching_cond = new_guard;
    if (instruction.flipped_guard)
      make_not(branching_cond);
    target->branching(
      cur_state->guard.as_expr(),
      branching_cond,
      cur_state->source,
      cur_state->top().hidden,
      first_loop);
  }

  symex_witness_branching(
    old_guard,
    new_guard,
    forward,
    new_guard_true,
    new_guard_false,
    instruction);

  if (new_guard_false)
  {
    // reset unwinding counter
    if (instruction.is_backwards_goto())
    {
      cur_state->loop_iterations[instruction.loop_number] = 0;
      cur_state->top().unwinds.erase(instruction.loop_number);

      // Reset loop counter
      if (instruction.loop_number == first_loop)
        first_loop = 0;
    }

    // next instruction
    cur_state->source.pc++;
    return; // nothing to do
  }

  assert(!instruction.targets.empty());

  // we only do deterministic gotos for now
  if (instruction.targets.size() != 1)
    throw "no support for non-deterministic gotos";

  // backwards?
  if (!forward)
  {
    // A bare self-loop `A: IF cond GOTO A` / `A: GOTO A` is normally
    // shortcut to assume(!cond) (assume(false) for the unconditional case):
    // the guard's truth value never changes, so the loop either exits
    // immediately or spins forever, and assuming the exit condition kills the
    // non-terminating path. That is sound for reachability but masks
    // non-termination, so under --termination fall through to the normal
    // backwards-goto unwinding instead, letting loop_bound_exceeded raise the
    // forward-condition signal that the loop never exits. See issue #4426.
    if (
      goto_target == cur_state->source.pc &&
      !config.options.get_bool_option("termination"))
    {
      assert(
        cur_state->source.pc->location_number == goto_target->location_number);

      // generate assume(false) or a suitable negation if this
      // instruction is a conditional goto
      if (new_guard_true)
        assume(gen_false_expr());
      else
      {
        make_not(new_guard);
        assume(new_guard);
      }

      // next instruction
      cur_state->source.pc++;
      return;
    }

    BigInt &unwind = cur_state->loop_iterations[instruction.loop_number];
    ++unwind;
    ++cur_state->top().unwinds[instruction.loop_number];

    if (get_unwind(cur_state->source, unwind, new_guard))
    {
      loop_bound_exceeded(new_guard);

      // reset unwinding
      unwind = 0;
      cur_state->top().unwinds.erase(instruction.loop_number);

      // next instruction
      cur_state->source.pc++;

      // Reset loop counter
      if (instruction.loop_number == first_loop)
        first_loop = 0;

      return;
    }

    if (new_guard_true)
    {
      cur_state->source.pc = goto_target;
      return; // nothing else to do
    }
  }

  goto_programt::const_targett new_state_pc, state_pc;

  if (forward)
  {
    new_state_pc = goto_target; // goto target instruction
    state_pc = cur_state->source.pc;
    state_pc++; // next instruction
  }
  else
  {
    new_state_pc = cur_state->source.pc;
    new_state_pc++;
    state_pc = goto_target;
  }

  cur_state->source.pc = state_pc;

  // put into state-queue
  statet::merge_state_listt &merge_state_list =
    cur_state->top().merge_state_map[new_state_pc];

  merge_state_list.emplace_back(*cur_state);
  record_parked_path(new_state_pc, std::prev(merge_state_list.end()));

  snapshot_interval_domain(merge_state_list.back());
  assume_loop_continues(instruction, old_guard, forward, new_guard_true);

  // adjust guards
  if (new_guard_true)
  {
    cur_state->guard.make_false();
  }
  else
  {
    statet::merge_statet &new_state = merge_state_list.back();

    // produce new guard symbol
    expr2tc guard_expr;

    const not2t *new_not = try_to_not2t(new_guard);
    if (is_symbol2t(new_guard) || (new_not && is_symbol2t(new_not->value)))
    {
      guard_expr = new_guard;
    }
    else
    {
      guard_expr = guard_identifier();

      expr2tc new_rhs = new_guard;
      new_rhs = not2tc(new_rhs);
      do_simplify(new_rhs);

      cur_state->assignment(guard_expr, new_rhs);

      // assignment() renamed guard_expr to its fresh L2 generation;
      // remember what that generation stands for so later gotos can
      // resolve path-guard conjuncts back to branch conditions.
      record_guard_definition(guard_expr, new_rhs);

      target->assignment(
        gen_true_expr(),
        guard_expr,
        guard_expr,
        new_rhs,
        expr2tc(),
        cur_state->source,
        cur_state->gen_stack_trace(),
        true,
        first_loop,
        expr2tc());

      if (is_constant_expr(new_rhs))
        guard_expr = new_rhs;

      guard_expr = not2tc(guard_expr);
      do_simplify(guard_expr);
    }

    expr2tc not_guard_expr = not2tc(guard_expr);
    do_simplify(not_guard_expr);

    if (forward)
    {
      new_state.guard.add(guard_expr);
      cur_state->guard.add(not_guard_expr);
    }
    else
    {
      cur_state->guard.add(guard_expr);
      new_state.guard.add(not_guard_expr);
    }
  }
}

static inline guard2tc merge_state_guards(
  goto_symext::statet::merge_statet &merge_state,
  goto_symex_statet &state)
{
  // adjust guard, even using guards from unreachable states. This helps to
  // shrink the state guard if the incoming edge is from a path that was
  // truncated by config.unwind, config.depth or an assume-false instruction.

  // Note when an unreachable state contributes its guard, merging it in is
  // optional, since the formula already implies the unreachable guard is
  // impossible. Therefore we only integrate it when to do so simplifies the
  // state guard.

  // In CBMC this function can trash either state's guards, since merge_state is
  // dying and state's guard will shortly be overwritten. However, we still use
  // either state's guard, so keep them intact.
  if (
    (!merge_state.guard.is_false() && !state.guard.is_false()) ||
    state.guard.disjunction_may_simplify(merge_state.guard))
  {
    state.guard |= merge_state.guard;
    return state.guard;
  }
  else if (state.guard.is_false() && !merge_state.guard.is_false())
  {
    return merge_state.guard;
  }
  else
  {
    return state.guard;
  }
}

void goto_symext::merge_gotos()
{
  statet::framet &frame = cur_state->top();

  // first, see if this is a target at all
  statet::merge_state_mapt::iterator state_map_it =
    frame.merge_state_map.find(cur_state->source.pc);

  if (state_map_it == frame.merge_state_map.end())
    return; // nothing to do

  // we need to merge
  statet::merge_state_listt &state_list = state_map_it->second;

  for (auto list_it = state_list.rbegin(); list_it != state_list.rend();
       list_it++)
  {
    statet::merge_statet &merge_state = *list_it;

    // Merge guards. Don't write this to `state` yet because we might move
    // merge_state over it below.
    guard2tc new_guard = merge_state_guards(merge_state, *cur_state);

    if (!merge_state.guard.is_false())
    {
      // do SSA phi functions
      phi_function(merge_state);

      merge_locality(merge_state);

      merge_value_sets(merge_state);

      merge_interval_domain(merge_state);

      // One count stands for every merged path: the larger is the sound one.
      BigInt &stack_total = cur_state->top().stack_frame_total;
      stack_total = cur_state->guard.is_false()
                      ? merge_state.stack_frame_total
                      : std::max(stack_total, merge_state.stack_frame_total);

      // adjust depth
      cur_state->num_instructions =
        std::min(cur_state->num_instructions, merge_state.num_instructions);
    }

    cur_state->guard = std::move(new_guard);
  }

  // clean up to save some memory
  frame.merge_state_map.erase(state_map_it);
}

void goto_symext::snapshot_interval_domain(statet::merge_statet &merge_state)
{
  if (!interval_domain_state)
    return;
  // Share the map; clearing `copied` makes the continuing path copy it before
  // its next write.
  merge_state.interval_snapshot = interval_domain_state->intervals;
  interval_domain_state->copied = false;
}

void goto_symext::assume_loop_continues(
  const goto_programt::instructiont &instruction,
  const expr2tc &guard,
  bool forward,
  bool always_jumps)
{
  // The parked path resumes from its own snapshot, so the continuing path may
  // take its branch condition. Without it a counter's bound only survives
  // arithmetic that ignores wrap-around (#8102).
  if (
    always_jumps || !interval_domain_state ||
    !options.get_bool_option("interval-symex-guard") ||
    instruction.loop_number == 0)
    return;

  expr2tc stays = guard;
  if (forward)
    make_not(stays);
  interval_domain_state->assume(stays);
}

void goto_symext::merge_interval_domain(const statet::merge_statet &merge_state)
{
  if (!interval_domain_state)
    return;

  if (merge_state.interval_snapshot)
    interval_domain_state->join_snapshot(
      std::static_pointer_cast<interval_domaint::interval_map>(
        merge_state.interval_snapshot));
  else
    interval_domain_state->make_top();
}

void goto_symext::merge_locality(const statet::merge_statet &src)
{
  if (cur_state->guard.is_false())
  {
    cur_state->top().local_variables = src.local_variables;
    return;
  }

  // Union the merged path's locals into this one. Both sets descend from the
  // frame state at the branch, so the diff visits only the locals a path
  // declared or retired since (O(divergence)); the names present in src but
  // not here are the ones the union must add. Collect them first — mutating
  // the set mid-diff would walk a container being reassigned underneath it.
  auto &dst = cur_state->top().local_variables;
  std::vector<renaming::level2t::name_record> added;
  dst.diff(
    src.local_variables,
    [&](const renaming::level2t::name_record &k) { added.push_back(k); },
    [](const renaming::level2t::name_record &) {});
  for (const renaming::level2t::name_record &k : added)
    dst.insert(k);
}

void goto_symext::merge_value_sets(const statet::merge_statet &src)
{
  if (cur_state->guard.is_false())
  {
    cur_state->value_set = src.value_set;
    return;
  }

  cur_state->value_set.make_union(src.value_set, true);
}

/// Each entry pairs the record a phi assigns on this path with the record
/// whose value the merged path contributes.
using phi_recordst = std::vector<
  std::pair<renaming::level2t::name_record, renaming::level2t::name_record>>;

/// A DECL re-run on a back-edge moves the frame to a fresh L1 instance (unless
/// symex_decl reuses a dead one), while a path parked before it still holds
/// its value in the older one (#7903).
/// Only instances still live on the parked path are carried over.
static void collect_l1_phis(
  const renaming::level1t &level1,
  const goto_symext::statet::merge_statet &merge_state,
  phi_recordst &changed)
{
  auto l1_record = [&level1](const irep_idt &name, unsigned l1_num) {
    return renaming::level2t::name_record(to_symbol2t(symbol2tc(
      get_empty_type(),
      name,
      symbol_renaming_level::level1,
      l1_num,
      0,
      level1.thread_id,
      0)));
  };

  // A path is parked and merged in the same frame, whose L1 names are never
  // removed and whose activation numbers only grow.
  level1.current_names.diff(
    merge_state.level1_names,
    [](const auto &) {
      SYMEX_INVARIANT(false, "L1 name dropped since the path was parked");
    },
    [](const auto &) {},
    [&](const auto &cur_kv, const auto &merge_kv) {
      SYMEX_INVARIANT(
        cur_kv.second > merge_kv.second,
        "L1 activation counter moved backwards");
      const irep_idt &name = cur_kv.first.base_name;
      renaming::level2t::name_record merge_record =
        l1_record(name, merge_kv.second);
      if (merge_state.local_variables.count(merge_record))
        changed.emplace_back(l1_record(name, cur_kv.second), merge_record);
    });
}

/// Whether @p value is a `with` chain over an L2 name of @p lhs's object, the
/// shape a copy of a split object is carried in (#7521). Its base is a version
/// of the object on the path @p value came from; read in another path's value
/// set, where the object may be dead, its pointer members become unknown.
static bool chain_over_own_name(const expr2tc &value, const expr2tc &lhs)
{
  if (!is_with2t(value))
    return false;
  const expr2tc *base = &value;
  while (is_with2t(*base))
    base = &to_with2t(*base).source_value;
  return is_symbol2t(*base) &&
         to_symbol2t(*base).thename == to_symbol2t(lhs).thename &&
         to_symbol2t(*base).level1_num == to_symbol2t(lhs).level1_num;
}

void goto_symext::phi_function(const statet::merge_statet &merge_state)
{
  if (merge_state.guard.is_false() && cur_state->guard.is_false())
    return;

  const auto &variables = cur_state->level2.current_names;
  const auto &merge_variables = merge_state.level2.current_names;

  guard2tc tmp_guard;
  expr2tc merged_guard;
  if (!cur_state->guard.is_false() && !merge_state.guard.is_false())
  {
    tmp_guard = merge_state.guard;

    // this gets the diff between the guards
    tmp_guard -= cur_state->guard;

    merged_guard = tmp_guard.as_expr();
  }

  // Only the names whose SSA record differs between the two paths need a
  // phi. Structurally diff the two persistent maps to visit exactly those
  // (O(divergence)) rather than every tracked name. An SSA name on only one
  // path — added() (merge only) or removed() (this path only) — gets no phi.
  phi_recordst changed;
  variables.diff(
    merge_variables,
    [](const auto &) {},
    [](const auto &) {},
    [&](const auto &cur_kv, const auto &merge_kv) {
      // A differing assignment counter marks a name as needing a phi.
      if (cur_kv.second.count != merge_kv.second.count)
        changed.emplace_back(cur_kv.first, cur_kv.first);
    });
  collect_l1_phis(cur_state->top().level1, merge_state, changed);

  for (const auto &[variable, merge_variable] : changed)
  {
    if (variable.base_name == guard_identifier_s)
      continue; // just a guard

    if (has_prefix(variable.base_name.as_string(), "symex::invalid_object"))
      continue;

    // changed!
    const symbolt &symbol = *ns.lookup(variable.base_name);

    type2tc type = migrate_symbol_type(symbol);

    expr2tc cur_state_rhs = symbol2tc(type, symbol.id);
    renaming::level2t::rename_to_record(cur_state_rhs, variable);

    expr2tc merge_state_rhs = symbol2tc(type, symbol.id);
    renaming::level2t::rename_to_record(merge_state_rhs, merge_variable);

    // Semi-manually rename these symbols: we may be referring to an l1
    // variable not in the current scope, thus we need to directly specify
    // which l1 variable we're dealing with.
    merge_state.level2.rename(merge_state_rhs);
    cur_state->level2.rename(cur_state_rhs);

    expr2tc rhs;
    cur_state->rename_type(merge_state_rhs);
    cur_state->rename_type(cur_state_rhs);
    if (cur_state->guard.is_false())
      rhs = merge_state_rhs;
    else if (merge_state.guard.is_false())
      rhs = cur_state_rhs;
    else
    {
      // The guard and the arms are done, so only the new node is left.
      rhs = if2tc(type, merged_guard, merge_state_rhs, cur_state_rhs);
      if (expr2tc folded = rhs->do_simplify(); !is_nil_expr(folded))
        rhs = folded;
      cur_state->rename_own_type(rhs);
    }

    expr2tc lhs = symbol2tc(type, symbol.id);
    expr2tc new_lhs = lhs;

    // Again, specify which l1 data object we're going to make the assignment
    // to.
    renaming::level2t::rename_to_record(new_lhs, variable);

    cur_state->rename_type(new_lhs);
    // merge_value_sets adds the merged path's entries for the object.
    const bool own_chain = art1 && !art1->split_structs.empty() &&
                           chain_over_own_name(merge_state_rhs, new_lhs);
    cur_state->assignment(new_lhs, rhs, !own_chain);

    target->assignment(
      gen_true_expr(),
      new_lhs,
      lhs,
      rhs,
      expr2tc(),
      cur_state->source,
      cur_state->gen_stack_trace(),
      true,
      first_loop,
      expr2tc());
  }
}

void goto_symext::loop_bound_exceeded(const expr2tc &guard)
{
  record_base_case_cut(cur_state->source.pc->loop_number);
  record_base_case_inside_loop(guard);

  if (
    partial_loops && !config.options.get_bool_option("termination") &&
    !cur_state->source.pc->exits_at_bound)
    return;

  unsigned loop_number = cur_state->source.pc->loop_number;

  expr2tc negated_cond = guard;
  make_not(negated_cond);

  auto assume_loop_exit = [&]() {
    expr2tc guarded_expr = negated_cond;
    cur_state->guard.guard_expr(guarded_expr);
    guard_by_interleaving(guarded_expr);
    target->assumption(
      cur_state->guard.as_expr(), guarded_expr, cur_state->source, first_loop);
  };

  if (!no_unwinding_assertions)
  {
    // generate unwinding assertion
    claim(negated_cond, "unwinding assertion loop " + i2string(loop_number));

    // The cut path must stay dead after the callee returns (issue #11263).
    // An assumption after the claim does that without keeping the narrowed
    // guard in every caller. Under --partial-order an assumption would also
    // prune threads that run earlier, so the frame keeps the guard instead.
    if (options.get_bool_option("partial-order"))
    {
      if (options.get_bool_option("deadlock-check"))
        halt_thread_at_bound(guard);
      else if (!cur_state->call_stack.empty())
        cur_state->top().halted = true;
    }
    else if (!cur_state->guard.is_false())
      assume_loop_exit();
  }
  else
  {
    // Nothing will flag this truncation to the user: the assumption below
    // silently prunes the rest of the loop. Record it so a coverage run can
    // say its percentages are lower bounds (issue #6387).
    note_bounded_loop_truncation();

    // generate unwinding assumption, unless we permit partial loops
    if (!halt_thread_at_bound(guard))
      assume_loop_exit();

    // This assumption SILENTLY discards every path that needed one more
    // iteration -- there is no unwinding assertion to flag it, so a run
    // whose harness is starved by the bound still ends in "VERIFICATION
    // SUCCESSFUL" (and, in coverage mode, 0%). Record the loop so
    // report_coverage can say the numbers are a lower bound and name the
    // loops responsible. See report_coverage() in src/esbmc/bmc.cpp.
    {
      std::ostringstream oss;
      oss << "loop " << loop_number << " at " << cur_state->source.pc->location;
      std::lock_guard<std::mutex> lk(goto_functionst::truncated_loops_mutex);
      goto_functionst::truncated_loops.insert(oss.str());
    }
  }

  // add to state guard to prevent further assignments
  cur_state->guard.add(negated_cond);
}

BigInt goto_symext::loop_unwind_bound(unsigned id)
{
  BigInt bound = max_unwind;

  // Check for function-specific unwind bound
  if (loop_id_to_func_index.count(id) != 0)
  {
    const auto &[func_name, loop_index] = loop_id_to_func_index[id];
    auto unwind_key = std::make_pair(func_name, loop_index);
    if (unwind_func_set.count(unwind_key) != 0)
      bound = unwind_func_set[unwind_key];
  }

  // Loop-specific bound overrides function-specific bound
  if (unwind_set.count(id) != 0)
    bound = unwind_set[id];

  return bound;
}

bool goto_symext::get_unwind(
  const symex_targett::sourcet &source,
  const BigInt &unwind,
  const expr2tc &back_guard)
{
  const BigInt this_loop_max_unwind = loop_unwind_bound(source.pc->loop_number);

  bool stop_unwind =
    this_loop_max_unwind != 0 && unwind >= this_loop_max_unwind;
  if (match_loop && unwind_set.empty() && unwind_func_set.empty())
  {
    if (unwind == 1 && source.pc->loop_number == replay_loop)
      replay_until = 0;
    if (unwind == this_loop_max_unwind)
    {
      // Induction still needs the cut at the original bound.
      record_base_case_cut(source.pc->loop_number);
      const auto until =
        match_loop(*cur_state, *target, back_guard, unwind.to_uint64());
      if (until)
      {
        replay_loop = source.pc->loop_number;
        replay_until = until;
      }
    }
    if (source.pc->loop_number == replay_loop && unwind < replay_until)
      stop_unwind = false;
  }
  if (!options.get_bool_option("quiet"))
  {
    log_status(
      "{} loop {} iteration {}   {}",
      stop_unwind ? "Not unwinding" : "Unwinding",
      i2string(cur_state->source.pc->loop_number),
      integer2string(unwind),
      cur_state->source.pc->location);
  }

  return stop_unwind;
}
