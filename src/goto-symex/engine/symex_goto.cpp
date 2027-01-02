#include <algorithm>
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

/// Whether @p expr is a constant, a (possibly typecast) SSA symbol, or an
/// operation over these. Such a value does not change after the assignments of
/// its operands, so it can stand for a symbol defined as it. The operations
/// cover the operand split `m = (mn >> 4) & 0x0F`, which a caller and a callee
/// may both derive from one byte: without them the callee's range checks fork
/// again. They are restricted to bitvectors and Booleans because the
/// unrestricted form gave wrong FAILED verdicts on the DebugOpt CI legs (cuda
/// 003/024, python github_2937); pointer arithmetic is the suspected cause.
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

/// Whether @p value is a constant, a cast of a condition, or a `?:` over them.
static bool is_choice_of_constants(const expr2tc &value)
{
  if (is_if2t(value))
    return is_choice_of_constants(to_if2t(value).true_value) &&
           is_choice_of_constants(to_if2t(value).false_value);
  return is_constant_int2t(value) ||
         (is_typecast2t(value) && is_bool_type(to_typecast2t(value).from));
}

/// @p choice with each of its constants replaced by @p result of it, as a `?:`
/// of @p type, or what that amounts to; nil if @p result gives nil for one.
static expr2tc map_choice(
  const type2tc &type,
  const expr2tc &choice,
  const std::function<expr2tc(const expr2tc &)> &result)
{
  const bool held = is_typecast2t(choice);
  if (!held && !is_if2t(choice))
    return result(choice);
  const expr2tc &cond =
    held ? to_typecast2t(choice).from : to_if2t(choice).cond;
  expr2tc a = map_choice(
    type, held ? gen_one(choice->type) : to_if2t(choice).true_value, result);
  const expr2tc b = map_choice(
    type, held ? gen_zero(choice->type) : to_if2t(choice).false_value, result);
  if (is_nil_expr(a) || is_nil_expr(b))
    return expr2tc();
  if (a == b)
    return a;
  // The form the simplifier gives `c ? 1 : 0`.
  if (a == gen_one(type) && b == gen_zero(type))
    return is_bool_type(type) ? cond : typecast2tc(type, cond);
  return if2tc(type, cond, a, b);
}

/// The constant that @p op, whose other operands are constants, folds to with
/// @p value as its operand number @p at; nil if it does not fold.
static expr2tc fold_with_operand(expr2tc op, size_t at, const expr2tc &value)
{
  size_t n = 0;
  op->Foreach_operand([&n, at, &value](expr2tc &e) {
    if (n++ == at)
      e = value;
  });
  simplify(op);
  return is_constant_expr(op) ? op : expr2tc();
}

/// Whether @p type is a signed bit, whose true value is -1, but 1 under --ir.
static bool is_signed_bit(const type2tc &type)
{
  return is_signedbv_type(type) && type->get_width() == 1;
}

/// The operand of @p op that is a choice of constants, and its number @p at;
/// null unless all the other operands are constants.
static const expr2tc *choice_operand(const expr2tc &op, size_t &at)
{
  const expr2tc *choice = nullptr;
  size_t n = 0;
  size_t variable = 0;
  op->foreach_operand([&](const expr2tc &e) {
    // The other operand of a cast is its rounding mode.
    const bool constant = !is_nil_expr(e) && is_constant_int2t(e);
    if (!constant && (!is_typecast2t(op) || n == 0))
    {
      choice = &e;
      at = n;
      ++variable;
    }
    ++n;
  });
  const bool found = variable == 1 && !is_nil_expr(*choice) &&
                     is_bv_type(*choice) && !is_signed_bit((*choice)->type) &&
                     is_choice_of_constants(*choice);
  return found ? choice : nullptr;
}

/// A cast of a choice of constants, or arithmetic on one and constants, or an
/// ordered comparison of one with a constant, as a choice of the results, which
/// is what the simplifier reads bounds from; nil for anything else.
static expr2tc fold_into_choice(const expr2tc &op)
{
  switch (op->expr_id)
  {
  case expr2t::lessthanequal_id:
  case expr2t::greaterthanequal_id:
  case expr2t::lessthan_id:
  case expr2t::greaterthan_id:
    break;
  case expr2t::if_id:
    return expr2tc();
  default:
    if (!is_bv_type(op) || is_signed_bit(op->type))
      return expr2tc();
  }
  size_t at = 0;
  const expr2tc *choice = choice_operand(op, at);
  if (!choice)
    return expr2tc();
  return map_choice(op->type, *choice, [&op, at](const expr2tc &value) {
    return fold_with_operand(op, at, value);
  });
}

/// The comparisons of one choice of constants with constants that hold
/// together.
struct choice_testst
{
  struct testt
  {
    expr2tc comparison;
    size_t at;
    bool holds;
  };
  expr2tc choice;
  std::vector<testt> tests;
};

/// Add to @p all each test of a choice that follows from @p cond being
/// @p holds.
static void collect_choice_tests(
  const expr2tc &cond,
  bool holds,
  std::vector<choice_testst> &all)
{
  if (is_not2t(cond))
    collect_choice_tests(to_not2t(cond).value, !holds, all);
  else if (holds ? is_and2t(cond) : is_or2t(cond))
  {
    collect_choice_tests(*cond->get_sub_expr(0), holds, all);
    collect_choice_tests(*cond->get_sub_expr(1), holds, all);
  }
  if (!is_comparison_expr(cond))
    return;
  size_t at = 0;
  const expr2tc *choice = choice_operand(cond, at);
  if (!choice)
    return;
  auto same = std::ranges::find(all, *choice, &choice_testst::choice);
  if (same == all.end())
    same = all.insert(same, {*choice, {}});
  same->tests.push_back({cond, at, holds});
}

/// The condition that all of @p tests hold; nil if one does not fold.
static expr2tc join_choice_tests(const choice_testst &tests)
{
  return map_choice(
    get_bool_type(), tests.choice, [&tests](const expr2tc &value) {
      for (const auto &test : tests.tests)
      {
        const expr2tc result =
          fold_with_operand(test.comparison, test.at, value);
        if (is_nil_expr(result))
          return expr2tc();
        if (is_true(result) != test.holds)
          return gen_false_expr();
      }
      return gen_true_expr();
    });
}

simplify_assumptions::sourcet goto_symext::path_conditions() const
{
  return [this](const simplify_assumptions::visitort &visit) {
    std::vector<choice_testst> tests;
    for_each_path_condition([this, &visit, &tests](const expr2tc &cond) {
      expr2tc canonical = cond;
      chase_copies(canonical);
      visit(canonical);
      collect_choice_tests(canonical, true, tests);
      if (fold_choice_tests(canonical))
        visit(canonical);
    });
    // Two tests can bound an index that neither bounds alone.
    for (const choice_testst &same : tests)
      if (same.tests.size() > 1)
        if (const expr2tc joined = join_choice_tests(same))
          visit(joined);
  };
}

bool goto_symext::fold_choice_tests(expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;
  bool changed = false;
  expr->Foreach_operand(
    [&changed](expr2tc &e) { changed |= fold_choice_tests(e); });
  if (!is_bool_type(expr))
    return changed;
  if (const expr2tc folded = fold_into_choice(expr))
  {
    expr = folded;
    return true;
  }
  return changed;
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
  // A test of a choice stays: it also bounds what the choice is assigned to.
  if (is_bool_type(expr))
    return changed;
  if (const expr2tc folded = fold_into_choice(expr))
  {
    expr = folded;
    return true;
  }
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

  // Anything else, such as the ite of a guarded assignment, is no stable name
  // for one value. Constant propagation already inlines constants.
  if (!is_stable_value(rhs) || is_constant_expr(rhs))
    return;

  // Resolve the chain now, so that one pass suffices later. If the result is
  // oversized keep the rhs itself, unless that is oversized too.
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

void goto_symext::record_phi_definition(
  const expr2tc &renamed_lhs,
  const expr2tc &rhs)
{
  size_t budget = max_copy_definition_nodes;
  expr2tc value = rhs;
  if (is_bool_type(rhs))
    value = expand_guard_symbols(rhs, budget);
  else if (!is_bv_type(rhs))
    return;
  else if (is_if2t(rhs))
  {
    if2t &choice = to_if2t(value);
    chase_copies(choice.true_value);
    chase_copies(choice.false_value);
    if (!is_choice_of_constants(value))
      return;
    choice.cond = expand_guard_symbols(choice.cond, budget);
  }
  else if (is_typecast2t(rhs) && is_bool_type(to_typecast2t(rhs).from))
  {
    // `c ? 1 : 0` is simplified to this.
    expr2tc &from = to_typecast2t(value).from;
    from = expand_guard_symbols(from, budget);
  }
  else
    return;
  record_copy_definition(renamed_lhs, value);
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
  // A phi folded to a negation of its guard is not simplified further.
  if (negated && is_not2t(leaf))
    return expand_guard_symbols(to_not2t(leaf).value, budget);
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
  constexpr size_t max_scanned = 32;
  constexpr size_t max_expanded = 256;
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

/// Whether the path guard already decides @p new_guard: TV_TRUE if a conjunct
/// matches it, TV_FALSE if one matches its negation, else TV_UNKNOWN. A
/// conjunct is usually a guard symbol, possibly negated. Renaming does not
/// expand an L2 symbol, so guard_definitions gives the condition it stands for.
/// Different scopes name the same value by different symbols, so both sides
/// have their copies resolved before they are compared structurally. The
/// rewritten forms never reach the SSA equation.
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

  // Do not fork a branch that the path guard already decides: a callee's check
  // `x < 0` after the caller's `if (x >= 0) return` would make symex explore a
  // contradictory region.
  const tvt::tv_enumt path_decides =
    path_guard_decides(new_guard, new_guard_false, new_guard_true);
  new_guard_true |= path_decides == tvt::TV_TRUE;
  new_guard_false |= path_decides == tvt::TV_FALSE;

  // Claim each such decision, so that a wrong one fails with a trace even where
  // the verdict would not change.
  if (
    path_decides != tvt::TV_UNKNOWN &&
    options.get_bool_option("check-guard-subsumption"))
    claim(
      path_decides == tvt::TV_TRUE ? new_guard : not2tc(new_guard),
      "path-guard subsumption decision holds");

  // new_guard_false: the branch is not taken or the path is dead.
  // new_guard_true: it is always taken.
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
      // Neither G nor !G is satisfiable: the path assumptions contradict each
      // other, so the path is dead (as in is_assume_false).
      cur_state->guard.make_false();
      new_guard_false = true;
    }
  }

  goto_programt::const_targett goto_target = instruction.targets.front();

  bool forward =
    cur_state->source.pc->location_number < goto_target->location_number;

  // --interval-symex-guard, on by default. Act only on a guard that is provably
  // true. Acting on a false one would leave the branch condition out of the
  // path condition, and the solver could then pick values outside the loop's
  // range and give a false alarm. Only loop GOTOs qualify: the branches of an
  // if share one interval domain, so its values may be stale there.
  // eval_boolean_expression returns TV_UNKNOWN for a guard with a
  // floating-point operand. The option is checked because
  // --interval-symex-assert also creates the domain.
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
    !options.get_option("witness-output-yaml").empty() && forward &&
    !is_constant(old_guard) && !(old_not && is_constant(old_not->value)))
  {
    // Make cond=true mean that the branch body was reached. This holds for
    // `IF !cond GOTO skip`; optimize_guarded_gotos produces
    // `IF cond GOTO target`, with the opposite sense.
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
    if (instruction.is_backwards_goto())
    {
      cur_state->top().unwinds.erase(instruction.loop_number);

      if (instruction.loop_number == first_loop)
        first_loop = 0;
    }

    cur_state->source.pc++;
    return;
  }

  assert(!instruction.targets.empty());

  if (instruction.targets.size() != 1)
    throw "no support for non-deterministic gotos";

  if (!forward)
  {
    // A self-loop `A: IF cond GOTO A` never changes its guard, so it exits at
    // once or spins forever, and assuming the exit condition cuts the path that
    // spins. This is sound for reachability but hides non-termination, so under
    // --termination unwind it as any loop: loop_bound_exceeded then signals
    // that it never exits (#4426).
    if (
      goto_target == cur_state->source.pc &&
      !config.options.get_bool_option("termination"))
    {
      assert(
        cur_state->source.pc->location_number == goto_target->location_number);

      if (new_guard_true)
        assume(gen_false_expr());
      else
      {
        make_not(new_guard);
        assume(new_guard);
      }

      cur_state->source.pc++;
      return;
    }

    const BigInt unwind = ++cur_state->top().unwinds[instruction.loop_number];

    if (get_unwind(cur_state->source, unwind))
    {
      loop_bound_exceeded(new_guard);

      cur_state->top().unwinds.erase(instruction.loop_number);

      cur_state->source.pc++;

      if (instruction.loop_number == first_loop)
        first_loop = 0;

      return;
    }

    if (new_guard_true)
    {
      cur_state->source.pc = goto_target;
      return;
    }
  }

  goto_programt::const_targett new_state_pc;
  goto_programt::const_targett state_pc;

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

  statet::merge_state_listt &merge_state_list =
    cur_state->top().merge_state_map[new_state_pc];

  merge_state_list.emplace_back(*cur_state);
  record_parked_path(new_state_pc, std::prev(merge_state_list.end()));

  snapshot_interval_domain(merge_state_list.back());
  assume_loop_continues(instruction, old_guard, forward, new_guard_true);

  if (new_guard_true)
  {
    cur_state->guard.make_false();
  }
  else
  {
    statet::merge_statet &new_state = merge_state_list.back();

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

      // assignment() has renamed guard_expr. Remember what it stands for, so
      // that later gotos can resolve path-guard conjuncts to branch conditions.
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
  // Use the guards of unreachable states too, but only where that simplifies
  // the state guard, as when an unwinding bound, a depth limit or an assumption
  // cut the incoming path. It is optional, since the formula already implies
  // that such a guard is false. Both states are used later, so unlike in CBMC
  // their guards must stay intact.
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

  statet::merge_state_mapt::iterator state_map_it =
    frame.merge_state_map.find(cur_state->source.pc);

  if (state_map_it == frame.merge_state_map.end())
    return; // nothing to do

  statet::merge_state_listt &state_list = state_map_it->second;

  for (auto list_it = state_list.rbegin(); list_it != state_list.rend();
       list_it++)
  {
    statet::merge_statet &merge_state = *list_it;

    // Not written to cur_state yet: the merges below read its old guard.
    guard2tc new_guard = merge_state_guards(merge_state, *cur_state);

    if (!merge_state.guard.is_false())
    {
      phi_function(merge_state);

      merge_locality(merge_state);

      merge_value_sets(merge_state);

      merge_interval_domain(merge_state);

      // One count stands for every merged path: the larger is the sound one.
      BigInt &stack_total = cur_state->top().stack_frame_total;
      stack_total = cur_state->guard.is_false()
                      ? merge_state.stack_frame_total
                      : std::max(stack_total, merge_state.stack_frame_total);

      cur_state->num_instructions =
        std::min(cur_state->num_instructions, merge_state.num_instructions);
    }

    cur_state->guard = std::move(new_guard);
  }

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

  // Add the locals that only the merged path has. Both sets descend from the
  // frame at the branch, so the diff visits only what a path declared or
  // retired since. Collect the names first, as inserting would change the set
  // during the diff.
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

    // The conjuncts that this path does not share.
    tmp_guard -= cur_state->guard;

    merged_guard = tmp_guard.as_expr();
  }

  // Only a name whose SSA record differs between the paths needs a phi, and the
  // diff of the two persistent maps visits only those. A name that one path
  // lacks gets none.
  phi_recordst changed;
  variables.diff(
    merge_variables,
    [](const auto &) {},
    [](const auto &) {},
    [&](const auto &cur_kv, const auto &merge_kv) {
      if (cur_kv.second.count != merge_kv.second.count)
        changed.emplace_back(cur_kv.first, cur_kv.first);
    });
  collect_l1_phis(cur_state->top().level1, merge_state, changed);

  for (const auto &[variable, merge_variable] : changed)
  {
    if (variable.base_name == guard_identifier_s)
      continue;

    if (has_prefix(variable.base_name.as_string(), "symex::invalid_object"))
      continue;

    const symbolt &symbol = *ns.lookup(variable.base_name);

    type2tc type = migrate_symbol_type(symbol);

    expr2tc cur_state_rhs = symbol2tc(type, symbol.id);
    renaming::level2t::rename_to_record(cur_state_rhs, variable);

    expr2tc merge_state_rhs = symbol2tc(type, symbol.id);
    renaming::level2t::rename_to_record(merge_state_rhs, merge_variable);

    // Rename to the given L1 instance, which may not be in the current scope.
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

    // Again, name the L1 instance to assign.
    renaming::level2t::rename_to_record(new_lhs, variable);

    cur_state->rename_type(new_lhs);
    // merge_value_sets adds the merged path's entries for the object.
    const bool own_chain = art1 && !art1->split_structs.empty() &&
                           chain_over_own_name(merge_state_rhs, new_lhs);
    cur_state->assignment(new_lhs, rhs, !own_chain);
    record_phi_definition(new_lhs, rhs);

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

  auto assume_loop_exit = [&] {
    expr2tc guarded_expr = negated_cond;
    cur_state->guard.guard_expr(guarded_expr);
    target->assumption(
      cur_state->guard.as_expr(), guarded_expr, cur_state->source, first_loop);
  };

  if (!no_unwinding_assertions)
  {
    claim(negated_cond, "unwinding assertion loop " + i2string(loop_number));

    // The cut path must stay dead after the callee returns (#11263). An
    // assumption after the claim does that without keeping the narrowed guard
    // in every caller. Under --partial-order an assumption would also prune
    // threads that run earlier, so there the frame keeps the guard.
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
    // No claim flags this cut, so record it: a coverage run can then say that
    // its percentages are lower bounds (#6387).
    note_bounded_loop_truncation();

    if (!halt_thread_at_bound(guard))
      assume_loop_exit();

    // Name the loop too: the assumption silently drops every path that needs
    // another iteration, so the run can end in VERIFICATION SUCCESSFUL. See
    // report_truncated_coverage() in src/esbmc/bmc.cpp.
    {
      std::ostringstream oss;
      oss << "loop " << loop_number << " at " << cur_state->source.pc->location;
      std::scoped_lock lk(goto_functionst::truncated_loops_mutex);
      goto_functionst::truncated_loops.insert(oss.str());
    }
  }

  cur_state->guard.add(negated_cond);
}

BigInt goto_symext::loop_unwind_bound(unsigned id)
{
  BigInt bound = max_unwind;

  if (loop_id_to_func_index.contains(id))
  {
    const auto &[func_name, loop_index] = loop_id_to_func_index[id];
    auto unwind_key = std::make_pair(func_name, loop_index);
    if (unwind_func_set.contains(unwind_key))
      bound = unwind_func_set[unwind_key];
  }

  // A loop's own bound overrides that of its function.
  if (unwind_set.contains(id))
    bound = unwind_set[id];

  return bound;
}

bool goto_symext::get_unwind(
  const symex_targett::sourcet &source,
  const BigInt &unwind)
{
  const BigInt this_loop_max_unwind = loop_unwind_bound(source.pc->loop_number);

  bool stop_unwind =
    this_loop_max_unwind != 0 && unwind >= this_loop_max_unwind;
  if (!options.get_bool_option("quiet"))
  {
    log_status(
      "{} loop {} iteration {}   {}",
      stop_unwind ? "Not unwinding" : "Unwinding",
      i2string(cur_state->source.pc->loop_number),
      integer2string(unwind),
      cur_state->source.pc->location);
  }

  // The step starts in a state that enters the loop. Cut after one iteration, a
  // loop tested at its head reaches neither its exit nor the next head, so no
  // claim is left to refute. Other loops are declined too, which costs proofs
  // only. An unwinding assertion, as in extract_transition_system, reports the
  // cut.
  if (inductive_step && no_unwinding_assertions && this_loop_max_unwind == 1)
  {
    log_warning(
      "k-induction needs two iterations of every loop. "
      "Disabling inductive step");
    options.set_option("disable-inductive-step", true);
    throw inductive_step_disabled_exceptiont("loop bounded to one iteration");
  }

  return stop_unwind;
}
