#include <esbmc/bmc.h>
#include <goto-programs/goto_loops.h>
#include <solvers/smt/smt_conv.h>
#include <transition-system/transition_system.h>
#include <limits>

namespace
{
using checkpointt = bmct::checkpointt;
using suffixt = bmct::induction_suffixt;

bool select_loop(
  goto_functionst &functions,
  goto_symex_statet &state,
  suffixt &suffix)
{
  const auto &name = state.top().function_identifier;
  auto fit = functions.function_map.find(name);
  // Only analyse a single back edge to this non-jump head. This also
  // prevents goto_loopst from rewriting self-loops during execution.
  const goto_programt::instructiont *head = nullptr;
  if (fit != functions.function_map.end())
    for (const auto &insn : fit->second.body.instructions)
    {
      if (!insn.is_backwards_goto())
        continue;
      if (head)
        return false;
      head = &*insn.targets.front();
    }
  if (head != &*state.source.pc)
    return false;

  goto_loopst loops(name, functions, fit->second);
  const auto &loop = loops.get_loops().front();
  auto vars = loop.get_modified_loop_vars();
  if (vars.empty())
    return false;
  const auto &inputs = loop.get_unmodified_loop_vars();
  vars.insert(inputs.begin(), inputs.end());
  for (const auto &var : vars)
    if (!is_symbol2t(var) || !(is_bv_type(var) || is_bool_type(var->type)))
      return false;
  suffix.variables.assign(vars.begin(), vars.end());
  suffix.head = &*state.source.pc;
  suffix.context = state.instance_key();
  return true;
}

checkpointt snapshot(
  goto_symex_statet &state,
  const symex_target_equationt &eq,
  const suffixt &suffix,
  uint64_t iteration)
{
  checkpointt mark{
    eq.SSA_steps.size(), iteration, state.guard.as_expr(), suffix.variables};
  for (auto &value : mark.values)
    state.rename(value);
  return mark;
}

void record_checkpoint(
  goto_functionst &functions,
  goto_symex_statet &state,
  const symex_targett &target,
  suffixt &suffix,
  std::vector<checkpointt> &marks)
{
  const auto &pc = *state.source.pc;
  if (!pc.loop_number || pc.is_backwards_goto() || state.guard.is_false())
    return;
  const auto it = state.loop_iterations.find(pc.loop_number);
  const uint64_t iteration =
    it == state.loop_iterations.end() ? 0 : it->second.to_uint64();
  if (!suffix.head && (iteration || !select_loop(functions, state, suffix)))
    return;
  if (suffix.head != &pc)
    return;
  if (!iteration)
  {
    marks.clear();
    if (suffix.context != state.instance_key())
      return;
  }
  if (iteration == marks.size())
    marks.push_back(snapshot(
      state,
      dynamic_cast<const symex_target_equationt &>(target),
      suffix,
      iteration));
}

// Prefix and suffix use independent SSA counters. Reuse the DAG renamer
// without extracting a transition system or adding a symbolic PC.
void separate_ssa_names(suffixt &suffix)
{
  transition_systemt scope;
  transition_systemt::step_localt symbols;
  std::unordered_set<const expr2t *> seen;
  collect_symbols(suffix.violation, symbols, seen);
  for (const auto &mark : suffix.states)
  {
    collect_symbols(mark.guard, symbols, seen);
    for (const auto &value : mark.values)
      collect_symbols(value, symbols, seen);
  }
  scope.set_step_local(std::move(symbols));
  ts_step_renamert rename(scope, 0);
  suffix.violation = rename(suffix.violation);
  for (auto &mark : suffix.states)
  {
    mark.guard = rename(mark.guard);
    for (auto &value : mark.values)
      value = rename(value);
  }
}
} // namespace

void bmct::setup_bidirectional()
{
  if (
    !options.get_bool_option("bidirectional") ||
    !options.get_bool_option("k-induction") ||
    options.get_bool_option("multi-property") ||
    options.get_bool_option("schedule") ||
    options.get_bool_option("partial-order") ||
    options.get_bool_option("smt-during-symex") ||
    effective_solver_name(options) == "smtlib")
    return;

  const bool backward = options.get_bool_option("inductive-step");
  if (!backward && (!options.get_bool_option("base-case") || !suffix.head))
    return;
  auto &executor = symex->get_cur_state();
  executor.mark_loop =
    [this, backward](goto_symex_statet &state, const symex_targett &target) {
      record_checkpoint(
        symex->goto_functions,
        state,
        target,
        suffix,
        backward ? suffix.states : forward_states);
    };
  if (!backward)
    executor.match_loop = [this](
                            goto_symex_statet &state,
                            const symex_targett &target,
                            const expr2tc &guard,
                            uint64_t bound) {
      return match_suffix(
        state,
        dynamic_cast<const symex_target_equationt &>(target),
        guard,
        bound);
    };
}

void bmct::bidirectional_search(
  smt_convt &solver,
  const symex_target_equationt &eq)
{
  if (
    !options.get_bool_option("inductive-step") || suffix.states.empty() ||
    !solver.has_model())
    return;

  std::vector<expr2tc> constraints;
  size_t position = 0;
  for (const auto &step : eq.SSA_steps)
  {
    ++position;
    if (step.ignore)
      continue;
    if (step.is_assignment())
      constraints.push_back(step.cond);
    if (
      !step.is_assert() || is_nil_expr(step.cond_expr) ||
      !solver.l_get(step.cond_expr).is_false())
      continue;
    if (
      step.loop_number != suffix.head->loop_number ||
      position <= suffix.states.front().position)
      return;

    // cond_expr already guards the claim by the assumptions up to this
    // point. Never include the unwinding assumption after the failure.
    constraints.push_back(not2tc(step.cond_expr));
    while (suffix.states.back().position >= position)
      suffix.states.pop_back();

    suffix.violation = conjunction(std::move(constraints));
    separate_ssa_names(suffix);
    return;
  }
}

namespace
{
struct candidatet
{
  uint64_t iteration;
  uint64_t length;
  const symex_target_equationt::SSA_stept *query;
};

candidatet add_intersection(
  symex_target_equationt &probe,
  const symex_targett::sourcet &source,
  const checkpointt &prefix,
  const checkpointt &back,
  uint64_t length)
{
  std::vector<expr2tc> terms{prefix.guard, back.guard};
  for (size_t i = 0; i < prefix.values.size(); ++i)
    terms.push_back(equality2tc(prefix.values[i], back.values[i]));
  const auto match = conjunction(std::move(terms));
  probe.assertion(
    prefix.guard,
    not2tc(match),
    match,
    "",
    {},
    source,
    source.pc->loop_number,
    {},
    {});
  return {prefix.iteration, length - back.iteration, &probe.SSA_steps.back()};
}
} // namespace

uint64_t bmct::match_suffix(
  goto_symex_statet &state,
  const symex_target_equationt &eq,
  const expr2tc &guard,
  uint64_t bound)
{
  if (
    &*state.source.pc->targets.front() != suffix.head ||
    forward_states.size() != bound ||
    bound > std::numeric_limits<uint64_t>::max() - suffix.states.size())
    return 0;

  auto last = snapshot(state, eq, suffix, bound);
  last.guard = and2tc(last.guard, guard);
  forward_states.push_back(std::move(last));

  // Each private query assertion sees only assumptions before its mark.
  // The program equation and its property table remain untouched.
  symex_target_equationt probe(ns);
  auto step = eq.SSA_steps.begin();
  size_t position = 0;
  std::vector<candidatet> candidates;
  const auto length = suffix.states.size();
  for (const auto &prefix : forward_states)
  {
    if (prefix.iteration + length <= bound)
      continue;
    while (position < prefix.position)
    {
      if (step->is_assignment() || step->is_assume())
        probe.SSA_steps.push_back(*step);
      ++step;
      ++position;
    }
    candidates.push_back(add_intersection(
      probe, state.source, prefix, suffix.states.front(), length));
  }
  // Check both frontiers in one query, without forming the Cartesian product.
  for (size_t i = 1; i < length; ++i)
    candidates.push_back(add_intersection(
      probe, state.source, forward_states.back(), suffix.states[i], length));

  std::unique_ptr<smt_convt> solver(create_solver("", ns, options));
  probe.convert(*solver);
  solver->assert_expr(suffix.violation);
  if (solver->dec_solve() == P_SATISFIABLE && solver->has_model())
  {
    for (const auto &[iteration, remaining, candidate] : candidates)
    {
      if (!solver->l_get(candidate->cond_expr).is_false())
        continue;
      log_status(
        "Bi-KIND: replaying {} iterations from loop {} iteration {}",
        remaining,
        suffix.head->loop_number,
        iteration);
      return iteration + remaining;
    }
  }
  return 0;
}
