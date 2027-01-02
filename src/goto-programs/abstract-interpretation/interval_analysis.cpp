/// \file
/// Interval Analysis

#include <goto-programs/abstract-interpretation/interval_bound_checks.h>
#include "interval_analysis.h"
#include <goto-programs/abstract-interpretation/interval_analysis.h>
#include <goto-programs/abstract-interpretation/interval_domain.h>
#include <unordered_set>
#include <util/base/prefix.h>
#include <goto-programs/goto_loops.h>
#include <util/base/time_stopping.h>

template <class Interval>
inline void optimize_expr_interval(expr2tc &expr, const interval_domaint &state)
{
  // Only integers for now (more implementation is needed for floats)
  if (!(is_signedbv_type(expr->type) || is_unsignedbv_type(expr->type) ||
        is_bool_type(expr->type)))
    return;

  // Forward Analysis
  auto interval = state.get_interval<Interval>(expr);

  // Singleton Propagation
  if (interval.singleton() && is_bv_type(expr))
  {
    // Right now we can only do that for bitvectors
    expr = state.make_expression_value<Interval>(interval, expr->type, true);
    return;
  }

  // Boolean intervals
  if (is_bool_type(expr))
  {
    // Expression is always true
    if (!interval.contains(0))
    {
      expr = gen_true_expr();
      return;
    }

    // interval is [0,0] which is always false
    if (interval.singleton())
    {
      expr = gen_false_expr();
      return;
    }
  }
}

/// Whether goto_check would check arithmetic in \p expr for overflow.
static bool has_checked_arithmetic(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;
  switch (expr->expr_id)
  {
  case expr2t::add_id:
  case expr2t::sub_id:
  case expr2t::mul_id:
  case expr2t::div_id:
  case expr2t::modulus_id:
  case expr2t::neg_id:
  case expr2t::abs_id:
  case expr2t::shl_id:
  case expr2t::ashr_id:
  case expr2t::lshr_id:
    return true;
  default:
    break;
  }
  bool found = false;
  expr->foreach_operand(
    [&found](const expr2tc &e) { found = found || has_checked_arithmetic(e); });
  return found;
}

static void optimize_expression(expr2tc &expr, const interval_domaint &state)
{
  // Preconditions
  if (is_nil_expr(expr))
    return;

  // We can't simplify addr-of sub-expr.
  // int x = 3; int *ptr = &x; would become int x = 3; int *ptr = &3;
  if (is_address_of2t(expr))
    return;

  // The bound variable shares the symbol of a program variable, whose interval
  // says nothing about the values the quantifier ranges over.
  if (is_forall2t(expr) || is_exists2t(expr))
    return;

  // We can't replace the target of an assignment.
  // int x = 3; x = 4; would become int x = 3; 3 = 4;
  if (is_code_assign2t(expr))
  {
    optimize_expression(to_code_assign2t(expr).source, state);
    return;
  }

  // Function calls might have an implicit assignment
  if (is_code_function_call2t(expr))
  {
    optimize_expression(to_code_function_call2t(expr).function, state);
    for (auto &x : to_code_function_call2t(expr).operands)
      optimize_expression(x, state);
    return;
  }

  // An overflow2t requires its operand to remain a binary arithmetic operation
  // (add/sub/mul/...). Collapsing a singleton operand into a constant breaks
  // both backmigration (migrate.cpp) and SMT overflow encoding, which read the
  // operand's two sub-expressions. Optimise only the arithmetic operands'
  // leaves; keep the operation node intact. (Mirrors gcse.cpp.)
  if (is_overflow2t(expr))
  {
    to_overflow2t(expr).operand->Foreach_operand(
      [&state](expr2tc &e) { optimize_expression(e, state); });
    return;
  }

  // goto_check adds its overflow claims after this pass, on the arithmetic
  // itself: folding an expression that contains it would drop the claim.
  if (interval_domaint::keep_checked_arithmetic && has_checked_arithmetic(expr))
  {
    expr->Foreach_operand(
      [&state](expr2tc &e) { optimize_expression(e, state); });
    return;
  }

  if (interval_domaint::enable_wrapped_intervals)
    optimize_expr_interval<wrapped_interval>(expr, state);
  else
    optimize_expr_interval<interval_domaint::integer_intervalt>(expr, state);

  // Try sub-expressions
  expr->Foreach_operand(
    [&state](expr2tc &e) -> void { optimize_expression(e, state); });
  simplify(expr);
}

void optimize_function(
  const ait<interval_domaint> &interval_analysis,
  goto_functiont &goto_function,
  bool preserve_branching)
{
  // Inline optimizations
  Forall_goto_program_instructions (i_it, goto_function.body)
  {
    const interval_domaint &d = interval_analysis[i_it];

    // Singleton Propagation
    optimize_expression(i_it->code, d);
    // Replay needs the source branch even when its direction is known.
    if (!preserve_branching || !i_it->is_goto())
      optimize_expression(i_it->guard, d);
  }
}

/// The guards of the ASSUMEs that state \p bounds: one for all of them, or one
/// each when --check-interval-bounds may have to drop some.
static std::vector<expr2tc>
assumption_guards(const std::vector<expr2tc> &bounds)
{
  if (bounds.empty() || config.options.get_bool_option("check-interval-bounds"))
    return bounds;
  return {conjunction(bounds)};
}

/// Marks \p instruction as the ASSUME of a bound for --check-interval-bounds.
static void mark_bound(goto_programt::instructiont &instruction)
{
  if (config.options.get_bool_option("check-interval-bounds"))
    instruction.location.comment(interval_bound_comment);
}

/*
 * Instrument an assume containing all the restriction for the set of symbols
 */
inline void instrument_symbol_constraints(
  const ait<interval_domaint> &interval_analysis,
  std::unordered_set<expr2tc, irep2_hash> symbols,
  goto_programt::instructionst::iterator &it,
  goto_functiont &goto_function)
{
  std::vector<expr2tc> symbol_constraints;
  auto state_iterator = interval_analysis.state_map.find(it);
  // We may be trying to instrument an unreachable state
  if (state_iterator == interval_analysis.state_map.end())
    return;
  const interval_domaint &d = state_iterator->second;
  for (const auto &symbol_expr : symbols)
  {
    expr2tc tmp = d.make_expression(symbol_expr);
    if (!is_true(tmp))
      symbol_constraints.push_back(tmp);
  }

  if (symbol_constraints.empty())
    return;
  const auto at = it++;
  for (const expr2tc &guard : assumption_guards(symbol_constraints))
  {
    goto_programt::instructiont instruction;
    instruction.make_assumption(guard);
    instruction.inductive_step_instruction = config.options.is_kind();
    instruction.location = at->location;
    mark_bound(instruction);
    instruction.function = at->function;
    goto_function.body.insert_swap(at, instruction);
  }
}

/**
 * Instrument loops with all variables that are affected by it (not only the
 * guards)
 *
 * Before:
 * before-loop
 * 1 : IF !(COND == 0) GOTO 2
 * X = Y // X changes and Y is read-only
 * ...
 * GOTO 1
 * 2: after-loop
 *
 * After:
 * before-loop
 * ASSUME (COND >= some_value && ... && Y <= some_value2)
 * 1: IF !(COND == 0) GOTO 2
 * X = Y // X changes and Y is read-only
 * ...
 * ASSUME (COND >= some_value && ... && Y <= some_value2)
 * GOTO 1
 * 2: ASSUME (COND >= some_value && ... && Y <= some_value2)
 * after-loop
 */
void instrument_loops(
  const ait<interval_domaint> &interval_analysis,
  goto_functionst &program)
{
  Forall_goto_functions (f_it, program)
  {
    if (!f_it->second.body_available)
      continue;

    auto loop = goto_loopst(f_it->first, program, f_it->second);
    for (const auto &l : loop.get_loops())
    {
      std::unordered_set<expr2tc, irep2_hash> symbols;
      for (const auto &v : l.get_modified_loop_vars())
        symbols.insert(v);

      for (const auto &v : l.get_unmodified_loop_vars())
        symbols.insert(v);

      // The before-loop ASSUME is handled by instrument_loop_bounds_after_kind
      // when k-induction is active (it needs to fire AFTER k-induction's
      // havoc, not before). For non-k-induction modes, the loop_head's
      // forward dataflow already constrains the program; emitting a
      // pre-loop assume there would be redundant.

      // Assume #1: just before the back-edge (last body instruction).
      // Tightens the values flowing back into the next iteration's
      // loop_head. instrument_symbol_constraints advances `it` past the
      // (now shifted) back-edge to the first after-loop instruction.
      auto it = l.get_original_loop_exit();
      instrument_symbol_constraints(
        interval_analysis, symbols, it, f_it->second);
      // Assume #2: at the first after-loop instruction. Tightens
      // downstream code that uses the loop's modified vars.
      instrument_symbol_constraints(
        interval_analysis, symbols, it, f_it->second);
    }
  }
}

/// Find the first instruction at or after \p loop_head that was NOT inserted
/// by k-induction's preamble (havoc + entry-condition assume). For loops
/// whose loop_head pointed at an IF before k-induction ran, this returns
/// the (now shifted) IF; for do-while loops it returns the first real body
/// instruction. Stops at \p loop_exit defensively — every preamble
/// instruction is inside the discovered loop, so we should never reach
/// the back-edge while skipping.
static goto_programt::targett skip_inductive_preamble(
  goto_programt::targett loop_head,
  goto_programt::targett loop_exit)
{
  goto_programt::targett it = loop_head;
  while (it != loop_exit && it->inductive_step_instruction)
    ++it;
  return it;
}

/// RAII guard for the thread_local skip_inductive_step_instructions flag.
/// Saves the prior value and restores it on scope exit, so an exception
/// during the recomputed fixpoint or instrumentation cannot leave the flag
/// stuck and a nested call cannot prematurely clear an outer scope's true.
namespace
{
struct scoped_skip_inductive
{
  const bool prev;
  scoped_skip_inductive()
    : prev(interval_domaint::skip_inductive_step_instructions)
  {
    interval_domaint::skip_inductive_step_instructions = true;
  }
  ~scoped_skip_inductive()
  {
    interval_domaint::skip_inductive_step_instructions = prev;
  }
};
} // namespace

/// The interval state at loop head \p head, or null when it is missing or
/// proves that the loop body is never entered: the exit test, the first
/// instruction from \p head past goto_check's claims, is a forward conditional
/// jump out of the loop (past \p back_edge) whose negated guard is infeasible.
/// Bounding the variables there would contradict k-induction's entry-condition
/// assume and make the inductive step vacuously true.
static const interval_domaint *loop_head_state(
  const ait<interval_domaint> &interval_analysis,
  const goto_programt::targett &head,
  const goto_programt::targett &back_edge)
{
  auto state_iterator = interval_analysis.state_map.find(head);
  if (state_iterator == interval_analysis.state_map.end())
    return nullptr;
  goto_programt::targett test = head;
  while (test != back_edge && test->is_assert())
    ++test;
  const bool exits_loop =
    test->is_goto() && test->targets.size() == 1 &&
    test->targets.front()->location_number > back_edge->location_number;
  if (!exits_loop)
    return &state_iterator->second;
  auto test_state = interval_analysis.state_map.find(test);
  if (test_state == interval_analysis.state_map.end())
    return nullptr;
  interval_domaint entered = test_state->second;
  entered.assume(not2tc(test->guard));
  return entered.is_bottom() ? nullptr : &state_iterator->second;
}

void instrument_loop_bounds_after_kind(
  goto_functionst &goto_functions,
  const namespacet &ns,
  const optionst &options,
  bool continue_past_failed_assertions)
{
  // Recompute the interval fixpoint on the post-k-induction goto-graph.
  // The transparency flag makes the havoc'd assignments and entry-condition
  // assumes no-ops in the transformer, so the state at each loop head
  // matches what it was in the *original* program (before k-induction).
  // goto_check inserts its claims without renumbering, and finding the
  // back-edges below compares location numbers.
  goto_functions.update();
  interval_domaint::set_options(options);
  scoped_skip_inductive _skip_guard;

  ait<interval_domaint> interval_analysis;
  interval_analysis.continue_past_failed_assertions =
    continue_past_failed_assertions;
  interval_analysis(goto_functions, ns);

  Forall_goto_functions (f_it, goto_functions)
  {
    if (!f_it->second.body_available)
      continue;

    // Walk instructions and find each backwards-GOTO directly, rather than
    // using goto_loopst — the modified-vars analysis it performs is not
    // needed here, and rebuilding it on the post-k-induction graph would
    // misclassify k-induction's inserted assigns.
    for (goto_programt::instructionst::iterator b_it =
           f_it->second.body.instructions.begin();
         b_it != f_it->second.body.instructions.end();
         ++b_it)
    {
      if (!b_it->is_backwards_goto())
        continue;
      if (b_it->targets.size() != 1)
        continue;

      goto_programt::targett loop_head = *b_it->targets.begin();
      if (loop_head == b_it)
        continue; // self-loop; already collapsed by goto_loops

      goto_programt::targett insert_pos =
        skip_inductive_preamble(loop_head, b_it);
      if (insert_pos == b_it)
        continue; // every body instruction is inductive-step — degenerate

      // Collect the variables we want to bound: union of modified and
      // referenced symbols in the loop body. Reuse goto_loopst's logic
      // by rebuilding the loop snapshot — but skip its modified-vars
      // walk and instead gather symbols directly from the body
      // instructions we'll bound.
      std::unordered_set<expr2tc, irep2_hash> symbols;
      for (goto_programt::instructionst::iterator body_it = insert_pos;
           body_it != b_it;
           ++body_it)
      {
        if (body_it->inductive_step_instruction)
          continue;
        get_symbols(body_it->code, symbols);
        get_symbols(body_it->guard, symbols);
      }

      // Also collect the targets of k-induction's havoc block, which
      // make_nondet_assign emits *before* loop_head (the back-edge
      // target): a run of `x = NONDET()` inductive_step assigns, one
      // per loop variable INCLUDING those modified only transitively
      // through a callee (e.g. the eca state-machine globals
      // a17/a28/... mutated inside calculate_output, never named
      // textually in main's loop body). These are exactly the havoced
      // variables whose post-havoc value we want to pin to their
      // interval; the textual body scan above misses them because the
      // call site only references the argument, not the callee-modified
      // globals. Without bounding them the inductive step runs from an
      // arbitrary state-machine configuration and finds spurious
      // non-terminating / counterexample states.
      //
      // Walk backward from loop_head over the contiguous run of
      // inductive_step nondet-assigns. Stop at the first instruction
      // that isn't such an assign (or at the function start).
      if (loop_head != f_it->second.body.instructions.begin())
      {
        goto_programt::instructionst::iterator pre_it = loop_head;
        do
        {
          --pre_it;
          if (!pre_it->inductive_step_instruction || !pre_it->is_assign())
            break;
          const code_assign2t &a = to_code_assign2t(pre_it->code);
          // A havoc that applies only when the loop is entered is
          // `x = flag ? NONDET : x` (#10154).
          const expr2tc &source =
            is_if2t(a.source) ? to_if2t(a.source).true_value : a.source;
          if (
            is_symbol2t(a.target) && is_sideeffect2t(source) &&
            to_sideeffect2t(source).kind == sideeffect2t::allockind::nondet)
            symbols.insert(a.target);
        } while (pre_it != f_it->second.body.instructions.begin());
      }
      if (symbols.empty())
        continue;

      // Build the bounds expression at the insert position from the
      // (transparency-aware) interval domain state.
      std::vector<expr2tc> symbol_constraints;
      const interval_domaint *state =
        loop_head_state(interval_analysis, insert_pos, b_it);
      if (!state)
        continue;
      const interval_domaint &d = *state;
      for (const auto &symbol_expr : symbols)
      {
        expr2tc tmp = d.make_expression(symbol_expr);
        if (!is_true(tmp))
          symbol_constraints.push_back(tmp);
      }

      // Insert via insert_swap so any incoming jumps to insert_pos (e.g.
      // the back-edge after k-induction's chain of insert_swaps) are
      // preserved — they will now land on the ASSUME and fall through to
      // the original instruction.
      for (const expr2tc &guard : assumption_guards(symbol_constraints))
      {
        goto_programt::instructiont instruction;
        instruction.make_assumption(guard);
        instruction.inductive_step_instruction = true;
        instruction.location = insert_pos->location;
        // insert_pos may be a goto_check claim, whose description is not ours.
        instruction.location.remove("comment");
        instruction.location.remove("property");
        mark_bound(instruction);
        instruction.function = insert_pos->function;
        f_it->second.body.insert_swap(insert_pos, instruction);
      }
    }
  }

  goto_functions.update();
}

void instrument_intervals(
  const ait<interval_domaint> &interval_analysis,
  goto_functiont &goto_function,
  const INTERVAL_INSTRUMENTATION_MODE instrument_mode)
{
  assert(instrument_mode != INTERVAL_INSTRUMENTATION_MODE::LOOP_MODE);
  if (!goto_function.body_available)
    return;
  std::unordered_set<expr2tc, irep2_hash> function_symbols;
  Forall_goto_program_instructions (i_it, goto_function.body)
  {
    get_symbols(i_it->code, function_symbols);
    get_symbols(i_it->guard, function_symbols);
  }
  Forall_goto_program_instructions (i_it, goto_function.body)
  {
    std::unordered_set<expr2tc, irep2_hash> local_symbols;
    get_symbols(i_it->code, local_symbols);
    get_symbols(i_it->guard, local_symbols);
    switch (instrument_mode)
    {
    case INTERVAL_INSTRUMENTATION_MODE::NO_INSTRUMENTATION:
    case INTERVAL_INSTRUMENTATION_MODE::LOOP_MODE:
      return;
    case INTERVAL_INSTRUMENTATION_MODE::ALL_INSTRUCTIONS_FULL:
      instrument_symbol_constraints(
        interval_analysis, function_symbols, i_it, goto_function);
      break;
    case INTERVAL_INSTRUMENTATION_MODE::ALL_INSTRUCTIONS_LOCAL:
      instrument_symbol_constraints(
        interval_analysis, local_symbols, i_it, goto_function);
      break;
    case INTERVAL_INSTRUMENTATION_MODE::GUARD_INSTRUCTIONS_FULL:
      if (!(i_it->is_goto() || i_it->is_assume() || i_it->is_assert()))
        continue;
      instrument_symbol_constraints(
        interval_analysis, function_symbols, i_it, goto_function);
      break;
    case INTERVAL_INSTRUMENTATION_MODE::GUARD_INSTRUCTIONS_LOCAL:
      if (!(i_it->is_goto() || i_it->is_assume() || i_it->is_assert()))
        continue;
      instrument_symbol_constraints(
        interval_analysis, local_symbols, i_it, goto_function);
      break;
    }
  }
}

void dump_intervals(
  std::ostringstream &out,
  const goto_functiont &goto_function,
  [[maybe_unused]] const ait<interval_domaint> &interval_analysis)
{
  forall_goto_program_instructions (i_it, goto_function.body)
  {
    [[maybe_unused]] auto print_vars = [&out, &i_it](const auto &map) {
      for (const auto &interval : map)
      {
        // "state,line,column,function,var,min,max,bot,top";
        out << fmt::format(
          "{},{},{},{},{},{},{},{},{}\n",
          i_it->location_number,
          i_it->location.line().as_string(),
          i_it->location.column().as_string(),
          i_it->location.function().as_string(),
          interval.first,
          (interval.second.lower ? *interval.second.lower : "-inf"),
          (interval.second.upper ? *interval.second.upper : "inf"),
          interval.second.is_bottom(),
          interval.second.is_top());
      }
    };
  }
}

#include <fstream>

void interval_analysis(
  goto_functionst &goto_functions,
  const namespacet &ns,
  const optionst &options,
  bool continue_past_failed_assertions,
  const INTERVAL_INSTRUMENTATION_MODE instrument_mode)
{
  fine_timet algorithm_start = current_time();
  // TODO: add options for instrumentation mode
  ait<interval_domaint> interval_analysis;
  interval_analysis.continue_past_failed_assertions =
    continue_past_failed_assertions;
  interval_domaint::set_options(options);
  interval_analysis(goto_functions, ns);

  if (options.get_bool_option("interval-analysis-dump"))
  {
    std::ostringstream oss;
    interval_analysis.output(goto_functions, oss);
    log_status("{}", oss.str());
  }

  std::string csv_file = options.get_option("interval-analysis-csv-dump");
  if (!csv_file.empty())
  {
    std::ostringstream oss;
    oss << "state,line,column,function,var,min,max,bot,top\n";
    Forall_goto_functions (f_it, goto_functions)
      dump_intervals(oss, f_it->second, interval_analysis);

    std::ofstream csv(csv_file);
    csv << oss.str();
  }

  const bool preserve_branching =
    options.get_bool_option("validate-violation-witness");
  // Folding an expression to its interval leaves no bound to check.
  if (!options.get_bool_option("check-interval-bounds"))
    Forall_goto_functions (f_it, goto_functions)
      optimize_function(interval_analysis, f_it->second, preserve_branching);

  if (instrument_mode == INTERVAL_INSTRUMENTATION_MODE::LOOP_MODE)
    instrument_loops(interval_analysis, goto_functions);
  else
  {
    Forall_goto_functions (f_it, goto_functions)
    {
      instrument_intervals(interval_analysis, f_it->second, instrument_mode);
    }
  }
  goto_functions.update();

  fine_timet algorithm_stop = current_time();
  log_status(
    "Interval Analysis time: {}s",
    time2string(algorithm_stop - algorithm_start));
}
