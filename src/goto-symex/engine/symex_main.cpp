#include <cassert>
#include <optional>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/state/goto_symex_state.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <goto-symex/equation/symex_target_equation.h>

#include <langapi/language_util.h>

#include <pointer-analysis/value_set_analysis.h>

#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2.h>
#include <util/irep/migrate.h>
#include <util/base/prefix.h>
#include <util/base/filesystem.h>
#include <util/symtab/pretty.h>
#include <util/irep/std_expr.h>
#include <util/base/time_stopping.h>
#include <util/expr/type_byte_size.h>
#include <util/message/message.h>

#include <map>
#include <vector>

bool goto_symext::check_incremental(const expr2tc &expr, const std::string &msg)
{
  if (!options.get_bool_option("smt-symex-assert"))
    return false;

  // A claim proved here becomes an assumption, so --check-vacuity would see
  // only its instances on dead paths and call it vacuous (#12667).
  if (check_vacuity)
    return false;

  auto rte = std::dynamic_pointer_cast<runtime_encoded_equationt>(target);
  expr2tc question = equality2tc(gen_true_expr(), expr);
  try
  {
    // check whether the assertion holds
    tvt res = rte->ask_solver_question(question);
    // we don't add this assertion to the resulting logical formula
    // However, we add it as an assumption to reduce the solver time
    if (res.is_true())
    {
      record_property_verdict(msg, property_verdictt::Passed, "smt");
      // convert assertion into an assumption
      assume(expr);
      // incremental verification succeeded
      return true;
    }
    // this assertion evaluates to false via incremental SMT solving
    if (res.is_false())
    {
      // check assertion to produce a counterexample
      assertion(gen_false_expr(), msg);

      // incremental solving resolved the claim (counterexample will follow)
      return true;
    }
    log_status("Incremental verification returned unknown");
    // incremental verification returned unknown
    return false;
  }
  catch (runtime_encoded_equationt::dual_unsat_exception &e)
  {
    // The path assumptions contradict each other: the claim is on a dead
    // path, so encode it as usual instead of blaming the solver.
  }
  return false;
}

bool goto_symext::is_settled_violation(const std::string &msg) const
{
  if (
    base_case || !options.get_bool_option("k-step-property-table") ||
    options.get_bool_option("keep-verified-claims"))
    return false;

  std::lock_guard lock(goto_functionst::reached_claims_mutex);
  return !goto_functionst::reached_claims.empty() &&
         goto_functionst::reached_claims.count(
           property_key(*cur_state->source.pc, msg, claim_pointer));
}

bool goto_symext::diagnosed_unproved(const std::string &msg) const
{
  if (!options.get_bool_option("diagnose-unknown-properties"))
    return false;
  const goto_programt::instructiont &pc = *cur_state->source.pc;
  return verdict_table(classified_location(options, pc, msg))
    .is_unproved(property_key(pc, msg));
}

void goto_symext::claim(
  const expr2tc &claim_expr,
  const std::string &msg,
  bool user_assertion)
{
  // Can happen when evaluating certain special intrinsics. Gulp.
  if (cur_state->guard.is_false() || diagnosed_unproved(msg))
    return;

  if (is_settled_violation(msg))
    return;

  ++total_claims;

  expr2tc new_expr = claim_expr;
  cur_state->rename(new_expr);

  // simplify the renamed expression to potentially optimize the claim
  do_simplify(new_expr);

  if (is_true(new_expr))
  {
    // A claim the simplifier discharged holds in every mode, not only under
    // --multi-property, so record it either way (discussion #7023).
    record_property_verdict(msg, property_verdictt::Passed);

    if (!claim_probes_vacuity)
    {
      if (options.get_bool_option("multi-property"))
        // Track trivially verified claims
        ++simplified_claims;

      // Strengthen the claim by assuming it when trivially true
      assume(claim_expr);
      return;
    }
  }

  // Interval-based assertion pruning (--interval-symex-assert). Evaluate the
  // pre-rename expression (the domain keys on original names). Skip when the
  // domain is bottom — empty intervals vacuously don't contain 0, which would
  // let every query succeed. Only prune on TRUE: a FALSE verdict still needs
  // the solver to produce a counterexample. A claim still true here is one
  // --check-vacuity probes, so it must reach the solver.
  if (
    options.get_bool_option("interval-symex-assert") && !is_true(new_expr) &&
    interval_domain_state && !interval_domain_state->is_bottom() &&
    interval_domaint::eval_boolean_expression(
      claim_expr, *interval_domain_state)
      .is_true())
  {
    record_property_verdict(msg, property_verdictt::Passed, "interval");

    if (options.get_bool_option("multi-property"))
      ++simplified_claims;

    assume(claim_expr);
    return;
  }

  flush_deferred_assumptions();

  // A hypothesis is assumed, never asked: asking it would make the step
  // assert a copy the solver can refute (#12666).
  if (claim_is_induction_hypothesis())
  {
    assume(claim_expr);
    return;
  }

  // Perform incremental SMT-based verification if enabled
  if (check_incremental(new_expr, msg))
    return; // claim fully resolved by incremental solving

  symex_witness_assert(new_expr, msg, user_assertion);

  // add assertion to the target equation
  assertion(new_expr, msg);

  if (claim_strengthens_inductive_step())
    assume(claim_expr);
}

void goto_symext::record_property_verdict(
  const std::string &msg,
  property_verdictt verdict,
  const std::string &note)
{
  if (verdict == property_verdictt::Passed && withholds_symex_proofs(options))
    verdict = property_verdictt::NotChecked;

  const goto_programt::instructiont &pc = *cur_state->source.pc;
  // A coverage report prints the key, so its goals keep description and
  // position.
  const bool coverage = options.get_bool_option("coverage-measurement") ||
                        options.get_bool_option("dead-code-check");
  const property_locationt loc =
    classified_location(options, pc, msg, claim_pointer);
  verdict_table(loc).record(
    coverage ? msg + " at " + pc.location.as_string()
             : property_key(pc, msg, claim_pointer),
    verdict,
    loc,
    note);
}

void goto_symext::assertion(
  const expr2tc &the_assertion,
  const std::string &msg)
{
  expr2tc expr = the_assertion;
  cur_state->guard.guard_expr(expr);
  cur_state->global_guard.guard_expr(expr);
  guard_by_interleaving(expr);
  // Negate after the path guard but before the execution guard: the probe
  // must leave the path free to be untaken, yet keep the execution guard (a
  // free symbol) forced (issue #10642).
  expr2tc expr_neg = the_assertion;
  cur_state->guard.guard_expr(expr_neg);
  expr_neg = not2tc(expr_neg);
  cur_state->global_guard.guard_expr(expr_neg);
  guard_by_interleaving(expr_neg);
  remaining_claims++;
  target->assertion(
    cur_state->guard.as_expr(),
    expr,
    expr_neg,
    msg,
    cur_state->gen_stack_trace(),
    cur_state->source,
    first_loop,
    // A claim kept on a dead path has no instance: no execution reaches it.
    check_vacuity && !cur_state->guard.is_false() ? cur_state->instance_key()
                                                  : "",
    claim_pointer);
}

bool goto_symext::is_assume_false(const expr2tc &assumption)
{
  // A path the solver kills skips later calls, so --check-vacuity would see
  // none of their claims (#12430).
  if (options.get_bool_option("smt-symex-assume") && !check_vacuity)
  {
    // Do nothing if the assumption is already true
    if (is_true(assumption))
      return false;

    runtime_encoded_equationt *rte =
      dynamic_cast<runtime_encoded_equationt *>(target.get());

    expr2tc the_question = equality2tc(gen_true_expr(), assumption);

    try
    {
      tvt res = rte->ask_solver_question(the_question);
      if (res.is_false())
        return true;
    }
    catch (runtime_encoded_equationt::dual_unsat_exception &e)
    {
      return true;
    }
  }

  return is_false(assumption);
}

static bool fits_in_bv(const BigInt &v, const type2tc &type)
{
  const unsigned w = type->get_width();
  if (is_signedbv_type(type))
    return v >= -BigInt::power2(w - 1) && v < BigInt::power2(w - 1);
  return v >= 0 && v < BigInt::power2(w);
}

// C promotes a narrow operand, so `flag == 1` arrives as `(int)flag == 1`.
// A value-preserving widening is lifted onto the narrow symbol when the
// constant fits it (#9852).
static void lift_narrow_widening(expr2tc &sym_side, expr2tc &const_side)
{
  if (!is_typecast2t(sym_side) || !is_constant_int2t(const_side))
    return;
  const expr2tc narrow = to_typecast2t(sym_side).from;
  const type2tc &wide = sym_side->type;
  if (!is_symbol2t(narrow) || !is_bv_type(narrow) || !is_bv_type(wide))
    return;
  if (
    narrow->type->get_width() >= wide->get_width() ||
    (is_signedbv_type(narrow) && is_unsignedbv_type(wide)))
    return;
  const BigInt v = to_constant_int2t(const_side).value;
  if (!fits_in_bv(v, narrow->type))
    return;
  const_side = constant_int2tc(narrow->type, v);
  sym_side = narrow;
}

void goto_symext::propagate_assume_equality(const expr2tc &the_assumption)
{
  expr2tc c = the_assumption;
  while (is_typecast2t(c))
    c = to_typecast2t(c).from;

  if (!is_equality2t(c))
    return;

  const equality2t &eq = to_equality2t(c);
  // A contract's ensures compares the havocked result through a cast to its
  // own type, `(int *)return_value$0 == &a` (#7066).
  auto strip_noop_casts = [](expr2tc e) {
    while (is_typecast2t(e) && to_typecast2t(e).from->type == e->type)
      e = to_typecast2t(e).from;
    return e;
  };
  expr2tc lhs = strip_noop_casts(eq.side_1);
  expr2tc rhs = strip_noop_casts(eq.side_2);

  lift_narrow_widening(lhs, rhs);
  lift_narrow_widening(rhs, lhs);

  // Only propagate when the other side is a constant: a symbol == symbol
  // assumption must NOT be turned into an assignment, as that perturbs the
  // symbolic state and aliasing (e.g. a[i]=7; assume(i==j); read a[j]).
  // assignment() emits no SSA step: lift only a value level2 records (#7974).
  // IEEE-754 +0.0 and -0.0 compare equal but have distinct bit patterns;
  // propagating either would mask signbit-sensitive bugs.
  // `p == &obj` pins p as a constant does: a requires() naming one object
  // then reaches the dereferences of p (#8517).
  auto is_liftable = [this](const expr2tc &e) {
    const bool pinned_address =
      is_address_of2t(e) && is_symbol2t(to_address_of2t(e).ptr_obj);
    return (is_constant_expr(e) || pinned_address) &&
           cur_state->constant_propagation(e) &&
           !(is_constant_floatbv2t(e) &&
             to_constant_floatbv2t(e).value.is_zero());
  };

  // phi_function() skips a failed dereference's symbol, so a value lifted onto
  // one would outlive the path that assumed it (#5369).
  auto takes_value = [](const expr2tc &e) {
    return is_symbol2t(e) &&
           !has_prefix(
             to_symbol2t(e).thename.as_string(), "symex::invalid_object");
  };

  if (takes_value(lhs) && is_liftable(rhs))
    cur_state->assignment(lhs, rhs);
  else if (takes_value(rhs) && is_liftable(lhs))
    cur_state->assignment(rhs, lhs);
}

void goto_symext::record_assumed_condition(const expr2tc &condition)
{
  // Only the newest few are read, and each is compared against the guard.
  constexpr size_t max_recorded = 8;
  auto &recorded = cur_state->assumed_conditions;
  if (recorded.size() >= max_recorded)
    recorded.erase(recorded.begin());
  recorded.push_back({cur_state->guard.guard_list, condition});
}

void goto_symext::assume(const expr2tc &the_assumption)
{
  expr2tc assumption = the_assumption;
  cur_state->rename(assumption);
  do_simplify(assumption);

  // Check for assume-false against the renamed+simplified expression
  // BEFORE guard_expr mutates it
  bool assume_is_false = is_assume_false(assumption);

  if (is_true(assumption))
    return;

  expr2tc fails = assumption;
  make_not(fails);
  if (halt_thread_at_bound(fails))
  {
    if (assume_is_false)
      cur_state->guard.make_false();
    else
      cur_state->guard.add(assumption);
    return;
  }

  record_assumed_condition(assumption);
  cur_state->guard.guard_expr(assumption);
  guard_by_interleaving(assumption);

  expr2tc tmp_guard = cur_state->guard.as_expr();
  target->assumption(tmp_guard, assumption, cur_state->source, first_loop);

  // If we're assuming false, make the guard for the following statement false
  if (assume_is_false)
    cur_state->guard.make_false();
}

void goto_symext::defer_assumption(const expr2tc &the_assumption)
{
  expr2tc assumption = the_assumption;
  cur_state->rename(assumption);
  do_simplify(assumption);

  if (is_true(assumption))
    return;

  // A path that certainly ends is cheap to cut now.
  if (is_false(assumption))
  {
    assume(the_assumption);
    return;
  }

  cur_state->guard.guard_expr(assumption);
  guard_by_interleaving(assumption);
  deferred_assumptions.push_back(
    {cur_state->guard.as_expr(), assumption, cur_state->source, first_loop});
}

void goto_symext::flush_deferred_assumptions()
{
  // The forward condition asks only whether the bound is exhausted; a path
  // on which a Python assert fails within the bound is the base case's,
  // which checks that assert (goto conversion keeps ends_path only then).
  if (claim_skips_deferred || forward_condition)
    return;
  for (const deferred_assumptiont &a : deferred_assumptions)
    target->assumption(a.guard, a.cond, a.source, a.loop_number);
  deferred_assumptions.clear();
}

goto_symext::symex_resultt goto_symext::get_symex_result()
{
  return goto_symext::symex_resultt(
    target,
    total_claims,
    remaining_claims,
    simplified_claims,
    bounded_loop_truncations);
}

void goto_symext::key_intrinsic_pointer_reads(
  const code_function_call2t &call,
  const irep_idt &id)
{
  // These four read through a pointer argument inside symex, so no dereference
  // reaches the MPOR access analysis and the reads go unkeyed (#7826).
  if (
    id != "c:@F@__ESBMC_memcpy" && id != "c:@F@__ESBMC_memmove" &&
    id != "c:@F@__ESBMC_memcmp" && id != "c:@F@__ESBMC_memchr")
    return;

  for (const expr2tc &operand : call.operands)
    if (is_pointer_type(operand))
      analyze_args(dereference2tc(get_uint_type(8), operand));
}

/* Symex models intrinsics, builtins and input functions itself and returns
 * before process_instruction, so their writes are fed here (#8083). */
static void havoc_modelled_writes(
  std::optional<interval_domaint> &domain,
  bool reachable,
  const code_function_call2t &call)
{
  if (domain && reachable)
    domain->havoc_written_arguments(call);
}

void goto_symext::symex_step(reachability_treet &art)
{
  assert(!cur_state->call_stack.empty());

  const goto_programt::instructiont &instruction = *cur_state->source.pc;
  const goto_programt::const_targett pre_step_pc = cur_state->source.pc;

  if (!cur_state->guard.is_false())
    cur_state->guard_assumed_false = false;

  // depth exceeded?
  {
    if (depth_limit != 0 && cur_state->num_instructions > depth_limit)
      cur_state->guard.add(gen_false_expr());
    cur_state->num_instructions++;
  }

  // Remember the first loop we're entering
  if (inductive_step && instruction.loop_number && !first_loop)
    first_loop = instruction.loop_number;

  // actually do instruction
  switch (instruction.type)
  {
  case SKIP:
  case LOCATION:
    // really ignore
    cur_state->source.pc++;
    break;

  case END_FUNCTION:
    symex_end_of_function();
    // Potentially skip to run another function ptr target; if not,
    // continue
    if (!run_next_function_ptr_target(false))
      cur_state->source.pc++;
    break;

  case GOTO:
  {
    expr2tc tmp = split_rewrite(instruction.guard);
    replace_nondet(tmp);
    volatile_check(tmp);

    // Lower Python predicates (isnone/isinstance/hasattr) *before* dereference:
    // a short-circuited `a is None or a.b is None` dereferences `a.b` under the
    // guard `not isnone(a)`, and dereference records the NULL-pointer safety
    // assertion immediately. If the isnone is still live it leaks into that
    // assertion's condition and reaches the SMT backend unlowered (no convert
    // rule for isnone), aborting. dereference never introduces any of these
    // predicates, so lowering first is strictly safe.
    simplify_python_builtins(tmp);
    dereference(tmp, dereferencet::READ);
    replace_dynamic_allocation(tmp);

    symex_goto(tmp);
  }
  break;

  case ASSUME:
    symex_assume();
    cur_state->source.pc++;
    break;

  case ASSERT:
    symex_assert();
    cur_state->source.pc++;
    break;

  case LOOP_INVARIANT:
    cur_state->source.pc++;
    break;

  case RETURN:
    if (!cur_state->guard.is_false())
    {
      expr2tc thecode = instruction.code, assign;
      if (make_return_assignment(assign, thecode))
      {
        auto saved_source = cur_state->source;
        cur_state->source = cur_state->top().calling_location;
        goto_symext::symex_assign(assign);
        cur_state->source = saved_source;
      }

      symex_return(thecode);
    }

    cur_state->source.pc++;
    break;

  case ASSIGN:
    if (!cur_state->guard.is_false())
      symex_assign(instruction.code);

    cur_state->source.pc++;
    break;

  case FUNCTION_CALL:
  {
    // A function without a body, or one symex models, may write memory with no
    // assignment to show for it.
    struct forget_readst
    {
      goto_symext &symex;
      ~forget_readst()
      {
        symex.unresolved_reads.clear();
      }
    } forget_reads{*this};

    expr2tc deref_code = instruction.code;
    replace_nondet(deref_code);

    code_function_call2t &call = to_code_function_call2t(deref_code);
    // The result slot stays whole here: symex_assign splits it, and the trace
    // names it as written.
    split_rewrite_operands(call.operands);

    // A body's result slot is dereferenced by the return's assignment, so the
    // callee's writes to the slot's pointers count (C++17 [expr.ass]p1, and
    // clang's order in C) (#11447).
    const expr2tc slot = call.ret;
    if (!is_nil_expr(call.ret))
    {
      dereference(call.ret, dereferencet::WRITE);
    }

    replace_dynamic_allocation(deref_code);

    for (auto &operand : call.operands)
      if (!is_nil_expr(operand))
        dereference(operand, dereferencet::READ);

    havoc_modelled_writes(
      interval_domain_state, !cur_state->guard.is_false(), call);

    // Always run intrinsics, whether guard is false or not. This is due to the
    // unfortunate circumstance where a thread starts with false guard due to
    // decision taken in another thread in this trace. In that case the
    // terminate intrinsic _has_ to run, or we explode.
    if (is_symbol2t(call.function))
    {
      const irep_idt &id = to_symbol2t(call.function).thename;
      if (has_prefix(id.as_string(), "c:@F@__ESBMC"))
      {
        key_intrinsic_pointer_reads(call, id);
        cur_state->source.pc++;
        run_intrinsic(call, art, id.as_string());
        return;
      }

      if (id == "c:@F@scanf" || id == "c:@F@sscanf" || id == "c:@F@fscanf")
      {
        cur_state->source.pc++;

        auto &ex_state = art.get_cur_state();
        if (ex_state.cur_state->guard.is_false())
          return;

        symex_input(call);
        return;
      }
    }

    if (cur_state->guard.is_false())
    {
      cur_state->source.pc++;
      break;
    }

    if (is_symbol2t(call.function))
    {
      const irep_idt &id = to_symbol2t(call.function).thename;
      if (has_prefix(id.as_string(), "c:@F@__builtin"))
      {
        if (run_builtin(call, id.as_string()))
        {
          cur_state->source.pc++;
          return;
        }
      }
    }

    if (validate_witness)
    {
      const irep_idt call_line = cur_state->source.pc->location.get_line();
      if (symex_witness_function_enter(call_line))
        return;
    }

    call.ret = slot;
    symex_function_call(deref_code);
  }
  break;

  case DECL:
    if (!cur_state->guard.is_false())
      symex_decl(instruction.code);
    cur_state->source.pc++;
    break;

  case DEAD:
    if (!cur_state->guard.is_false())
      symex_dead(instruction.code);
    cur_state->source.pc++;
    break;

  case OTHER:
    if (!cur_state->guard.is_false())
      symex_other(instruction.code);
    cur_state->source.pc++;
    break;

  // THROW / CATCH / THROW_DECL / THROW_DECL_END are rewritten into ordinary
  // guarded control flow by remove_exceptions before symex (issue #5075), so
  // they never reach here; an exception-using program the pass cannot lower is
  // reported as unsupported. Any such instruction surviving to symex is a bug,
  // caught by the default abort below.
  default:
    log_error(
      "GOTO instruction type {} not handled in goto_symext::symex_step",
      fmt::underlying(instruction.type));
    abort();
  }

  // Feed the instruction into the online interval domain shared by
  // guard pruning (default; disable with --no-interval-symex-guard) and
  // --interval-symex-assert. Skip unreachable paths so stale state from
  // contradicted branches does not leak into the shared domain.
  if (interval_domain_state && !cur_state->guard.is_false())
    interval_domain_state->process_instruction(pre_step_pc);
}

void goto_symext::symex_assume()
{
  if (cur_state->guard.is_false())
    return;

  expr2tc cond = split_rewrite(cur_state->source.pc->guard);
  const bool ends_path = cur_state->source.pc->location.get_bool("ends_path");

  replace_nondet(cond);
  // The assert before an ends_path assume already checked these dereferences.
  dereference(cond, dereferencet::READ, ends_path);
  replace_dynamic_allocation(cond);
  // An assume can carry an assert's condition, so lower its Python predicates
  // as symex_assert does: no SMT rule converts them.
  simplify_python_builtins(cond);

  if (ends_path)
    defer_assumption(cond);
  else
    assume(cond);
  propagate_assume_equality(cond);
  // An operational model's assumption is not one the user stated.
  cur_state->guard_assumed_false =
    check_vacuity && cur_state->guard.is_false() &&
    !file_operations::is_model_source(
      cur_state->source.pc->location.get_file().as_string());
}

std::string goto_symext::assertion_message(
  const namespacet &ns,
  const goto_programt::instructiont &i)
{
  const std::string comment = i.location.comment().as_string();
  if (!comment.empty())
    return comment;
  return uncommented_assertion_prefix +
         from_expr(ns, "", migrate_expr_back(i.guard));
}

void goto_symext::symex_assert()
{
  // Don't convert if it's a user-provided assertion and we're running in
  // no assertion mode. Exception: coverage instrumentation asserts inherit
  // user_provided(true) so they show up in counterexample traces — they
  // are NOT user safety properties and must survive --no-assertions
  // (otherwise the Solidity coverage auto-enable in esbmc_parseoptions
  // would silently disable branch/condition coverage instrumentation).
  if (
    cur_state->source.pc->location.user_provided() && no_assertions &&
    cur_state->source.pc->location.property().as_string() !=
      "instrumented assertion")
    return;

  const goto_programt::instructiont &instruction = *cur_state->source.pc;

  // A --bidirectional block asserts, before the loop's back-edge, that an
  // inductive-step start state is unreachable. It is not a program property,
  // so a violation of it outside the inductive step is no bug (#10128).
  if (instruction.inductive_assertion && !inductive_step)
    return;

  // --check-vacuity can only report a user claim that reaches the equation,
  // so keep one that symex knows is dead or true (#11368).
  const bool probed =
    check_vacuity &&
    is_vacuity_probe_candidate(instruction.location.property().as_string());

  if (cur_state->guard.is_false())
  {
    // Only a path the user's own assumption killed.
    if (probed && cur_state->guard_assumed_false)
    {
      ++total_claims;
      assertion(gen_true_expr(), assertion_message(ns, instruction));
    }
    return;
  }

  const std::string msg = assertion_message(ns, instruction);

  expr2tc tmp = split_rewrite(instruction.guard);
  replace_nondet(tmp);

  dereference(tmp, dereferencet::READ);
  replace_dynamic_allocation(tmp);

  replace_races_check(tmp);
  simplify_python_builtins(tmp);

  claim_skips_deferred = instruction.location.get_bool("ends_path");
  // A k-step base case's unwind bound cuts the paths past it, so a claim it
  // would otherwise discharge says nothing there.
  claim_probes_vacuity = probed && !(k_step && base_case);
  claim(
    tmp,
    msg,
    instruction.location.user_provided() &&
      instruction.location.property() == "assertion");
  claim_skips_deferred = false;
  claim_probes_vacuity = false;
}

/* The frontend must bind __ESBMC_new_object's result to a pointer; a
 * non-pointer lvalue is a frontend bug, not a property of the program. Report
 * it rather than letting to_pointer_type() surface it as an irep2 cast error
 * with no source location (esbmc/esbmc#7083). Checked unconditionally: an
 * assert is compiled out of release builds, which is exactly where the
 * unintelligible failure was observed. */
static void
require_new_object_pointer_lvalue(const code_function_call2t &func_call)
{
  if (is_pointer_type(func_call.ret->type))
    return;

  const std::string loc = func_call.location.as_string();
  log_error(
    "__ESBMC_new_object bound to a non-pointer lvalue of type {}{}; the "
    "frontend must allocate class instances through a pointer",
    get_type_id(func_call.ret->type),
    loc.empty() ? "" : (" at " + loc));
  abort();
}

/// The type @p ptr points to; nil when @p ptr is nil.
static type2tc pointee_type_or_nil(const expr2tc &ptr)
{
  return is_nil_expr(ptr) ? type2tc() : to_pointer_type(ptr->type).subtype;
}

void goto_symext::run_intrinsic(
  const code_function_call2t &func_call,
  reachability_treet &art,
  const std::string &symname)
{
  // "__ESBMC_uninterpreted_*" is the native spelling of an uninterpreted
  // function (the "__CPROVER_uninterpreted_*" alias is handled later, in
  // symex_function_call_code, since it is not __ESBMC-prefixed). All __ESBMC_*
  // calls are routed here before body inlining, so the native prefix must be
  // intercepted in run_intrinsic. The caller has already advanced the program
  // counter, so symex_uninterpreted_function must not (and does not) touch it.
  if (has_prefix(symname, "c:@F@__ESBMC_uninterpreted_"))
  {
    symex_uninterpreted_function(func_call, symname);
    return;
  }

  if (symname == "c:@F@__ESBMC_yield")
  {
    intrinsic_yield(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_switch_to")
  {
    intrinsic_switch_to(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_switch_away_from")
  {
    intrinsic_switch_from(art);
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_get_thread_id"))
  {
    intrinsic_get_thread_id(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_set_thread_internal_data")
  {
    intrinsic_set_thread_data(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_get_thread_internal_data")
  {
    intrinsic_get_thread_data(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_spawn_thread")
  {
    intrinsic_spawn_thread(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_terminate_thread")
  {
    intrinsic_terminate_thread(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_init_thread_local")
  {
    intrinsic_init_thread_local(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_really_atomic_begin")
  {
    intrinsic_really_atomic_begin(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_really_atomic_end")
  {
    intrinsic_really_atomic_end(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_switch_to_monitor")
  {
    intrinsic_switch_to_monitor(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_switch_from_monitor")
  {
    intrinsic_switch_from_monitor(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_register_monitor")
  {
    intrinsic_register_monitor(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_kill_monitor")
  {
    intrinsic_kill_monitor(art);
    return;
  }

  if (symname == "c:@F@__ESBMC_memset")
  {
    intrinsic_memset(art, func_call);
    return;
  }

  if (symname == "c:@F@__ESBMC_memcpy")
  {
    intrinsic_memcpy(art, func_call);
    return;
  }

  if (symname == "c:@F@__ESBMC_memchr")
  {
    intrinsic_memchr(art, func_call);
    return;
  }

  if (symname == "c:@F@__ESBMC_memcmp")
  {
    intrinsic_memcmp(art, func_call);
    return;
  }

  if (symname == "c:@F@__ESBMC_memmove")
  {
    intrinsic_memmove(art, func_call);
    return;
  }

  if (symname == "c:@F@__ESBMC_get_object_size")
  {
    intrinsic_get_object_size(func_call, art);
    return;
  }

  if (symname == "c:@F@__ESBMC_builtin_object_size")
  {
    intrinsic_builtin_object_size(func_call, art);
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_convertvector"))
  {
    assert(
      func_call.operands.size() == 1 &&
      "Wrong __ESBMC_convertvector signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    auto t = func_call.ret->type;
    assert(t->type_id == type2t::type_ids::vector_id);
    auto subtype = to_vector_type(t).subtype;

    // v should be a vector
    expr2tc v = func_call.operands[0];
    ex_state.get_active_state().level2.rename(v);
    assert(v->expr_id == expr2t::expr_ids::constant_vector_id);

    std::vector<expr2tc> members;
    for (const auto &x : to_constant_vector2t(v).datatype_members)
    {
      auto typecast = typecast2tc(subtype, x);
      members.push_back(typecast);
    }
    expr2tc result =
      constant_vector2tc(func_call.ret->type, std::move(members));
    expr2tc ret_ref = func_call.ret;
    dereference(ret_ref, dereferencet::READ);
    symex_assign(code_assign2tc(ret_ref, result), false, cur_state->guard);
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_shufflevector"))
  {
    assert(
      func_call.operands.size() >= 2 &&
      "Wrong __ESBMC_shufflevector signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    expr2tc v1 = func_call.operands[0];
    expr2tc v2 = func_call.operands[1];
    ex_state.get_active_state().level2.rename(v1);
    ex_state.get_active_state().level2.rename(v2);

    // V1 and V2 should have the same type
    assert(v1->type == v2->type);
    const vector_type2t &vec_type = to_vector_type(v1->type);
    auto v1_size = to_constant_int2t(vec_type.array_size).value.to_int64();

    // Index the lanes rather than read them off a constant_vector2t: a
    // bit-cast or lane-assigned vector operand is not one.
    std::vector<expr2tc> members;
    for (long unsigned int i = 2; i < func_call.operands.size(); i++)
    {
      expr2tc e = func_call.operands[i];
      ex_state.get_active_state().level2.rename(e);

      auto index = to_constant_int2t(e).value.to_int64();
      // TODO: nondet_value
      if (index == -1)
        index = 0;
      members.push_back(index2tc(
        vec_type.subtype,
        index < v1_size ? v1 : v2,
        gen_ulong(index % v1_size)));
    }
    expr2tc result =
      constant_vector2tc(func_call.ret->type, std::move(members));
    expr2tc ret_ref = func_call.ret;
    dereference(ret_ref, dereferencet::READ);
    symex_assign(code_assign2tc(ret_ref, result), false, cur_state->guard);
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_atomic_load"))
  {
    assert(
      func_call.operands.size() == 3 && "Wrong __ESBMC_atomic_load signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    expr2tc ptr = func_call.operands[0];
    expr2tc ret = func_call.operands[1];

    symex_assign(code_assign2tc(
      dereference2tc(to_pointer_type(ret->type).subtype, ret),
      dereference2tc(to_pointer_type(ptr->type).subtype, ptr)));
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_atomic_store"))
  {
    assert(
      func_call.operands.size() == 3 && "Wrong __ESBMC_atomic_store signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    expr2tc ptr = func_call.operands[0];
    expr2tc ret = func_call.operands[1];

    symex_assign(code_assign2tc(
      dereference2tc(to_pointer_type(ptr->type).subtype, ptr),
      dereference2tc(to_pointer_type(ret->type).subtype, ret)));
  }

  if (has_prefix(symname, "c:@F@__ESBMC_is_little_endian"))
  {
    expr2tc is_little_endian =
      (config.ansi_c.endianess == configt::ansi_ct::IS_LITTLE_ENDIAN)
        ? gen_true_expr()
        : gen_false_expr();
    symex_assign(code_assign2tc(func_call.ret, is_little_endian));
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_is_fresh"))
  {
    assert(
      func_call.operands.size() == 2 && "Wrong __ESBMC_is_fresh signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    // __ESBMC_is_fresh runtime handler
    //
    // Design rationale:
    // When contract enforcement is enabled, memory allocation for is_fresh
    // calls happens in the contract wrapper (see contracts.cpp
    // generate_checking_wrapper). The wrapper allocates memory BEFORE calling
    // the original function, avoiding the C call-by-value problem where
    // parameter modifications don't affect the caller.
    //
    // In the original function body, we simply return true to satisfy the
    // requires clause check. The actual memory has already been allocated in
    // the wrapper, so no allocation is performed here.
    //
    // When contract enforcement is NOT enabled (e.g., in normal execution or
    // when verifying callers), this intrinsic would typically not be called, as
    // is_fresh should only appear in requires clauses of functions with
    // enforced contracts.

    // Return true to indicate the memory allocation succeeded
    if (!is_nil_expr(func_call.ret))
      symex_assign(code_assign2tc(func_call.ret, gen_true_expr()));

    return;
  }

  static const std::map<std::string, const char *> option_intrinsics = {
    {"c:@F@__ESBMC_no_abnormal_memory_leak", "no-abnormal-memory-leak"},
    {"c:@F@__ESBMC_exit_memory_leak", "exit-memory-leak"},
    {"c:@F@__ESBMC_sv_comp", "sv-comp"}};
  if (
    const auto option = option_intrinsics.find(symname);
    option != option_intrinsics.end())
  {
    symex_assign(code_assign2tc(
      func_call.ret,
      constant_bool2tc(config.options.get_bool_option(option->second))));
    return;
  }

  if (symname == "c:@F@__ESBMC_builtin_constant_p")
  {
    assert(
      func_call.operands.size() == 1 &&
      "Wrong __ESBMC_builtin_constant_p signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    expr2tc op1 = func_call.operands[0];
    cur_state->rename(op1);
    symex_assign(code_assign2tc(
      func_call.ret,
      is_constant_int2t(op1) ? gen_one(int_type2()) : gen_zero(int_type2())));
    return;
  }

  if (symname == "c:@F@__ESBMC_loop_region_begin")
  {
    intrinsic_loop_region_begin(func_call);
    return;
  }

  if (symname == "c:@F@__ESBMC_loop_region_end")
    return;

  // Also __ESBMC_havoc_object_unchecked and __ESBMC_havoc_target, which only
  // the CBMC reader emits.
  if (has_prefix(symname, "c:@F@__ESBMC_havoc_"))
  {
    // The pc has stepped past the call that carries the flag.
    in_loop_havoc_call = std::prev(cur_state->source.pc)->loop_invariant_havoc;
    intrinsic_havoc(func_call, symname);
    in_loop_havoc_call = false;
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_init_object"))
  {
    assert(
      func_call.operands.size() == 1 && "Wrong __ESBMC_init_object signature");
    auto &ex_state = art.get_cur_state();
    if (ex_state.cur_state->guard.is_false())
      return;

    expr2tc arg0 = func_call.operands[0];
    internal_deref_items.clear();
    expr2tc deref = dereference2tc(get_empty_type(), arg0);
    dereference(deref, dereferencet::INTERNAL);

    for (const auto &item : internal_deref_items)
    {
      // Get the length of the type. This will propagate an exception for
      // dynamic/infinite sized arrays (as expected)
      try
      {
        type_byte_size(item.object->type).to_int64();
      }
      catch (const array_type2t::dyn_sized_array_excp &e)
      {
        log_error("__ESBMC_init_object does not support VLAs");
        abort();
      }
      catch (const array_type2t::inf_sized_array_excp &e)
      {
        log_error(
          "__ESBMC_init_object does not support infinite-length arrays");
        abort();
      }
    }
    std::vector<write_targett> targets;
    collect_write_targets(guard2tc(), targets);
    write_nondet_targets(targets);

    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_memory_leak_checks"))
  {
    add_memory_leak_checks();
    return;
  }

  if (symname == "c:@F@__ESBMC_bitcast")
  {
    assert(func_call.operands.size() == 2 && "Wrong __ESBMC_bitcast signature");
    expr2tc tgtptr = func_call.operands[0];
    expr2tc srcptr = func_call.operands[1];
    expr2tc deref;

    internal_deref_items.clear();
    deref = dereference2tc(get_empty_type(), tgtptr);
    dereference(deref, dereferencet::INTERNAL);
    assert(internal_deref_items.size() == 1);
    expr2tc tgt = internal_deref_items.front().object;

    internal_deref_items.clear();
    deref = dereference2tc(get_empty_type(), srcptr);
    dereference(deref, dereferencet::INTERNAL);
    assert(internal_deref_items.size() == 1);
    expr2tc src = internal_deref_items.front().object;

    symex_assign(
      code_assign2tc(tgt, bitcast2tc(tgt->type, src)), false, cur_state->guard);
    return;
  }

  if (symname == "c:@F@__ESBMC_r_ok")
  {
    assert(func_call.operands.size() == 2 && "__ESBMC_r_ok expects 2 operands");

    expr2tc addr = func_call.operands[0];
    expr2tc len_expr = func_call.operands[1];
    expr2tc final_result;

    internal_deref_items.clear();

    expr2tc deref = dereference2tc(get_empty_type(), addr);
    dereference(deref, dereferencet::INTERNAL);

    type2tc size_type = get_uint64_type();
    expr2tc cast_len_expr = typecast2tc(size_type, len_expr);
    addr = typecast2tc(size_type, addr);
    expr2tc zero = constant_int2tc(size_type, BigInt(0));

    final_result =
      implies2tc(equality2tc(addr, zero), equality2tc(zero, cast_len_expr));

    for (const auto &item : internal_deref_items)
    {
      expr2tc base_obj = item.object;
      expr2tc base_size;

      if (is_array_type(base_obj->type))
      {
        const array_type2t &arr_type = to_array_type(base_obj->type);
        if (!is_nil_expr(arr_type.array_size))
        {
          BigInt elem_size = type_byte_size(arr_type.subtype);
          expr2tc elem_size_expr = constant_int2tc(size_type, elem_size);
          expr2tc array_size = typecast2tc(size_type, arr_type.array_size);
          base_size = mul2tc(size_type, array_size, elem_size_expr);
        }
      }
      else if (is_struct_type(base_obj->type))
      {
        // Total size of the entire struct
        base_size = constant_int2tc(size_type, type_byte_size(base_obj->type));
      }
      else if (is_symbol2t(base_obj))
      {
        // Try getting size from type directly
        BigInt sz = type_byte_size(base_obj->type);
        if (sz > 0)
          base_size = constant_int2tc(size_type, sz);
      }

      if (is_nil_expr(base_size))
        continue;

      base_size = sub2tc(base_size->type, base_size, item.offset);
      expr2tc lower_bound = lessthanequal2tc(zero, cast_len_expr);
      expr2tc upper_bound = lessthanequal2tc(cast_len_expr, base_size);
      expr2tc check = and2tc(lower_bound, upper_bound);
      expr2tc result = implies2tc(item.guard, check);

      final_result =
        is_nil_expr(final_result) ? result : and2tc(final_result, result);
    }

    symex_assign(
      code_assign2tc(func_call.ret, final_result), false, cur_state->guard);

    return;
  }

  if (symname == "c:@F@__ESBMC_unreachable")
  {
    if (options.get_bool_option("enable-unreachability-intrinsic"))
      claim(
        not2tc(cur_state->guard.as_expr()),
        "reachability: unreachable code reached");
    return;
  }

  // We simply call these functions
  if (
    has_prefix(symname, "c:@F@__ESBMC_pthread_start_main_hook") ||
    has_prefix(symname, "c:@F@__ESBMC_pthread_end_main_hook") ||
    has_prefix(symname, "c:@F@__ESBMC_atexit_handler") ||
    has_prefix(symname, "c:@F@__ESBMC_pylock_block_and_check"))
  {
    bump_call(func_call, symname);
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_track_cheri"))
  {
    assert(func_call.operands.size() == 2 && "Wrong signature");
    expr2tc ptr = func_call.operands[0];
    expr2tc sz = func_call.operands[1];

    // Rename the size symbol with last known value
    cur_state->rename(sz);

    expr2tc addr = typecast2tc(ptraddr_type2(), ptr);
    expr2tc addr_end = add2tc(ptraddr_type2(), addr, sz);

    expr2tc cap_base = capability_base2tc(ptr);
    expr2tc cap_top = capability_top2tc(ptr);
    /*
     * Compiler flag: -cheri-bounds=subobject-safe
     * For sub objects, CHERI clang should generate
     * independent capabilities for it instead of sharing.
     *
     * cheri_base = address
     * cheri_top = address + size
     */
    symex_assign(code_assign2tc(cap_base, addr), true);
    symex_assign(code_assign2tc(cap_top, addr_end), true);
    return;
  }

  // PythonList / dict / set methods — model functions with real bodies that
  // must be executed, not treated as built-in intrinsics.
  if (
    has_prefix(symname, "c:@F@__ESBMC_list") ||
    has_prefix(symname, "c:@F@__ESBMC_dict") ||
    has_prefix(symname, "c:@F@__ESBMC_set"))
  {
    bump_call(func_call, symname);
    return;
  }

  // Python object allocator (Stage 1 object-model migration, #3067/#4773).
  // `o = ClassName(...)` lowers to `o = __ESBMC_new_object()` where `o` is a
  // pointer to the class struct. Allocate a single, typed, non-expiring dynamic
  // object of that struct and bind `o` to it. Sized symbolically by the struct
  // type (robust to fields added to the struct after this construction site),
  // guaranteed valid (CPython construction never fails — no malloc-NULL model),
  // and finite (a single value, not an infinite array, which would blow up
  // pointer-identity reasoning). Mirrors symex_mem_inf's binding but with a
  // size-1 dynamic object.
  if (has_prefix(symname, "c:@F@__ESBMC_new_object"))
  {
    require_new_object_pointer_lvalue(func_call);
    const expr2tc &lhs = func_call.ret;
    const type2tc base = to_pointer_type(lhs->type).subtype;
    // As in symex_mem, the assignment guard is on top of the path guard:
    // passing the path guard made the binding `guard ? new : old` in a branch.
    const guard2tc guard;

    // Build a single dynamic struct value (mirrors symex_mem's size_is_one
    // path) — typed (sized symbolically by the struct), guaranteed valid (no
    // malloc-NULL model) and not auto-deallocated, so it survives the
    // constructing function's return.
    unsigned int &dynamic_counter = get_dynamic_counter();
    dynamic_counter++;
    symbolt symbol;
    symbol.name = "dynamic_" + i2string(dynamic_counter) + "_value";
    symbol.id = std::string("symex_dynamic::") + id2string(symbol.name);
    symbol.lvalue = true;
    symbol.mode = "C";
    {
      typet t = ns.follow(migrate_type_back(base));
      t.dynamic(true);
      t.set(
        "alignment",
        constant_exprt(config.ansi_c.max_alignment(), size_type()));
      symbol.set_type(std::move(t));
    }
    new_context.add(symbol);

    const type2tc new_type = migrate_symbol_type(symbol);
    expr2tc obj = symbol2tc(new_type, symbol.id);
    // address_of2tc(new_type, e): first argument is the *pointee* type, so the
    // result is `new_type *` — reconcile with the LHS pointer type.
    expr2tc rhs = address_of2tc(new_type, obj);
    do_simplify(rhs);
    expr2tc ptr_rhs = rhs;
    guard2tc alloc_guard = cur_state->guard;
    if (rhs->type != lhs->type)
      rhs = typecast2tc(lhs->type, rhs);
    cur_state->rename(rhs);
    expr2tc rhs_copy(rhs);
    symex_assign(code_assign2tc(lhs, rhs), true, guard);

    expr2tc ptr_obj = pointer_object2tc(pointer_type2(), ptr_rhs);
    track_new_pointer(ptr_obj, new_type, guard);
    alloc_guard.append(guard);
    dynamic_memory.emplace_back(
      rhs_copy, alloc_guard, false, symbol.name.as_string());
    return;
  }

  // __ESBMC_create_inf_obj and __ESBMC_create_inf_slots (python/list.c): a
  // fresh infinite array of what the result points to.
  if (has_prefix(symname, "c:@F@__ESBMC_create_inf_"))
  {
    assert(func_call.operands.size() == 0 && "Wrong signature");
    // The guard is added to the path guard, so passing that guard here made
    // the binding `guard ? new : old` and the list's size non-constant.
    symex_mem_inf(
      func_call.ret, pointee_type_or_nil(func_call.ret), guard2tc());
    return;
  }

  if (has_prefix(symname, "c:@F@__ESBMC_unroll"))
    return;

  if (symname == "c:@F@__ESBMC_witness_assume")
  {
    if (!validate_witness)
      return;

    // operands: [seg_idx_const, constraint]
    if (func_call.operands.size() < 2)
      return;
    size_t seg_idx = to_constant_int2t(func_call.operands[0]).value.to_uint64();
    if (seg_idx >= cur_state->witness_segs.size())
      return;

    // pc has already been incremented past this intrinsic call; step back one
    // to get the location of the __ESBMC_witness_assume instruction itself.
    const irep_idt cur_line =
      std::prev(cur_state->source.pc)->location.get_line();
    const waypoint *matched = nullptr;
    for (const auto &wp : cur_state->witness_segs[seg_idx])
    {
      if (
        (wp.type == waypoint::assumption ||
         wp.type == waypoint::function_return) &&
        wp.line_id == cur_line)
      {
        matched = &wp;
        break;
      }
    }
    if (!matched)
      return;

    expr2tc arg = func_call.operands[1];
    cur_state->rename(arg);

    const expr2tc position = witness_position();
    const expr2tc active = witness_segment_guard(seg_idx, position);
    if (matched->action == waypoint::avoid)
      arg = not2tc(arg);
    assume(implies2tc(active, arg));

    if (matched->action != waypoint::avoid)
      advance_witness_position(seg_idx, position);
    return;
  }

  // Not a recognised intrinsic. If the operational-model library provides a
  // real body for this __ESBMC-prefixed symbol (e.g. __ESBMC_run_unexpected),
  // execute it as an ordinary call rather than treating it as an intrinsic.
  auto func_it = goto_functions.function_map.find(symname);
  if (
    func_it != goto_functions.function_map.end() &&
    func_it->second.body_available)
  {
    bump_call(func_call, symname);
    return;
  }

  log_error(
    "Function call to non-intrinsic prefixed with __ESBMC (fatal)\n"
    "The name in question: {}\n"
    "(NB: the C spec reserves the __ prefix for the compiler and "
    "environment)",
    symname);
  exit(6);
}

namespace
{
/* A value-set target is a usable reachability root only if it denotes a
 * concrete object: drop unknown/invalid descriptors and null/string/code
 * objects. Returns the root object symbol, or nil to skip. */
expr2tc usable_root(const expr2tc &descriptor)
{
  if (is_unknown2t(descriptor) || is_invalid2t(descriptor))
    return expr2tc();
  assert(is_object_descriptor2t(descriptor));
  expr2tc obj = to_object_descriptor2t(descriptor).get_root_object();
  if (
    is_null_object2t(obj) || is_constant_string2t(obj) || is_code_type(obj) ||
    !is_symbol2t(obj))
    return expr2tc();
  return obj;
}

/* An edge of the points-to graph: the target object's name and the condition
 * under which the source currently holds its address. */
using edge_listt = std::vector<std::pair<std::string, expr2tc>>;

/* Add the content-based out-edges of one object: the pointers actually
 * stored in it, read slot by slot. Needed because get_entries_rec() derives
 * an object's out-edges from its *type*, and a heap object ESBMC could not
 * type -- every allocation whose result is not immediately cast, e.g. one
 * returned by a `void *`-valued wrapper -- is a flat byte array with no
 * pointer sub-component to derive them from. */
/* The pointer-slot view of an array object. */
struct buffer_layoutt
{
  type2tc subtype;
  BigInt elem_bytes;
  std::optional<BigInt> total_bytes; // nullopt if symbolic
};

/* The indices at which some assignment in `eq` stores into the array `object`,
 * each once, without those off a multiple of `stride` by a constant: a pointer
 * stored bytewise at i also writes i+1, i+2, ... None if there are more than
 * `max_written_slots`, as each costs the solver a disjunct per target. */
std::vector<expr2tc> written_indices(
  const symex_target_equationt &eq,
  const symbol2t &object,
  const BigInt &stride)
{
  constexpr size_t max_written_slots = 8;
  std::vector<expr2tc> indices;
  std::unordered_set<expr2tc, irep2_hash> seen;
  for (const auto &step : eq.SSA_steps)
  {
    if (
      !step.is_assignment() || !is_symbol2t(step.lhs) ||
      !same_l1_object(to_symbol2t(step.lhs), object))
      continue;
    std::vector<expr2tc> values = {step.rhs};
    while (!values.empty())
    {
      const expr2tc value = std::move(values.back());
      values.pop_back();
      if (is_if2t(value)) /* a store through a pointer to one of many objects */
        values.insert(
          values.end(),
          {to_if2t(value).false_value, to_if2t(value).true_value});
      else if (is_with2t(value))
      {
        const with2t &store = to_with2t(value);
        const expr2tc &index = store.update_field;
        const expr2tc &offset =
          is_add2t(index) ? to_add2t(index).side_2 : index;
        const bool aligned = !is_constant_int2t(offset) ||
                             to_constant_int2t(offset).value % stride == 0;
        if (aligned && seen.insert(index).second)
        {
          if (indices.size() == max_written_slots)
            return {};
          indices.push_back(index);
        }
        values.push_back(store.source_value);
      }
    }
  }
  return indices;
}

/* The slot view of `obj`, or nullopt when it does not have one.
 *
 * Only constant-size objects can be fully expanded; one of symbolic size is
 * read at the slots the program stored to, see slot_indices(). Only scalar
 * elements are read: a byte (stitched) or a pointer-width number/pointer
 * (indexed directly). Restricting to these keeps type_byte_size() off
 * incomplete/unsized types and keeps the direct-index path off aggregates
 * (bitcast would be ill-formed); arrays of structs/arrays are left unexpanded
 * -- another sound residual. */
std::optional<buffer_layoutt>
buffer_layout(const expr2tc &obj, const BigInt &ptr_bytes, uint64_t max_slots)
{
  if (!is_array_type(obj->type))
    return {};
  const array_type2t &arr_t = to_array_type(obj->type);
  if (is_nil_expr(arr_t.array_size))
    return {};
  if (!is_number_type(arr_t.subtype) && !is_pointer_type(arr_t.subtype))
    return {};

  const BigInt elem_bytes = type_byte_size(arr_t.subtype);
  if (ptr_bytes == 0 || elem_bytes == 0)
    return {};
  std::optional<BigInt> total_bytes;
  if (is_constant_int2t(arr_t.array_size))
  {
    total_bytes = to_constant_int2t(arr_t.array_size).value * elem_bytes;
    if (*total_bytes / ptr_bytes > BigInt(max_slots))
      return {};
  }

  /* Each pointer occupies a whole number of elements, or each element is a
   * single byte we stitch together; other element sizes are skipped (a sound
   * residual). */
  if (elem_bytes != 1 && elem_bytes != ptr_bytes)
    return {};

  return buffer_layoutt{arr_t.subtype, elem_bytes, total_bytes};
}

/* The element indices at which a pointer in `obj` may start: every aligned slot
 * of an object of constant size, else those that `eq` stores to. */
std::vector<expr2tc> slot_indices(
  const symex_target_equationt &eq,
  const expr2tc &obj,
  const buffer_layoutt &lay,
  const BigInt &ptr_bytes)
{
  const BigInt step = ptr_bytes / lay.elem_bytes;
  if (lay.total_bytes)
  {
    std::vector<expr2tc> indices;
    for (BigInt off(0); off + ptr_bytes <= *lay.total_bytes; off += ptr_bytes)
      indices.push_back(gen_ulong((off / lay.elem_bytes).to_uint64()));
    return indices;
  }

  return written_indices(eq, to_symbol2t(obj), step);
}

/* The pointer `buf_val` holds from element `index` on. The SMT backend rejects
 * byte_extract on an array, so read element-by-element via index() and
 * combine. */
expr2tc read_pointer_slot(
  const expr2tc &buf_val,
  const buffer_layoutt &lay,
  const BigInt &ptr_bytes,
  bool is_big_endian,
  const expr2tc &index)
{
  const type2tc void_ptr_type = pointer_type2tc(get_empty_type());
  if (lay.elem_bytes == ptr_bytes)
  {
    expr2tc el = index2tc(lay.subtype, buf_val, index);
    return is_pointer_type(el) ? typecast2tc(void_ptr_type, el)
                               : bitcast2tc(void_ptr_type, el);
  }

  /* elem_bytes == 1: stitch `pb` consecutive bytes into a pointer. */
  const uint64_t pb = ptr_bytes.to_uint64();
  std::vector<expr2tc> bytes;
  bytes.reserve(pb);
  for (uint64_t b = 0; b < pb; b++)
  {
    expr2tc at = add2tc(index->type, index, gen_long(index->type, b));
    simplify(at);
    bytes.push_back(
      typecast2tc(get_uint8_type(), index2tc(lay.subtype, buf_val, at)));
  }

  expr2tc accuml = is_big_endian ? bytes.front() : bytes.back();
  if (is_big_endian)
    for (uint64_t b = 1; b < pb; b++)
      accuml = concat2tc(
        get_uint_type(accuml->type->get_width() + 8), accuml, bytes[b]);
  else
    for (int b = (int)pb - 2; b >= 0; b--)
      accuml = concat2tc(
        get_uint_type(accuml->type->get_width() + 8), accuml, bytes[b]);
  return bitcast2tc(void_ptr_type, accuml);
}

void add_content_edges(
  goto_symex_statet &state,
  const expr2tc &obj,
  const BigInt &ptr_bytes,
  bool is_big_endian,
  uint64_t max_slots,
  const symex_target_equationt &eq,
  const std::function<void(const expr2tc &)> &discover,
  std::map<std::string, edge_listt> &out_edges)
{
  const std::optional<buffer_layoutt> lay =
    buffer_layout(obj, ptr_bytes, max_slots);
  if (!lay)
    return;

  /* The buffer's current content: L2-rename the object symbol. */
  expr2tc buf_val = obj;
  state.rename(buf_val);

  /* Candidate objects the buffer's elements may point at. */
  value_sett::object_mapt contents;
  state.value_set.get_value_set_rec_cached(obj, contents, "[]", obj->type);

  const std::string src = to_symbol2t(obj).get_symbol_name();
  const std::vector<expr2tc> slots = contents.empty()
                                       ? std::vector<expr2tc>()
                                       : slot_indices(eq, obj, *lay, ptr_bytes);
  for (auto c_it = contents.begin(); c_it != contents.end(); ++c_it)
  {
    expr2tc cobj = usable_root(state.value_set.to_expr(c_it));
    if (is_nil_expr(cobj))
      continue;

    /* Reach `cobj` iff some slot of the buffer currently holds its address: OR
     * over slots of same_object(slot, &cobj). */
    expr2tc cadr = address_of2tc(cobj->type, cobj);
    expr2tc slot_reach;
    for (const expr2tc &slot : slots)
    {
      expr2tc so = same_object2tc(
        read_pointer_slot(buf_val, *lay, ptr_bytes, is_big_endian, slot), cadr);
      slot_reach = slot_reach ? or2tc(slot_reach, so) : so;
    }
    if (slot_reach)
    {
      out_edges[src].emplace_back(
        to_symbol2t(cobj).get_symbol_name(), slot_reach);
      discover(cobj);
    }
  }
}

/* The parts of the global `root`, the current value of `object`, that a
 * value-set entry's suffix names, as pointers, or none when they cannot be
 * enumerated or `points_to`, the targets of them all, is empty. */
std::vector<expr2tc> leak_root_pointers(
  const expr2tc &root,
  const symbol2t &object,
  const std::string &suffix,
  const value_sett::object_mapt &points_to,
  const symex_target_equationt &eq)
{
  /* An array of integers may be huge, and seldom holds an address. */
  if (points_to.empty())
    return {};

  std::vector<expr2tc> sub_exprs = {root};
  std::string rest = suffix;
  /* A zero-size array, such as a flexible array member, expands to none. */
  while (!rest.empty() && !sub_exprs.empty())
  {
    /* The suffix consists of a sequence of components, which are either
     * "[]" or ".name" where name is the name of some member of a
     * structure type. */
    if (rest[0] == '.')
    {
      const type2tc type = sub_exprs[0]->type;
      assert(is_structure_type(type));
      const std::vector<irep_idt> names = struct_union_member_names(type);
      const auto comp = match_leading_component(names, rest.substr(1));
      if (!comp)
      {
        /* The suffix names a member of a different definition of this
         * struct: linking a program's own `struct tm` against the libc
         * model's leaves the model's buffers typed by one and their
         * value-set entries by the other. Ignore the root, as for an
         * array of no size below. */
        return {};
      }
      const auto [n, len] = *comp;
      const type2tc member_type = struct_union_members(type)[n];
      for (expr2tc &p : sub_exprs)
        p = member2tc(member_type, p, names[n]);
      rest.erase(0, 1 + len);
      continue;
    }

    assert(has_prefix(rest, "[]"));
    rest.erase(0, 2);
    const type2tc &type = sub_exprs[0]->type;
    assert(is_array_type(type));
    const array_type2t &array_type = to_array_type(type);
    const expr2tc &size = array_type.array_size;
    if (!size)
    {
      /* The user is doing evil things like pointing to infinite-size
       * arrays. Bad user. Those arrays are not "global symbols" in the
       * sense of --no-reachable-memory-leak; ignore those. */
      return {};
    }

    if (is_constant_int2t(size))
    {
      /* This could be huge. TODO: switch to the case below. */
      uint64_t n = to_constant_int2t(size).value.to_uint64();
      std::vector<expr2tc> new_sub_exprs;
      new_sub_exprs.reserve(n * sub_exprs.size());
      for (const expr2tc &p : sub_exprs)
        for (uint64_t i = 0; i < n; i++)
          new_sub_exprs.emplace_back(
            index2tc(array_type.subtype, p, gen_long(size->type, i)));
      sub_exprs = std::move(new_sub_exprs);
      continue;
    }

    /* An array of symbolic size cannot be expanded, and "some index holds the
     * address" is of no use as a fresh symbol: the condition is negated in the
     * leak claim, where the solver would pick an index that does not. The slots
     * the program stored to suffice, as each is a witness by itself. Leaving
     * one out, as for a store that is not an indexed one, can only report a
     * block that is still reachable, never hide a leak. */
    if (rest.size() + 2 != suffix.size())
      return {};
    std::vector<expr2tc> slots = written_indices(eq, object, 1);
    for (expr2tc &slot : slots)
      slot = index2tc(array_type.subtype, root, slot);
    sub_exprs = std::move(slots);
  }
  for (expr2tc &p : sub_exprs)
    if (!is_pointer_type(p))
      p = bitcast2tc(pointer_type2tc(get_empty_type()), p);
  return sub_exprs;
}

/* `g`, further restricted for a heap object `src` to while it is allocated: a
 * pointer left in freed memory reaches nothing, as reading it is itself
 * invalid. */
expr2tc while_allocated(
  const std::string &src,
  const std::map<std::string, expr2tc> &node_adr,
  const expr2tc &g)
{
  if (!has_prefix(src, "symex_dynamic::"))
    return g;
  const expr2tc live = not2tc(deallocated_obj2tc(node_adr.at(src)));
  return g ? and2tc(live, g) : live;
}

} // namespace

void goto_symext::add_memory_leak_checks()
{
  if (!memory_leak_check)
    return;

  std::function<expr2tc(expr2tc)> maybe_global_target;
  if (no_reachable_memleak)
  {
    /* We've been instructed to exclude any allocated dynamic object from the
     * memory-leak check that is still reachable via global symbols.
     *
     * So the idea is to go through all global symbols in the context and to
     * check where they point to via the value-set of the respective symbol.
     * This forms the set of targets reachable from global symbols. However,
     * reachable is a transitive relation, so we'll build a fixpoint by then
     * adding those symbols that are reachable in one step from the already
     * known globally-reachable ones. It's basically a breadth-first search.
     *
     * The targets (actually, their addresses) are collected in
     * 'globals_point_to'.
     *
     * The list 'globals' contains the new "frontier" of symbols left to check
     * for where they point to. Once it's empty, the fixpoint is reached.
     */
    fine_timet start_time = current_time();
    std::unordered_map<expr2tc, expr2tc, irep2_hash> globals_point_to;

    value_set_analysist va(ns);

    /* The value-set entries of all global symbols; these are the roots of the
     * "points-to" graph explored below.
     *
     * Every symbol S in that graph gets a condition encoding whether S is
     * globally reachable, i.e. whether the graph has a path from a globally
     * defined symbol to S. Throughout, an empty expression stands for 'true'.
     *
     * Crucially, this condition is later used in negated form as a constraint
     * for the solver, that is, "there is no path starting from global symbols
     * to the dynamic object and it is still allocated". For structures and
     * constant-size arrays this is not a big deal since the possible neighbours
     * can statically be encoded, but it poses problems for arrays with dynamic
     * size, see the comments about it in leak_root_pointers(). */
    std::list<value_sett::entryt> globals;
    value_set_analysist(ns, true).get_globals(globals);

    /* A dynamic object reachable only through an in-scope automatic variable of
     * an active call frame is NOT a leak: when __ESBMC_memory_leak_checks() is
     * invoked from exit()/abort() (or a __noreturn assert) the call stack is
     * still live, so SV-COMP valid-memtrack counts stack-reachable memory as
     * tracked. The static-globals roots above miss these; without them an
     * `argv` buffer that the entry harness allocates and keeps in main's own
     * local is wrongly reported as "forgotten memory" (issue #5138).
     *
     * We root reachability from the pointer-typed locals of every active frame
     * and then chase the pointer graph through heap objects, recording each
     * reachable object (and the condition under which it is reachable) into
     * globals_point_to alongside the global roots above.
     *
     * Heap buffers need a content-based chase in addition to the type-based
     * get_entries_rec(): the SV-COMP entry harness stores an array of `char *`
     * arguments into a single `malloc((argc+1)*8)` block, which ESBMC types as
     * a flat byte array. get_entries_rec() sees no pointer sub-component there
     * and would stop, leaking the argument strings. Instead, for each
     * constant-size object we read a pointer at every pointer-aligned offset
     * and OR same_object() over them: this reads the actual stored bytes
     * (sound -- a pointer the buffer no longer holds does not match) and, being
     * fully expanded, is negatable in the leak claim's `not(reachable)`
     * context. An object of symbolic size is read only where the program
     * stored to it. */
    const bool is_big_endian =
      (config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN);
    const BigInt ptr_bytes(config.ansi_c.pointer_width() / 8);
    const uint64_t max_slots = 1024;

    /* The points-to graph solved by the two phases below. An edge S -> T
     * carries only the *local* condition "some pointer sub-component of S
     * currently holds T's address"; how S itself was reached is phase 2's
     * business. Ordered so that the shape of the conditions built below does
     * not depend on the standard library's hashing. */
    std::map<std::string, edge_listt> out_edges;
    std::map<std::string, expr2tc> node_adr;

    /* The graph's roots, which carry the nil (unconditionally reachable)
     * condition. Only the globals as `get_globals` returned them qualify:
     * `globals` doubles as the frontier below, and an entry appended to it
     * later denotes an object reached *through* a root. Initialised in place so
     * that no later edit can quietly turn a heap object into a root, which
     * would mask a real leak. */
    const std::unordered_set<std::string> roots = [&globals] {
      std::unordered_set<std::string> r;
      for (const value_sett::entryt &e : globals)
        r.insert(e.identifier);
      return r;
    }();

    /* Objects whose contents are still to be read slot by slot, and those
     * already expanded (which also keeps this terminating on a cyclic heap). */
    std::vector<expr2tc> obj_work;
    std::unordered_set<std::string> expanded;
    size_t content_budget = 4096;

    /* Locals of the active frames are roots too (see below), but synthetic
     * ones, so they are kept apart from the globals taken above. */
    std::unordered_set<std::string> local_roots;

    /* Record `obj` as a graph node and expand it: by type here, and by content
     * via the worklist. */
    auto discover = [&](const expr2tc &obj) {
      const std::string name = to_symbol2t(obj).get_symbol_name();
      node_adr.emplace(name, address_of2tc(obj->type, obj));
      if (!expanded.insert(name).second)
        return;

      const size_t entries_before = globals.size();
      va.get_entries_rec(name, "", migrate_type_back(obj->type), globals);

      /* Read the contents only of an object whose type named no pointer
       * sub-component: where it did, the entries just appended already yield
       * every edge a slot read would, and duplicating them only grows the
       * formula. Slot reads are also the part worth budgeting -- each costs a
       * disjunct per slot -- whereas the type-based walk above is left uncapped
       * as it was before the two shared a graph. */
      if (globals.size() == entries_before && content_budget > 0)
      {
        content_budget--;
        obj_work.push_back(obj);
      }
    };

    for (const auto &local_frame : cur_state->call_stack)
    {
      for (const auto &lv : local_frame.local_variables)
      {
        const symbolt *lsym = ns.lookup(lv.base_name);
        if (lsym == nullptr || has_prefix(lsym->name, "__ESBMC_"))
          continue;

        /* Skip compiler-generated temporaries. A function-return temporary
         * such as `return_value$_malloc$N` keeps holding the pointer it
         * produced even after the source program has dropped its last
         * reference (e.g. `p = malloc(); p = NULL;`), so rooting reachability
         * from it would mask genuine leaks (unsound). Only source-level
         * automatic variables denote program-visible references; the frontend
         * names those `<file>@<line>@F@<func>@<var>` (no `$`) and reserves `$`
         * for synthetic symbols, so a `$` anywhere marks a temporary. Dropping
         * a real root we fail to recognise only costs precision (a residual
         * false positive), never soundness. */
        const std::string &lname = lv.base_name.as_string();
        if (lname.find('$') != std::string::npos)
          continue;

        type2tc lsym_type = migrate_symbol_type(*lsym);
        if (!is_pointer_type(lsym_type))
          continue;

        expr2tc lptr = symbol2tc(lsym_type, lv.base_name);
        local_frame.level1.get_ident_name(lptr);

        value_sett::object_mapt lpoints_to;
        cur_state->value_set.get_value_set_rec_cached(
          lptr, lpoints_to, "", lptr->type);

        /* The value set is flow-insensitive: lptr's entry still lists every
         * object it ever pointed at, even ones it no longer holds (e.g. after
         * `p = NULL`). To keep the leak check sound we must test the pointer's
         * *current* value, so L2-rename a copy of lptr to its SSA value here.
         * level1 was already applied via the owning frame above; level2 is
         * frame-independent, so renaming through the current state is correct.
         */
        expr2tc lptr_val = lptr;
        cur_state->level2.rename(lptr_val);

        for (auto it = lpoints_to.begin(); it != lpoints_to.end(); ++it)
        {
          expr2tc root_object = usable_root(cur_state->value_set.to_expr(it));
          if (is_nil_expr(root_object))
            continue;

          /* The local is unconditionally live; it points at root_object
           * exactly when same_object holds. Model the local itself as an
           * unconditionally reachable graph root so that phase 2 merges this
           * route with every other one into the object. */
          expr2tc adr = address_of2tc(root_object->type, root_object);
          /* The space keeps this synthetic key out of the symbol-name space
           * `out_edges` otherwise holds: a collision with a real object would
           * make that object an unconditional root, masking a leak. */
          const std::string lroot =
            "local root " + to_symbol2t(lptr).get_symbol_name();
          local_roots.insert(lroot);
          out_edges[lroot].emplace_back(
            to_symbol2t(root_object).get_symbol_name(),
            same_object2tc(lptr_val, adr));
          discover(root_object);
        }
      }
    }

    /* Reachability is computed in two phases.
     *
     * Phase 1 expands every (symbol, value-set suffix) entry exactly once and
     * records the points-to graph. An edge S -> T carries only the *local*
     * condition "some pointer sub-component of S currently holds T's address",
     * which is independent of how S itself was reached.
     *
     * Phase 2 then solves the reachability conditions on that graph as a least
     * fixpoint. Deriving a symbol's condition in place, from the single path
     * that happened to discover it first, gives its outgoing edges a condition
     * that is false on the executions reaching it by a longer route; a list
     * node behind a concurrently inserted predecessor was then reported as
     * forgotten memory (#6594). Merging the incoming paths of one frontier
     * level, as the previous fix for #2335 did, only covers routes of equal
     * length. */
    /* Visiting each entry only once also keeps phase 1 terminating on circular
     * data structures. */
    std::unordered_set<std::string> visited;
    const auto &eq = static_cast<const symex_target_equationt &>(*target);
    while (!globals.empty() || !obj_work.empty())
    {
      /* Objects discovered so far still need their contents expanded; a byte
       * buffer never yields a value-set entry, so this worklist is the only
       * thing that carries the walk past one. */
      while (!obj_work.empty())
      {
        const expr2tc obj = std::move(obj_work.back());
        obj_work.pop_back();
        add_content_edges(
          *cur_state,
          obj,
          ptr_bytes,
          is_big_endian,
          max_slots,
          eq,
          discover,
          out_edges);
      }
      if (globals.empty())
        break;

      const value_sett::entryt e = std::move(globals.front());
      globals.pop_front();
      if (!visited.emplace(e.identifier + e.suffix).second)
        continue;

      /* Unfortunately, we just have the symbol id and a suffix that's only
       * meaningful to the value-set analysis, but no type. However, we
       * need a type. So reconstruct the current state's version of a
       * symbol-expr referring to this symbol. */
      symbol_exprt sym_expr(e.identifier);
      expr2tc sym_expr2;
      migrate_expr(sym_expr, sym_expr2);

      /* Now obtain the type. */
      const symbolt *sym = ns.lookup(to_symbol2t(sym_expr2).thename);

      /* By "global" only user-defined symbols are meant. Internally used ones
       * we can ignore. */
      if (e.identifier == "argv'" || has_prefix(sym->name, "__ESBMC_"))
        continue;
      log_debug(
        "memcleanup",
        "memcleanup: obtaining value-set for global '{}' suffix '{}'",
        e.identifier,
        e.suffix);
      sym_expr2 = sym_expr2->with_type(migrate_symbol_type(*sym));
      const expr2tc object = sym_expr2;

      /* Rename so that it reflects the current state. */
      assert(cur_state->call_stack.size() >= 1);
      cur_state->rename(sym_expr2);

      /* Further below we'll look at the value-set of (the L1 version of)
       * sym_expr2 and compare the root-objects in it (via same_object2t) to
       * something in this symbol that is of pointer type. The symbol could
       * well be an array or a structure.
       *
       * The suffix from the value-set entry says to which sub-component(s)
       * (if any) of the object referred to by sym_expr2 this entry belongs.
       * Those sub-components are of pointer type and could point to objects
       * reachable further out. Construct expressions that refer into the
       * symbol based on the suffix so that we catch all the pointers. If
       * the suffix is empty, sym_expr2 already has pointer type. Otherwise
       * the symbol has a compound type. */
      const expr2tc root = sym_expr2;
      if (is_symbol2t(sym_expr2))
      {
        symbol2t &s = to_symbol2t(sym_expr2);
        if (s.rlevel == symbol2t::renaming_level::level2_global)
        {
          /* value-set assumes L1 symbols */
          s.rlevel = symbol2t::renaming_level::level1_global;
        }
      }

      /* Collect all objects reachable from 'globals' in 'points_to'. */
      value_sett::object_mapt points_to;
      /* Collect its value-set into 'points_to'. Since that's a map, this
       * will only add targets that are not already in there. */
      cur_state->value_set.get_value_set_rec_cached(
        sym_expr2, points_to, e.suffix, sym_expr2->type);

      const std::vector<expr2tc> sub_exprs =
        leak_root_pointers(root, to_symbol2t(object), e.suffix, points_to, eq);
      if (sub_exprs.empty()) /* this target is not to be handled */
        continue;

      /* Now add the new found symbols to 'globals_point_to' and also record
       * them in 'globals'. If they were known already, we don't need to handle
       * them again. */
      for (auto it = points_to.begin(); it != points_to.end(); ++it)
      {
        expr2tc target = cur_state->value_set.to_expr(it);
        /* A value-set entry can be unknown, invalid or a descriptor of an
         * object. */
        if (is_unknown2t(target))
        {
          log_debug("memcleanup-skip", "memcleanup: skipping target unknown2t");
          /* Treating 'unknown' as "could potentially point anywhere" generates
           * too many false positives. It will basically make the memory-leak
           * check useless since all dynamic objects could potentially still
           * be referenced. We ignore it for now and pretend that's OK because
           * dereference() with INTERNAL mode would also do that.
          has_unknown = true;
          globals.clear();
          break;
           */
          continue;
        }
        /* invalid targets are not objects, ignore those */
        if (is_invalid2t(target))
        {
          log_debug("memcleanup-skip", "memcleanup: skipping target invalid2t");
          continue;
        }

        assert(is_object_descriptor2t(target));
        expr2tc root_object = to_object_descriptor2t(target).get_root_object();

        /* null-objects, constant strings and functions are interesting for
         * neither the memory-leak check nor for finding more pointers to
         * enlarge the set of reachable objects */
        if (is_null_object2t(root_object))
        {
          log_debug(
            "memcleanup-skip", "memcleanup: skipping target null-object");
          continue;
        }
        if (is_constant_string2t(root_object))
        {
          log_debug(
            "memcleanup-skip", "memcleanup: skipping target constant-string");
          continue;
        }
        if (is_code_type(root_object))
        {
          log_debug(
            "memcleanup-skip", "memcleanup: skipping target of code type");
          continue;
        }

        log_debug(
          "memcleanup-skip",
          "memcleanup: found target '{}' of {} type",
          to_symbol2t(root_object).get_symbol_name(),
          get_type_id(root_object->type));

        /* Record the edge and, if new, obtain all the "entries" interesting
         * for the value-set analysis. An entry is interesting basically if
         * its type contains a pointer type. Those are also exactly the ones
         * interesting for the building the set of reachable objects. */
        expr2tc adr = address_of2tc(root_object->type, root_object);

        expr2tc same_as_e;
        for (const expr2tc &sub_expr : sub_exprs)
        {
          assert(is_pointer_type(sub_expr));
          expr2tc same = same_object2tc(sub_expr, adr);
          same_as_e = same_as_e ? or2tc(same_as_e, same) : same;
        }
        assert(same_as_e);

        assert(is_symbol2t(root_object));
        const std::string dst = to_symbol2t(root_object).get_symbol_name();
        out_edges[e.identifier].emplace_back(dst, same_as_e);
        discover(root_object);
      }
    }

    /* Phase 2: least fixpoint of the reachability conditions. Global symbols
     * are unconditionally reachable; every other symbol is reachable under the
     * disjunction, over its incoming edges, of (source reachable), (edge
     * condition) and, for a heap source, (source allocated). Propagating only
     * the disjuncts added by the previous round keeps each round's formula
     * linear in the number of edges.
     *
     * A symbol reachable in some execution is reachable there along a simple
     * path, and a simple path leaves its root once and thereafter only visits
     * pointed-at symbols, so `node_adr.size()` rounds cover every one of them.
     * On an acyclic heap the rounds run dry well before that; on a cyclic one
     * they do not, and the later rounds only re-derive disjuncts that the
     * simple-path ones already imply. */
    std::map<std::string, expr2tc> reach, delta;
    for (const std::string &r : roots)
      reach.emplace(r, expr2tc());
    for (const std::string &r : local_roots)
      reach.emplace(r, expr2tc());
    delta = reach;

    for (size_t round = 0; round < node_adr.size() && !delta.empty(); round++)
    {
      std::map<std::string, expr2tc> contrib;
      for (const auto &[src, reach_src] : delta)
      {
        auto eit = out_edges.find(src);
        if (eit == out_edges.end())
          continue;
        const expr2tc g_src = while_allocated(src, node_adr, reach_src);
        for (const auto &[dst, cond] : eit->second)
        {
          expr2tc g = g_src ? and2tc(g_src, cond) : cond;
          auto [cit, ins] = contrib.emplace(dst, g);
          if (!ins)
            cit->second = or2tc(cit->second, g);
        }
      }

      for (auto it = contrib.begin(); it != contrib.end();)
      {
        auto [rit, ins] = reach.emplace(it->first, it->second);
        if (!ins)
        {
          if (!rit->second)
          {
            /* Already unconditionally reachable, nothing left to propagate. */
            it = contrib.erase(it);
            continue;
          }
          rit->second = or2tc(rit->second, it->second);
        }
        ++it;
      }
      delta = std::move(contrib);
    }

    /* The fixpoint above ran enough rounds to reach every recorded target, so
     * each of them has a condition. A global symbol reachable from another
     * global carries the nil condition; 'maybe_global_target' below requires a
     * non-null one. */
    for (const auto &[k, adr] : node_adr)
    {
      const expr2tc &r = reach.at(k);
      expr2tc g = r ? r : gen_true_expr();
      expr2tc &pts = globals_point_to[adr];
      pts = pts ? or2tc(pts, g) : g;
    }

    if (
      log_debug(
        "memcleanup",
        "memcleanup: time: {}s, globals point to:",
        time2string(current_time() - start_time)))
      for (const auto &[e, g] : globals_point_to)
        log_debug(
          "memcleanup",
          "memcleanup:  {}",
          to_symbol2t(to_address_of2t(e).ptr_obj).get_symbol_name());

    maybe_global_target = [tgts = std::move(globals_point_to)](expr2tc obj) {
      expr2tc is_any;
      for (const auto &[e, g] : tgts)
      {
        /* 'obj' is the address of a statically known dynamic object; 'e' is
         * the address of an object found reachable from a global, and 'g' is
         * the condition under which 'e' is actually reachable. The object is
         * globally reachable here iff some reachable 'e' is the same object as
         * 'obj', i.e. the contribution of this target is g ∧
         * same_object(obj,e).
         *
         * The guard 'g' must ALWAYS be conjoined. Dropping it (as was done for
         * guards that are neither an and2t nor a bare same_object2t, e.g. the
         * or2t built when an object is reachable via more than one path) makes
         * same_object(obj,e) unconditional. Since 'obj' itself appears among
         * the targets, same_object(obj,obj) is trivially true, so 'targeted'
         * collapses to true and the object's leak claim becomes vacuous — a
         * missed leak (false VERIFICATION SUCCESSFUL) for memory that is in
         * fact orphaned on some path. See issue #5400.
         *
         * 'g' is non-null by construction: every entry recorded in 'tgts' above
         * carries the non-null reachability condition 'is_e'. */
        expr2tc same = and2tc(g, same_object2tc(obj, e));
        is_any = is_any ? or2tc(is_any, same) : same;
      }
      return is_any ? is_any : gen_false_expr();
    };
  }

  for (auto const &it : dynamic_memory)
  {
    // Don't check memory leak if the object is automatically deallocated
    if (it.auto_deallocd)
    {
      log_debug(
        "memcleanup-skip", "memcleanup: not considering auto-dealloc'd");
      continue;
    }

    // Assert that the allocated object was freed.
    expr2tc deallocd = deallocated_obj2tc(it.obj);

    // For each dynamic object we generate a condition checking
    // whether it has been deallocated.
    expr2tc eq = equality2tc(deallocd, gen_true_expr());

    expr2tc when = it.alloc_guard.as_expr();

    if (no_reachable_memleak)
    {
      expr2tc obj = get_base_object(it.obj);
      expr2tc adr = obj;
      if (!is_if2t(obj))
        adr = address_of2tc(obj->type, obj);
      expr2tc targeted = maybe_global_target(adr);
      when = and2tc(when, not2tc(targeted));
    }

    // Additionally, we need to make sure that we check the above condition
    // only for dynamic objects that were created from successful
    // memory allocations. This is because we always create a dynamic object for
    // each dynamic allocation, and the allocation success status
    // is described by a separate "allocation_guard".
    // (see "symex_mem" in
    // "goto-symex/engine/builtin_functions/memory_alloc.cpp").
    expr2tc cond = implies2tc(when, eq);

    replace_dynamic_allocation(cond);
    cur_state->rename(cond);
    claim(
      cond,
      "dereference failure: forgotten memory: " + get_pretty_name(it.name));
  }
}
