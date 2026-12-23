#include <algorithm>
#include <unordered_set>
#include <cassert>
#include <functional>
#include <optional>
#include <goto-programs/goto_functions.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/state/goto_symex_state.h>
#include <goto-symex/symex_invariant.h>
#include <goto-symex/equation/symex_target_equation.h>
#include <langapi/language_util.h>
#include <solvers/smt/smt_conv.h>
#include <util/expr/expr_util.h>
#include <util/expr/shared_subexpr.h>
#include <util/expr/type_byte_size.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>

namespace
{
struct equation_conversion_statet
{
  // Conjunction of all in-scope assumptions, as an expr2tc. Solver-AST
  // handling stays inside smt_convt: the equation only manipulates
  // expr2tc and lets convert_ast/assert_expr bridge to the solver.
  expr2tc assumpt_expr;
  // Negated discharge condition per kept assertion (or the path
  // assumption alone in vacuity mode). OR'd together and asserted once.
  std::vector<expr2tc> assertions;
  // Subterms already searched by register_sliced_addresses: steps share
  // them, so a per-step set would make the walk quadratic (#9150).
  std::unordered_set<const expr2t *> sliced_seen;
  // Whether a kept step casts an integer to a pointer. Without one, objects
  // registered for sliced steps only add layout constraints.
  bool has_int_to_pointer_cast = false;
};

/// Whether an object of @p type can hold a pointer. Conservative on an
/// unresolved tag.
bool holds_pointer(const type2tc &type)
{
  if (is_pointer_type(type) || is_symbol_type(type))
    return true;
  if (is_array_type(type) || is_vector_type(type))
    return holds_pointer(array_or_vector_subtype(type));
  if (!is_struct_type(type) && !is_union_type(type))
    return false;
  const std::vector<type2tc> members = struct_union_members(type);
  return std::any_of(members.begin(), members.end(), holds_pointer);
}

/// Whether @p root casts an integer other than a null pointer constant to a
/// pointer, or reads a pointer out of the bytes of another object, as a union
/// member or a memcpy into a pointer does (#10798). Subterms in @p seen are
/// skipped and added to it.
bool casts_int_to_pointer(
  const expr2tc &root,
  std::unordered_set<const expr2t *> &seen)
{
  bool found = false;
  std::function<void(const expr2tc &)> walk = [&](const expr2tc &e) {
    if (!e || found || !seen.insert(e.get()).second)
      return;
    if (is_typecast2t(e) && is_pointer_type(e->type))
    {
      const expr2tc &from = to_typecast2t(e).from;
      found = !is_pointer_type(from->type) &&
              !(is_constant_int2t(from) && to_constant_int2t(from).value == 0);
    }
    else if (
      is_byte_update2t(e) ||
      (is_member2t(e) && is_union_type(to_member2t(e).source_value->type)))
      found = holds_pointer(e->type);
    e->foreach_operand([&](const expr2tc &op) { walk(op); });
  };
  walk(root);
  return found;
}

bool casts_int_to_pointer(const expr2tc &root)
{
  std::unordered_set<const expr2t *> seen;
  return casts_int_to_pointer(root, seen);
}

/// The object at the root of the index/member chain @p obj selects from.
expr2tc address_base(expr2tc obj)
{
  while (is_index2t(obj) || is_member2t(obj))
    obj = is_index2t(obj) ? to_index2t(obj).source_value
                          : to_member2t(obj).source_value;
  return obj;
}

/// The object @p e takes the address of, when that object has static storage
/// duration (a literal, a static variable or a function); otherwise nil.
expr2tc static_address_base(const namespacet &ns, const expr2tc &e)
{
  if (!is_address_of2t(e))
    return expr2tc();
  // Unwrap index/member chains (e.g. &""[0]) to reach the literal base.
  const expr2tc obj = address_base(to_address_of2t(e).ptr_obj);
  const symbolt *sym =
    is_symbol2t(obj) ? ns.lookup(to_symbol2t(obj).thename) : nullptr;
  if (
    is_constant_string2t(obj) || is_constant_array2t(obj) ||
    (sym && (sym->static_lifetime || is_code_type(obj)) &&
     !sym->is_thread_local))
    return obj;
  return expr2tc();
}

/// Whether the size of @p type depends on a variable, as argv's argc + 1 does.
/// Symex renames that variable, so the object it registers has another type
/// than the one in the GOTO program.
bool has_variable_size(const namespacet &ns, const type2tc &type)
{
  try
  {
    expr2tc size = type_byte_size_expr(type, &ns);
    simplify(size);
    return !is_constant_int2t(size);
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
    return false;
  }
}

/// Registers the objects with static storage duration whose address @p root
/// takes. They exist throughout the program, so any int-to-ptr cast could
/// legitimately reach them regardless of where their address first appears
/// (#1539). Dynamic/automatic objects keep their original lazy registration to
/// avoid exposing later-allocated memory to earlier casts.
/// Shared subexpressions make an SSA step a DAG, not a tree -- a propagated
/// `with` chain over a nested array references itself once per store -- so an
/// unmemoised walk costs a number of paths exponential in the store count.
/// With @p from_goto, @p root is unrenamed, so the object is registered under
/// the level1_global name symex gives it.
void register_static_addresses(
  const namespacet &ns,
  smt_convt &smt_conv,
  const expr2tc &root,
  std::unordered_set<const expr2t *> &seen,
  bool from_goto = false)
{
  std::function<void(const expr2tc &)> walk = [&](const expr2tc &e) {
    if (!e || !seen.insert(e.get()).second)
      return;
    expr2tc obj = static_address_base(ns, e);
    // Only the base: converting an index of e would encode an SSA symbol
    // ahead of its assignment, which leaves a flattened tuple free (#10293).
    if (obj && !from_goto)
      smt_conv.convert_ast(address_of2tc(e->type, obj));
    // An object registered under two types gets two object numbers but one
    // pointer symbol, which makes the formula unsatisfiable.
    else if (obj && !has_variable_size(ns, obj->type))
    {
      if (is_symbol2t(obj))
        to_symbol2t(obj).rlevel = symbol_renaming_level::level1_global;
      smt_conv.convert_ast(address_of2tc(pointer_type2tc(obj->type), obj));
    }
    e->foreach_operand([&](const expr2tc &op) { walk(op); });
  };
  walk(root);
}

void pre_register_addresses(
  const namespacet &ns,
  smt_convt &smt_conv,
  symex_target_equationt::SSA_stepst::iterator begin,
  symex_target_equationt::SSA_stepst::iterator end)
{
  std::unordered_set<const expr2t *> seen;
  for (auto it = begin; it != end; ++it)
  {
    const symex_target_equationt::SSA_stept &step = *it;
    if (step.ignore)
      continue;
    for (const expr2tc *e : {&step.guard, &step.cond, &step.lhs, &step.rhs})
      register_static_addresses(ns, smt_conv, *e, seen);
    if (step.output_data)
      for (const expr2tc &arg : step.output_data->output_args)
        register_static_addresses(ns, smt_conv, arg, seen);
  }
}

void note_int_to_pointer_casts(
  equation_conversion_statet &state,
  symex_target_equationt::SSA_stepst::const_iterator begin,
  symex_target_equationt::SSA_stepst::const_iterator end)
{
  std::unordered_set<const expr2t *> seen;
  state.has_int_to_pointer_cast =
    state.has_int_to_pointer_cast ||
    std::any_of(begin, end, [&](const auto &step) {
      return !step.ignore && (casts_int_to_pointer(step.guard, seen) ||
                              casts_int_to_pointer(step.cond, seen) ||
                              casts_int_to_pointer(step.rhs, seen));
    });
}

/// Reports where the pointers the steps assign may come from, ahead of the
/// comparisons that depend on it.
void note_pointer_provenance(
  smt_convt &smt_conv,
  symex_target_equationt::SSA_stepst::const_iterator begin,
  symex_target_equationt::SSA_stepst::const_iterator end)
{
  smt_conv.track_pointer_provenance();
  for (auto it = begin; it != end; ++it)
    if (!it->ignore && it->is_assignment())
      smt_conv.note_pointer_provenance(it->lhs, it->rhs);
}

/// An automatic or dynamic object whose address a sliced step takes is still
/// exposed from that step on, so register it there, in program order, for a
/// later int-to-ptr cast to reach, as it does under --no-slice (#9272).
void register_sliced_addresses(
  const namespacet &ns,
  smt_convt &smt_conv,
  equation_conversion_statet &state,
  const symex_target_equationt::SSA_stept &step)
{
  if (!state.has_int_to_pointer_cast)
    return;
  std::unordered_set<const expr2t *> &seen = state.sliced_seen;
  std::function<void(const expr2tc &)> walk = [&](const expr2tc &e) {
    if (!e || !seen.insert(e.get()).second)
      return;
    if (is_address_of2t(e) && !static_address_base(ns, e))
    {
      const expr2tc obj = address_base(to_address_of2t(e).ptr_obj);
      // Only the base, and only of constant size: anything else would encode
      // SSA symbols the slicer may have left unassigned (#10293).
      if (is_symbol2t(obj) && !has_variable_size(ns, obj->type))
        smt_conv.convert_laid_out_lazily(
          address_of2tc(pointer_type2tc(obj->type), obj));
    }
    e->foreach_operand([&](const expr2tc &op) { walk(op); });
  };
  for (const expr2tc *e : {&step.guard, &step.cond, &step.rhs})
    walk(*e);
  if (step.output_data)
    for (const expr2tc &arg : step.output_data->output_args)
      walk(arg);
}

/// PathReachable asks only whether the path is feasible, ignoring the claim:
/// UNSAT over the kept claims means every discharge was vacuous. Satisfiable
/// asks whether the violation can be avoided, in the same shape the violation
/// query uses, so that negating the implication forces the execution guard --
/// conjoining `cond` instead would be satisfied by falsifying that free symbol,
/// which makes every claim look avoidable (issues #7585, #10642).
void encode_assertion(
  equation_conversion_statet &state,
  symex_target_equationt::SSA_stept &step,
  symex_target_equationt::assertion_modet mode)
{
  using mode_t = symex_target_equationt::assertion_modet;

  if (mode == mode_t::PathReachable)
  {
    step.cond_expr = state.assumpt_expr;
    state.assertions.push_back(state.assumpt_expr);
    return;
  }

  const expr2tc &claim =
    mode == mode_t::Satisfiable ? step.cond_neg : step.cond;
  step.cond_expr = implies2tc(state.assumpt_expr, claim);
  state.assertions.push_back(not2tc(step.cond_expr));
}

void convert_internal_step(
  const namespacet &ns,
  bool ssa_trace,
  bool ssa_smt_trace,
  unsigned &output_count,
  smt_convt &smt_conv,
  equation_conversion_statet &state,
  symex_target_equationt::SSA_stept &step,
  symex_target_equationt::assertion_modet mode)
{
  if (step.ignore)
  {
    register_sliced_addresses(ns, smt_conv, state, step);
    step.cond_expr = gen_true_expr();
    return;
  }

  if (ssa_trace)
  {
    std::ostringstream oss;
    step.output(ns, oss);
    log_status("{}", oss.str());
  }

  smt_conv.begin_step(step.guard, step.cond);

  if (step.is_assume() || step.is_assert() || step.is_branching())
  {
    smt_conv.convert_ast(step.cond);
    if (ssa_smt_trace)
      smt_conv.dump_expr(step.cond);
  }
  else if (step.is_assignment())
  {
    smt_conv.note_assignment(step.lhs, step.rhs);
    smt_conv.convert_assign(step.cond);
    if (ssa_smt_trace)
      smt_conv.dump_expr(step.cond);
  }
  else if (step.is_output())
  {
    symex_target_equationt::SSA_stept::output_datat &od = step.output_payload();
    od.converted_output_args.clear();
    for (const expr2tc &tmp : od.output_args)
    {
      if (is_constant_expr(tmp) || is_constant_string2t(tmp))
        od.converted_output_args.push_back(tmp);
      else
      {
        expr2tc sym =
          symbol2tc(tmp->type, "symex::output::" + i2string(output_count++));
        expr2tc eq = equality2tc(sym, tmp);
        smt_conv.convert_assign(eq);
        if (ssa_smt_trace)
          smt_conv.dump_expr(eq);
        od.converted_output_args.push_back(sym);
      }
    }
  }
  else if (step.is_renumber())
  {
    smt_conv.renumber_symbol_address(step.guard, step.lhs, step.rhs);
  }
  else if (!step.adds_no_constraint())
  {
    assert(0 && "Unexpected SSA step type in conversion");
  }
  smt_conv.end_step();

  if (step.is_assert())
  {
    encode_assertion(state, step, mode);
  }
  else if (step.is_assume())
  {
    state.assumpt_expr = and2tc(state.assumpt_expr, step.cond);
  }
  else
  {
    step.cond_expr = gen_true_expr();
  }
}
} // namespace

symex_target_equationt::symex_target_equationt(
  const symex_target_equationt &whole,
  const std::vector<sliced_stept> &slice)
  : claim_slice(&slice),
    ns(whole.ns),
    debug_print(whole.debug_print),
    ssa_trace(whole.ssa_trace),
    ssa_smt_trace(whole.ssa_smt_trace),
    output_count(whole.output_count)
{
  for (const sliced_stept &step : slice)
  {
    if (step.ignore)
    {
      // for_each_step hands out a cut step as the shared one.
      assert(
        step.cond.get() == step.step.cond.get() &&
        step.original_rhs.get() == step.step.original_rhs.get() &&
        step.hidden == step.step.hidden);
      continue;
    }
    SSA_stept &held = SSA_steps.emplace_back(step.step);
    held.cond = step.cond;
    held.original_rhs = step.original_rhs;
    held.ignore = false;
    held.hidden = step.hidden;
  }
}

void symex_target_equationt::debug_print_step(const SSA_stept &step) const
{
  std::ostringstream oss;
  step.output(ns, oss);
  log_debug("ssa", "{}", oss.str());
}

void symex_target_equationt::assignment(
  const expr2tc &guard,
  const expr2tc &lhs,
  const expr2tc &original_lhs,
  const expr2tc &rhs,
  const expr2tc &original_rhs,
  const sourcet &source,
  std::vector<stack_framet> stack_trace,
  const bool hidden,
  unsigned loop_number,
  const expr2tc &havoc_entry)
{
  assert(!is_nil_expr(lhs));

  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.lhs = lhs;
  SSA_step.original_lhs = original_lhs;
  SSA_step.original_rhs = original_rhs;
  SSA_step.rhs = rhs;
  SSA_step.hidden = hidden;
  SSA_step.cond = equality2tc(lhs, rhs);
  SSA_step.type = symex_targett::ASSIGNMENT;
  SSA_step.source = source;
  if (!stack_trace.empty())
    SSA_step.stack_trace_payload() = std::move(stack_trace);
  SSA_step.loop_number = loop_number;
  SSA_step.havoc_entry = havoc_entry;

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::output(
  const expr2tc &guard,
  const sourcet &source,
  const std::string &fmt,
  const std::list<expr2tc> &args)
{
  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.type = symex_targett::OUTPUT;
  SSA_step.source = source;
  auto &od = SSA_step.output_payload();
  od.output_args = args;
  od.format_string = fmt;

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::branching(
  const expr2tc &guard,
  const expr2tc &cond,
  const sourcet &source,
  const bool hidden,
  unsigned loop_number)
{
  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.cond = cond;
  SSA_step.hidden = hidden;
  SSA_step.type = symex_targett::BREANCHING;
  SSA_step.source = source;
  SSA_step.loop_number = loop_number;

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::assumption(
  const expr2tc &guard,
  const expr2tc &cond,
  const sourcet &source,
  unsigned loop_number)
{
  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.cond = cond;
  SSA_step.type = symex_targett::ASSUME;
  SSA_step.source = source;
  SSA_step.loop_number = loop_number;

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::assertion(
  const expr2tc &guard,
  const expr2tc &cond,
  const expr2tc &cond_neg,
  const std::string &msg,
  std::vector<stack_framet> stack_trace,
  const sourcet &source,
  unsigned loop_number,
  const irep_idt &instance,
  const expr2tc &pointer)
{
  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.cond = cond;
  SSA_step.cond_neg = cond_neg;
  SSA_step.type = symex_targett::ASSERT;
  SSA_step.source = source;
  SSA_step.comment = msg;
  if (!stack_trace.empty())
    SSA_step.stack_trace_payload() = std::move(stack_trace);
  SSA_step.loop_number = loop_number;
  SSA_step.instance = instance;
  SSA_step.pointer = pointer;

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::renumber(
  const expr2tc &guard,
  const expr2tc &symbol,
  const expr2tc &size,
  const sourcet &source)
{
  assert(is_symbol2t(symbol));
  assert(is_bv_type(size));
  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.lhs = symbol;
  SSA_step.rhs = size;
  SSA_step.type = symex_targett::RENUMBER;
  SSA_step.source = source;

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::event(
  const expr2tc &guard,
  step_typet type,
  const expr2tc &symbol,
  const sourcet &source,
  const expr2tc &old,
  const expr2tc &footprint,
  const expr2tc &touches)
{
  SSA_steps.emplace_back();
  SSA_stept &SSA_step = SSA_steps.back();

  SSA_step.guard = guard;
  SSA_step.lhs = symbol;
  SSA_step.rhs = old;
  SSA_step.original_lhs = footprint;
  SSA_step.original_rhs = touches;
  SSA_step.type = type;
  SSA_step.source = source;
  assert(SSA_step.is_event());

  if (debug_print)
    debug_print_step(SSA_step);
}

void symex_target_equationt::convert(smt_convt &smt_conv, assertion_modet mode)
{
  // Pre-register address-of'd static objects so int-to-ptr casts see them
  // regardless of source-level declaration order (see
  // pre_register_addresses for scope).
  pre_register_addresses(ns, smt_conv, SSA_steps.begin(), SSA_steps.end());

  // Show the solver every division's operand pair up front: the
  // modulus conversion lowers a remainder compositionally only when
  // the same operands are divided somewhere in the formula. One visited set
  // for all steps, as they share subterms and extend each other's guards
  // (#9150).
  {
    std::unordered_set<const expr2t *> division_seen;
    for (const auto &SSA_step : SSA_steps)
    {
      if (SSA_step.ignore)
        continue;
      smt_conv.note_division_operands(SSA_step.guard, division_seen);
      smt_conv.note_division_operands(SSA_step.rhs, division_seen);
      smt_conv.note_division_operands(SSA_step.cond, division_seen);
    }
  }

  note_pointer_provenance(smt_conv, SSA_steps.begin(), SSA_steps.end());

  equation_conversion_statet state;
  state.assumpt_expr = gen_true_expr();
  note_int_to_pointer_casts(state, SSA_steps.begin(), SSA_steps.end());

  for_each_step(
    [&](SSA_stept &step) {
      convert_internal_step(
        ns,
        ssa_trace,
        ssa_smt_trace,
        output_count,
        smt_conv,
        state,
        step,
        mode);
    },
    [&](const SSA_stept &step) {
      register_sliced_addresses(ns, smt_conv, state, step);
    });

  if (!state.assertions.empty())
    smt_conv.assert_expr(disjunction(state.assertions));
}

void symex_target_equationt::output(std::ostream &out) const
{
  for (const auto &SSA_step : SSA_steps)
  {
    SSA_step.output(ns, out);
    out << "--------------"
        << "\n";
  }
}

void symex_target_equationt::short_output(std::ostream &out, bool show_ignored)
  const
{
  for (const auto &SSA_step : SSA_steps)
  {
    SSA_step.short_output(ns, out, show_ignored);
  }
}

void symex_target_equationt::SSA_stept::dump() const
{
  std::ostringstream oss;
  output(*migrate_namespace_lookup, oss);
  log_status("{}", oss.str());
}

void symex_target_equationt::SSA_stept::output(
  const namespacet &ns,
  std::ostream &out) const
{
  if (source.is_set)
  {
    out << "Thread " << source.thread_nr;

    if (source.pc->location.is_not_nil())
      out << " " << source.pc->location << "\n";
    else
      out << "\n";
  }

  switch (type)
  {
  case symex_targett::ASSERT:
    out << "ASSERT"
        << "\n";
    break;
  case symex_targett::ASSUME:
    out << "ASSUME"
        << "\n";
    break;
  case symex_targett::OUTPUT:
    out << "OUTPUT"
        << "\n";
    break;
  case symex_targett::BREANCHING:
    out << "BRANCHING"
        << "\n";
    break;
  case symex_targett::ASSIGNMENT:
    out << "ASSIGNMENT (";
    out << (hidden ? "HIDDEN" : "") << ")\n";
    break;
  case symex_targett::SHARED_READ:
    out << "SHARED_READ " << to_symbol2t(lhs).get_symbol_name() << "\n";
    break;
  case symex_targett::SHARED_WRITE:
    out << "SHARED_WRITE " << to_symbol2t(lhs).get_symbol_name();
    if (!is_nil_expr(rhs))
      out << " updating " << to_symbol2t(rhs).get_symbol_name();
    out << "\n";
    break;
  case symex_targett::SPAWN:
    out << "SPAWN " << to_constant_int2t(lhs).as_ulong() << "\n";
    break;
  case symex_targett::JOIN:
    out << "JOIN "
        << (is_constant_int2t(lhs)
              ? std::to_string(to_constant_int2t(lhs).as_ulong())
              : from_expr(ns, "", lhs))
        << "\n";
    break;
  case symex_targett::ATOMIC_BEGIN:
    out << "ATOMIC_BEGIN\n";
    break;
  case symex_targett::ATOMIC_END:
    out << "ATOMIC_END\n";
    break;
  case symex_targett::LOCK:
    out << "LOCK " << to_symbol2t(lhs).get_symbol_name() << "\n";
    break;
  case symex_targett::UNLOCK:
    out << "UNLOCK " << to_symbol2t(lhs).get_symbol_name() << "\n";
    break;
  case symex_targett::BUSY:
    out << "BUSY " << to_symbol2t(lhs).get_symbol_name() << "\n";
    break;
  case symex_targett::RDLOCK:
    out << "RDLOCK " << to_symbol2t(lhs).get_symbol_name() << "\n";
    break;
  case symex_targett::RDBUSY:
    out << "RDBUSY " << to_symbol2t(lhs).get_symbol_name() << "\n";
    break;
  case symex_targett::HALT:
    out << "HALT\n";
    break;

  default:
    assert(
      type == symex_targett::SKIP && config.options.get_bool_option("ltl"));
  }

  if (is_assert() || is_assume() || is_assignment() || is_branching())
    out << print_with_shared_subexprs(cond, [&](const expr2tc &e) {
      return from_expr(ns, "", migrate_expr_back(e));
    }) << "\n";

  if (is_assert())
    out << comment << "\n";

  if (config.options.get_bool_option("ssa-guards"))
    out << "Guard: "
        << print_with_shared_subexprs(
             guard,
             [&](const expr2tc &e) {
               return from_expr(ns, "", migrate_expr_back(e));
             })
        << "\n";
}

void symex_target_equationt::SSA_stept::short_output(
  const namespacet &ns,
  std::ostream &out,
  bool show_ignored) const
{
  if ((is_assignment() || is_assert() || is_assume()) && show_ignored == ignore)
  {
    out << from_expr(ns, "", cond) << "\n";
  }
  else if (is_renumber())
  {
    out << "renumber: " << from_expr(ns, "", lhs) << "\n";
  }
}

void symex_target_equationt::push_ctx()
{
}

void symex_target_equationt::pop_ctx()
{
}

std::ostream &
operator<<(std::ostream &out, const symex_target_equationt &equation)
{
  equation.output(out);
  return out;
}

bool symex_target_equationt::check_for_duplicate_assigns() const
{
  std::map<std::string, unsigned int> countmap;

  for (const auto &SSA_step : SSA_steps)
    if (SSA_step.is_assignment())
    {
      // `assignment()` documents lhs as a symbol but only checks it is
      // non-nil. Skipping a non-symbol lhs would silently narrow the check
      // this function exists to perform, so state the precondition instead.
      SYMEX_INVARIANT(
        is_symbol2t(SSA_step.lhs), "an assignment step's lhs is not a symbol");
      countmap[to_symbol2t(SSA_step.lhs).get_symbol_name()]++;
    }

  bool well_formed = true;
  for (const auto &[name, count] : countmap)
    if (count != 1)
    {
      log_error("SSA name \"{}\" is defined {} times", name, count);
      well_formed = false;
    }

  return well_formed;
}

unsigned int symex_target_equationt::clear_assertions()
{
  unsigned int num_asserts = 0;

  for (SSA_stepst::iterator it = SSA_steps.begin(); it != SSA_steps.end(); ++it)
  {
    if (it->type == symex_targett::ASSERT)
    {
      SSA_stepst::iterator it2 = it;
      --it;
      SSA_steps.erase(it2);
      num_asserts++;
    }
  }

  return num_asserts;
}

// To be used by reconstruct_symbolic_expression
void symex_target_equationt::replace_rec(
  const SSA_stept &step,
  expr2tc &e,
  bool keep_local) const
{
  assert(step.is_assignment());
  if (is_symbol2t(e))
  {
    const std::string lhs_name = to_symbol2t(step.lhs).get_symbol_name();
    if (keep_local && lhs_name.find("goto_symex::") == std::string::npos)
      return;

    if (lhs_name == to_symbol2t(e).get_symbol_name())
      e = step.rhs;
  }

  e->Foreach_operand([&step, &keep_local, this](expr2tc &inner) {
    replace_rec(step, inner, keep_local);
  });
}

void symex_target_equationt::reconstruct_symbolic_expression(
  expr2tc &expr,
  bool keep_local_variables) const
{
  for (auto rit = SSA_steps.rbegin(); rit != SSA_steps.rend(); rit++)
  {
    if (!rit->is_assignment())
      continue;

    replace_rec(*rit, expr, keep_local_variables);
  }
}

struct runtime_encoded_equationt::solver_statet
{
  std::list<equation_conversion_statet> states;
};

runtime_encoded_equationt::runtime_encoded_equationt(
  const namespacet &_ns,
  smt_convt &_conv,
  scratch_solver_factoryt scratch)
  : symex_target_equationt(_ns),
    conv(_conv),
    solver_state(std::make_unique<solver_statet>()),
    scratch_solver(std::move(scratch))
{
  solver_state->states.emplace_back();
  solver_state->states.back().assumpt_expr = gen_true_expr();
  cvt_progress = SSA_steps.end();
  cvt_first = SSA_steps.end();
}

runtime_encoded_equationt::~runtime_encoded_equationt() = default;

/// Steps are converted as symex makes them, so a cast converted before a
/// static object's address first appears would miss that object (#9273):
/// when a reachable body has such a cast, register every such object the
/// reachable bodies take the address of up front.
void runtime_encoded_equationt::pre_register_addresses(
  const goto_functionst &goto_functions)
{
  std::vector<const goto_programt::instructiont *> reachable;
  for (const irep_idt &id : reachable_functions(goto_functions))
  {
    const auto it = goto_functions.function_map.find(id);
    if (it != goto_functions.function_map.end())
      for (const goto_programt::instructiont &i : it->second.body.instructions)
        reachable.push_back(&i);
  }
  if (std::none_of(reachable.begin(), reachable.end(), [](const auto *i) {
        return casts_int_to_pointer(i->code) || casts_int_to_pointer(i->guard);
      }))
    return;

  std::unordered_set<const expr2t *> seen;
  for (const goto_programt::instructiont *i : reachable)
  {
    register_static_addresses(ns, conv, i->code, seen, true);
    register_static_addresses(ns, conv, i->guard, seen, true);
  }
}

void runtime_encoded_equationt::flush_latest_instructions()
{
  if (SSA_steps.size() == 0)
    return;

  SSA_stepst::iterator run_it = cvt_progress;
  // Scenarios:
  // * We're at the start of running, in which case cvt_progress == end
  // * We're in the middle, but nothing is left to push, so run_it + 1 == end
  // * We're in the middle, and there's more to convert.
  if (run_it == SSA_steps.end())
  {
    run_it = SSA_steps.begin();
    cvt_first = run_it;
  }
  else
  {
    ++run_it;
    if (run_it == SSA_steps.end())
    {
      // There is in fact, nothing to do
      return;
    }
  }

  // Pre-register address-of'd static objects so int-to-ptr casts see them
  // regardless of source-level declaration order (see
  // pre_register_addresses for scope).
  ::pre_register_addresses(ns, conv, run_it, SSA_steps.end());

  note_pointer_provenance(conv, run_it, SSA_steps.end());
  note_int_to_pointer_casts(
    solver_state->states.back(), run_it, SSA_steps.end());

  // Now iterate from the start insn to convert, to the end of the list.
  for (; run_it != SSA_steps.end(); ++run_it)
    ::convert_internal_step(
      ns,
      ssa_trace,
      ssa_smt_trace,
      output_count,
      conv,
      solver_state->states.back(),
      *run_it,
      assertion_modet::Violated);

  --run_it;
  cvt_progress = run_it;
}

void runtime_encoded_equationt::push_ctx()
{
  flush_latest_instructions();

  // And push everything back.
  solver_state->states.push_back(solver_state->states.back());
  scoped_end_points.push_back(cvt_progress);
  conv.push_ctx();
}

void runtime_encoded_equationt::pop_ctx()
{
  SSA_stepst::iterator it = scoped_end_points.back();
  cvt_progress = it;

  // A context pushed before any step was encoded saved end(): drop every step.
  // Incrementing end() is undefined, though std::list wraps it to begin().
  it = it == SSA_steps.end() ? SSA_steps.begin() : std::next(it);

  SSA_steps.erase(it, SSA_steps.end());

  // The steps kept here were encoded before any slicing, and the next
  // interleaving shares them. A slicer run on the interleaving just finished
  // may have marked some ignored, which would drop them from its trace (#9688).
  for (SSA_stept &step : SSA_steps)
    step.ignore = false;

  conv.pop_ctx();
  scoped_end_points.pop_back();
  solver_state->states.pop_back();
}

void runtime_encoded_equationt::convert(
  smt_convt &smt_conv,
  assertion_modet mode)
{
  // The incremental path doesn't re-walk SSA_steps, so the per-assertion
  // path-assumption rewrite that vacuity mode needs cannot be applied here.
  // Fail loudly rather than producing normal-mode results under a vacuity
  // probe.
  (void)mode;
  assert(
    mode == assertion_modet::Violated &&
    "runtime_encoded_equationt::convert supports only the default mode");

  // Passes such as the --partial-order memory model splice constraints in
  // front of the steps symex already encoded. They constrain fresh symbols,
  // so asserting them outright equals assuming them in every claim.
  for (auto it = SSA_steps.begin();
       cvt_progress != SSA_steps.end() && it != cvt_first;
       ++it)
  {
    ::convert_internal_step(
      ns,
      ssa_trace,
      ssa_smt_trace,
      output_count,
      conv,
      solver_state->states.back(),
      *it,
      assertion_modet::Violated);
    if (it->is_assume() && !it->ignore)
      smt_conv.assert_expr(it->cond);
  }
  if (cvt_progress != SSA_steps.end())
    cvt_first = SSA_steps.begin();

  // Don't actually convert. We've already done most of the conversion by now
  // (probably), instead flush all unconverted instructions. We don't push
  // a context, because a) where do we unpop it, but b) we're never going to
  // build anything on top of this, so there's no gain by pushing it.
  flush_latest_instructions();

  // Finally, we also want to assert the set of assertions.
  if (!solver_state->states.back().assertions.empty())
    smt_conv.assert_expr(disjunction(solver_state->states.back().assertions));
}

std::shared_ptr<symex_targett> runtime_encoded_equationt::clone() const
{
  // Only permit cloning at the start of a run - there should never be any data
  // in this formula when it happens. Cloning needs to be supported so that a
  // reachability_treet can take a template equation and clone it ever time it
  // sets up a new exploration.
  assert(
    SSA_steps.size() == 0 &&
    "runtime_encoded_equationt shouldn't be "
    "cloned when it contains data");
  return std::shared_ptr<symex_targett>(
    new runtime_encoded_equationt(ns, conv, scratch_solver));
}

namespace
{
/// What two solves of a question, with it and with its negation asserted,
/// say about it; nullopt when both are unsatisfiable.
std::optional<tvt> question_verdict(smt_resultt asserted, smt_resultt negated)
{
  if (
    asserted == P_ERROR || asserted == P_SMTLIB || negated == P_ERROR ||
    negated == P_SMTLIB)
  {
    log_error("Solver returned error while asking question");
    abort();
  }
  if (asserted == P_SATISFIABLE && negated == P_SATISFIABLE)
    return tvt(tvt::TV_UNKNOWN);
  if (asserted == P_SATISFIABLE)
    return tvt(tvt::TV_TRUE);
  if (negated == P_SATISFIABLE)
    return tvt(tvt::TV_FALSE);
  return std::nullopt;
}

/// Whether @p e or its type needs the pointer, byte or union model, whose
/// encoding depends on what else the solver has seen.
bool needs_memory_model(
  const expr2tc &e,
  std::unordered_set<const expr2t *> &seen)
{
  if (!e || !seen.insert(e.get()).second)
    return false;
  if (
    holds_pointer(e->type) || is_union_type(e->type) || is_address_of2t(e) ||
    is_byte_extract2t(e) || is_byte_update2t(e) || is_dereference2t(e))
    return true;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || needs_memory_model(op, seen); });
  return found;
}

void collect_symbols(
  const expr2tc &e,
  std::unordered_set<const expr2t *> &seen,
  std::unordered_set<std::string> &names)
{
  if (!e || !seen.insert(e.get()).second)
    return;
  if (is_symbol2t(e))
    names.insert(to_symbol2t(e).get_symbol_name());
  e->foreach_operand(
    [&](const expr2tc &op) { collect_symbols(op, seen, names); });
}

/// A cone past this many assignments costs more to encode again than the
/// persistent solver costs to solve, which has them encoded already.
constexpr size_t max_scratch_cone = 100;
} // namespace

bool runtime_encoded_equationt::ask_scratch_solver(
  const expr2tc &question,
  tvt &verdict)
{
  if (!scratch_solver)
    return false;

  const expr2tc &path = solver_state->states.back().assumpt_expr;
  std::unordered_set<const expr2t *> seen;
  if (needs_memory_model(question, seen) || needs_memory_model(path, seen))
    return false;

  // Every assignment the question or the path assumptions depend on, found by
  // walking the SSA steps back from them. Leaving a constraint out only lets
  // the solver choose more, so a verdict from the cone also holds for the
  // whole path.
  std::unordered_set<std::string> needed;
  std::unordered_set<const expr2t *> collected;
  collect_symbols(question, collected, needed);
  collect_symbols(path, collected, needed);
  std::vector<SSA_stept *> cone;
  for (auto it = SSA_steps.rbegin(); it != SSA_steps.rend(); ++it)
  {
    if (!it->is_assignment() || it->ignore)
      continue;
    if (!needed.count(to_symbol2t(it->lhs).get_symbol_name()))
      continue;
    if (needs_memory_model(it->cond, seen))
      return false;
    collect_symbols(it->cond, collected, needed);
    cone.push_back(&*it);
    if (cone.size() > max_scratch_cone)
      return false;
  }

  const std::unique_ptr<smt_convt> scratch = scratch_solver();
  smt_convt &solver = *scratch;
  equation_conversion_statet state;
  state.assumpt_expr = gen_true_expr();
  unsigned output_count = 0;
  for (auto it = cone.rbegin(); it != cone.rend(); ++it)
    ::convert_internal_step(
      ns,
      false,
      false,
      output_count,
      solver,
      state,
      **it,
      assertion_modet::Violated);

  solver.convert_ast(question);
  solver.assert_expr(path);
  solver.push_ctx();
  solver.assert_expr(question);
  const smt_resultt asserted = solver.dec_solve();
  solver.pop_ctx();
  solver.push_ctx();
  solver.assert_expr(not2tc(question));
  const smt_resultt negated = solver.dec_solve();
  solver.pop_ctx();

  const std::optional<tvt> result = question_verdict(asserted, negated);
  if (!result)
    throw dual_unsat_exception();
  verdict = *result;
  return true;
}

tvt runtime_encoded_equationt::ask_solver_question(const expr2tc &question)
{
  flush_latest_instructions();
  tvt scratch_verdict;
  if (ask_scratch_solver(question, scratch_verdict))
    return scratch_verdict;

  // So - we have a formula, we want to work out whether it's true, false, or
  // unknown. Before doing anything, first push a context, as we'll need to
  // wipe some state afterwards.
  push_ctx();

  // Convert the question (must be a bool) at this outer context level so its
  // AST is cached above the two probe scopes below; otherwise each probe's
  // pop_ctx would drop the cache entry and force a re-conversion.
  assert(is_bool_type(question));
  conv.begin_step(gen_true_expr(), question);
  conv.convert_ast(question);
  conv.end_step();

  // The proposition also needs to be guarded with the in-program assumptions,
  // which are not necessarily going to be part of the state guard.
  conv.assert_expr(solver_state->states.back().assumpt_expr);
  // Once for both probes, which would otherwise each encode and solve it anew.
  conv.close_int_to_ptr();

  // Now, how to ask the question? We make an assertion, check it, pop it, then
  // check another.
  // Those assertions are just is-the-prop-true, is-the-prop-false. Valid
  // results are true, false, both.
  push_ctx();
  conv.assert_expr(question);
  const smt_resultt asserted = conv.dec_solve();
  pop_ctx();
  push_ctx();
  conv.assert_expr(not2tc(question));
  const smt_resultt negated = conv.dec_solve();
  pop_ctx();

  const std::optional<tvt> verdict = question_verdict(asserted, negated);
  pop_ctx();
  if (!verdict)
    throw dual_unsat_exception();
  return *verdict;
}
