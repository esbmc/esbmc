#include <goto-programs/abstract-interpretation/static_reachability.h>

#include <goto-programs/abstract-interpretation/interval_domain.h>
#include <irep2/irep2_utils.h>
#include <util/base/prefix.h>
#include <util/symtab/namespace.h>

#include <fmt/format.h>
#include <set>

namespace
{
class reachability_analysist : public ait<interval_domaint>
{
protected:
  using ait<interval_domaint>::fixedpoint;

  /// The call-by-call fixpoint can stop short in mutually recursive functions,
  /// so repeat every reached edge until no state changes.
  void fixedpoint(const goto_functionst &goto_functions, const namespacet &ns)
    override
  {
    sequential_fixedpoint(goto_functions, ns);
    for (bool changed = true; changed;)
    {
      changed = false;
      forall_goto_functions (f_it, goto_functions)
        forall_goto_program_instructions (i_it, f_it->second.body)
          if (!get_state(i_it).is_bottom())
          {
            working_sett successors;
            changed |=
              visit(i_it, successors, f_it->second.body, goto_functions, ns);
          }
    }
  }
};

/// The functions whose address reachable code takes.
std::set<irep_idt> functions_behind_pointers(const goto_functionst &functions)
{
  std::unordered_set<irep_idt, irep_id_hash> taken;
  for (const irep_idt &id : reachable_functions(functions))
  {
    const auto f = functions.function_map.find(id);
    if (f == functions.function_map.end())
      continue;
    forall_goto_program_instructions (it, f->second.body)
    {
      get_address_taken(it->code, taken);
      get_address_taken(it->guard, taken);
    }
  }

  std::set<irep_idt> result;
  for (const irep_idt &id : taken)
  {
    if (functions.function_map.count(id))
      result.insert(id);
  }
  return result;
}

/// Inserts \p expr before \p position, so that the addresses it takes still
/// count as taken.
void keep_expression(
  goto_programt &body,
  goto_programt::targett position,
  const expr2tc &expr)
{
  const goto_programt::targett kept = body.insert(position);
  kept->make_other();
  kept->code = code_expression2tc(expr);
  kept->location = position->location;
  kept->function = position->function;
}

/// Replaces each call through a function pointer by a call to a new function
/// that calls any one of the functions a pointer can hold.
void resolve_pointer_calls(goto_functionst &functions, contextt &context)
{
  const irep_idt name = "static_reachability::pointer_call";
  const type2tc type = code_type2tc(
    std::vector<type2tc>(), get_empty_type(), std::vector<irep_idt>(), false);
  const expr2tc call = code_function_call2tc(
    expr2tc(), symbol2tc(type, name), std::vector<expr2tc>());

  Forall_goto_functions (f_it, functions)
  {
    goto_programt &body = f_it->second.body;
    Forall_goto_program_instructions (it, body)
    {
      if (
        !it->is_function_call() ||
        is_symbol2t(to_code_function_call2t(it->code).function))
        continue;
      const code_function_call2t original = to_code_function_call2t(it->code);
      it->code = call;
      keep_expression(body, it, original.function);
      for (const expr2tc &operand : original.operands)
        keep_expression(body, it, operand);
      const expr2tc &ret = original.ret;
      if (is_nil_expr(ret))
        continue;
      goto_programt::instructiont assign;
      assign.make_assignment();
      assign.code = code_assign2tc(ret, gen_nondet(ret->type));
      assign.location = it->location;
      assign.function = it->function;
      it = body.instructions.insert(std::next(it), assign);
    }
  }
  goto_functiont dispatch;
  dispatch.type = type;
  dispatch.body_available = true;
  const goto_programt::targett end =
    dispatch.body.add_instruction(END_FUNCTION);
  for (const irep_idt &id : functions_behind_pointers(functions))
  {
    if (!functions.function_map.at(id).body_available)
      continue;
    const type2tc &callee = functions.function_map.at(id).type;
    const goto_programt::targett enter = dispatch.body.insert(end);
    enter->make_function_call(code_function_call2tc(
      expr2tc(),
      symbol2tc(callee, id),
      std::vector<expr2tc>(to_code_type(callee).arguments.size())));
    const goto_programt::targett leave = dispatch.body.insert(end);
    leave->make_goto(end, gen_true_expr());
    const goto_programt::targett next = dispatch.body.insert(end);
    next->make_skip();
    dispatch.body.insert(enter)->make_goto(next, gen_nondet(get_bool_type()));
  }
  dispatch.update_instructions_function(name);
  functions.function_map[name] = dispatch;

  symbolt symbol;
  symbol.id = name;
  symbol.name = name;
  symbol.set_type(migrate_type_back(type));
  context.move_symbol_to_context(symbol);
}

/// A function without a body whose call is a claim or writes through its
/// arguments, and whose address is taken; empty when there is none.
irep_idt unmodelled_pointer_target(const goto_functionst &functions)
{
  for (const irep_idt &id : functions_behind_pointers(functions))
    if (
      !functions.function_map.at(id).body_available &&
      (id == "c:@F@reach_error" || id == "c:@F@__VERIFIER_error" ||
       has_prefix(id.as_string(), "c:@F@__assert") ||
       id.as_string().find("printf") != std::string::npos ||
       first_written_argument(id)))
      return id;
  return irep_idt();
}

/// The claim at \p instruction that rules out a proof.
std::string obstacle(
  const goto_programt::instructiont &instruction,
  const interval_domaint &state)
{
  if (
    instruction.is_assert() &&
    !interval_domaint::eval_boolean_expression(instruction.guard, state)
       .is_true())
    return "a claim that may fail";
  if (
    instruction.is_function_call() &&
    to_symbol2t(to_code_function_call2t(instruction.code).function).thename ==
      "c:@F@__ESBMC_unreachable")
    return "a call of __ESBMC_unreachable";
  return "";
}
} // namespace

static_reachability_resultt static_reachability_check(
  goto_functionst goto_functions,
  contextt &context,
  const optionst &options)
{
  if (spawns_threads(goto_functions))
    return {false, "the program may create threads"};

  const irep_idt target = unmodelled_pointer_target(goto_functions);
  if (!target.empty())
    return {false, fmt::format("the address of {} is taken", target)};

  resolve_pointer_calls(goto_functions, context);
  goto_functions.update();

  optionst interval_options = options;
  interval_options.set_option("interval-analysis-eval-assumptions", true);
  interval_domaint::set_options(interval_options);
  reachability_analysist analysis;
  analysis(goto_functions, namespacet(context));

  forall_goto_functions (f_it, goto_functions)
    forall_goto_program_instructions (it, f_it->second.body)
    {
      const interval_domaint &state = analysis[it];
      if (state.is_bottom())
        continue;
      const std::string found = obstacle(*it, state);
      if (!found.empty())
        return {
          false,
          fmt::format("{} is reached at {}", found, it->location.as_string())};
    }
  return {true, ""};
}
