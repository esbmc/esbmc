#include <goto-programs/abstract-interpretation/static_reachability.h>

#include <goto-programs/abstract-interpretation/interval_domain.h>
#include <util/base/prefix.h>

#include <fmt/format.h>

namespace
{
/// A function without a body whose call is a claim or writes through its
/// arguments, and whose address is taken; empty when there is none.
irep_idt unmodelled_pointer_target(const goto_functionst &functions)
{
  for (const irep_idt &id : address_taken_functions(functions))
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
  if (instruction.is_function_call())
  {
    const expr2tc &callee = to_code_function_call2t(instruction.code).function;
    if (
      is_symbol2t(callee) &&
      to_symbol2t(callee).thename == "c:@F@__ESBMC_unreachable")
      return "a call of __ESBMC_unreachable";
  }
  return "";
}
} // namespace

static_reachability_resultt static_reachability_check(
  const goto_functionst &goto_functions,
  const namespacet &ns,
  const optionst &options)
{
  if (spawns_threads(goto_functions))
    return {false, "the program may create threads"};

  const irep_idt target = unmodelled_pointer_target(goto_functions);
  if (!target.empty())
    return {false, fmt::format("the address of {} is taken", target)};

  optionst interval_options = options;
  interval_options.set_option("interval-analysis-eval-assumptions", true);
  interval_domaint::set_options(interval_options);
  ait<interval_domaint> analysis;
  analysis.enter_pointer_calls = true;
  analysis(goto_functions, ns);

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
