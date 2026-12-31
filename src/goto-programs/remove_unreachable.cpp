#include <goto-programs/remove_unreachable.h>
#include <set>
#include <stack>
#include <util/base/prefix.h>

// Kani's reachability_check and cover assertions are `ASSERT false` probes
// that the program is expected to run past.
static bool is_informational_probe(const goto_programt::instructiont &i)
{
  if (!i.is_assert() || !is_false(i.guard))
    return false;
  const irep_idt cls = i.location.get("property_class");
  return cls == "reachability_check" || cls == "cover";
}

// This method iterates through all GOTO functions in the program
// and removes all unreachable instructions from each of them.
// (Note that we do not attempt to detect and remove unused functions yet.)
void remove_unreachable(
  goto_functionst &goto_functions,
  bool continue_past_failed_assertions)
{
  for (auto &fun_it : goto_functions.function_map)
    remove_unreachable(fun_it.second, continue_past_failed_assertions);
}

// This removes all unreachable instructions from the body
// (i.e., GOTO program) of the given GOTO function.
void remove_unreachable(
  goto_functiont &goto_function,
  bool continue_past_failed_assertions)
{
  remove_unreachable(goto_function.body, continue_past_failed_assertions);
}

// This removes all unreachable instructions in the given GOTO
// program. An instruction is deemed to be reachable if it is
// a successor of another instruction.
void remove_unreachable(
  goto_programt &goto_program,
  bool continue_past_failed_assertions)
{
  std::set<goto_programt::const_targett> reachable;
  std::stack<goto_programt::const_targett> working;

  working.emplace(goto_program.instructions.begin());

  // Building a set of reachable instructions.
  // Note that the first instruction in the GOTO program is considered to be
  // always reachable.
  while (!working.empty())
  {
    goto_programt::const_targett t = working.top();
    working.pop();

    if (
      reachable.find(t) == reachable.end() &&
      t != goto_program.instructions.end())
    {
      reachable.insert(t);
      goto_programt::const_targetst successors;
      goto_program.get_successors(t, successors);
      if (is_informational_probe(*t))
        successors.push_back(std::next(t));

      for (goto_programt::const_targetst::const_iterator s_it =
             successors.begin();
           s_it != successors.end();
           ++s_it)
        working.push(*s_it);
    }
  }

  // Removing all the instructions that do not appear in the constructed
  // reachable set. Note that we never remove the END_FUNCTION instructions
  // (even when they are unreachable)
  auto it = goto_program.instructions.begin();
  while (it != goto_program.instructions.end())
  {
    if (reachable.find(it) == reachable.end() && !it->is_end_function())
    {
      if (
        !continue_past_failed_assertions &&
        it != goto_program.instructions.begin() && std::prev(it)->is_assert() &&
        is_false(std::prev(it)->guard))
      {
        it->make_assumption(gen_false_expr());
        ++it;
      }
      else
        it = goto_program.instructions.erase(it);
    }
    else
      ++it;
  }
}
