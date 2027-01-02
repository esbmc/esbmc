#include <goto-programs/abstract-interpretation/interval_bound_checks.h>
#include <irep2/irep2_utils.h>
#include <util/symtab/symbol_generator.h>

#include <map>

namespace
{
using targett = goto_programt::targett;

bool belongs_to_bound(const goto_programt::instructiont &i)
{
  const std::string comment = i.location.comment().as_string();
  return comment == interval_bound_comment || comment == lockstep_comment;
}

std::vector<targett> find_bounds(goto_functionst &goto_functions)
{
  std::vector<targett> bounds;
  Forall_goto_functions (f_it, goto_functions)
    Forall_goto_program_instructions (i_it, f_it->second.body)
      if (i_it->is_assume() && belongs_to_bound(*i_it))
        bounds.push_back(i_it);
  return bounds;
}

class check_buildert
{
public:
  check_buildert(interval_bound_checkst &checks, contextt &context)
    : checks(checks), context(context)
  {
  }

  void run()
  {
    Forall_goto_functions (f_it, checks.program)
      Forall_goto_program_instructions (i_it, f_it->second.body)
        // k-induction's copy of a claim at a loop head may be a call that ends
        // the program when the claim fails.
        if (
          i_it->is_assert() ||
          (i_it->restates && i_it->inductive_step_instruction))
        {
          const bool step_only = i_it->inductive_step_instruction;
          i_it->make_skip();
          i_it->inductive_step_instruction = step_only;
        }

    const std::vector<targett> bounds = find_bounds(checks.program);
    checks.uses.resize(bounds.size());
    for (std::size_t n = 0; n < bounds.size(); n++)
      number[&*bounds[n]] = n;

    Forall_goto_functions (f_it, checks.program)
      check_loop_heads(f_it->second.body);
    Forall_goto_functions (f_it, checks.program)
      Forall_goto_program_instructions (i_it, f_it->second.body)
        if (number.contains(&*i_it))
          check_at(f_it->second.body, i_it, expr2tc());
    checks.program.update();
  }

private:
  interval_bound_checkst &checks;
  contextt &context;
  /// The bounds no check has been placed for yet.
  std::map<const goto_programt::instructiont *, std::size_t> number;
  symbol_generator names{"c:@__ESBMC_interval_bound$"};

  goto_programt::instructiont
  assertion(std::size_t n, const expr2tc &guard, const locationt &location)
  {
    goto_programt::instructiont i;
    i.make_assertion(guard);
    i.location = location;
    i.location.comment(interval_bound_comment + " " + std::to_string(n));
    return i;
  }

  static goto_programt::instructiont
  assignment(const expr2tc &flag, const expr2tc &value, const targett &at)
  {
    goto_programt::instructiont i(ASSIGN);
    i.code = code_assign2tc(flag, value);
    i.location = at->location;
    i.function = at->function;
    return i;
  }

  /// Asserts the bound at \p t, where \p revisit holds if one is given, and
  /// then assumes it. Returns the assumption.
  targett check_at(goto_programt &body, targett t, const expr2tc &revisit)
  {
    const std::size_t n = number.at(&*t);
    number.erase(&*t);
    const expr2tc bound = t->guard;
    goto_programt::instructiont check = assertion(
      n,
      is_nil_expr(revisit) ? bound : or2tc(not2tc(revisit), bound),
      t->location);
    check.function = t->function;
    t->inductive_step_instruction = false;
    body.insert_swap(t, check);
    checks.uses[n].push_back(t);
    checks.uses[n].push_back(std::next(t));
    return std::next(t);
  }

  void check_loop_heads(goto_programt &body)
  {
    std::map<const goto_programt::instructiont *, unsigned> back_edges;
    std::vector<targett> loops;
    Forall_goto_program_instructions (i_it, body)
      if (i_it->is_backwards_goto() && i_it->targets.size() == 1)
      {
        loops.push_back(i_it);
        ++back_edges[&*i_it->targets.front()];
      }
    // Bounds at a head two loops share are checked where they stand.
    for (const targett &back : loops)
      if (back_edges.at(&*back->targets.front()) == 1)
        check_loop_head(body, back->targets.front(), back_edges);
  }

  void check_loop_head(
    goto_programt &body,
    const targett &head,
    const std::map<const goto_programt::instructiont *, unsigned> &heads)
  {
    // Past the head's own assumptions, a bound may belong to an inner loop.
    std::vector<targett> bounds;
    for (targett t = head; t->is_assume() && t->inductive_step_instruction &&
                           (t == head || !heads.contains(&*t));
         ++t)
      if (number.contains(&*t))
        bounds.push_back(t);
    if (bounds.empty())
      return;

    symbolt &symbol = names.new_symbol(context, get_bool_type());
    symbol.static_lifetime = true;
    const expr2tc revisit = symbol2tc(get_bool_type(), symbol.id);

    // A jump that enters the loop at its head skips these, and then the check
    // at the head has to hold on the first visit too.
    goto_programt entry;
    std::vector<std::size_t> entered;
    for (const targett &t : bounds)
    {
      entered.push_back(number.at(&*t));
      entry.instructions.push_back(
        assertion(entered.back(), t->guard, t->location));
      entry.instructions.back().function = t->function;
    }
    entry.instructions.push_back(assignment(revisit, gen_false_expr(), head));

    targett last;
    for (const targett &t : bounds)
      last = check_at(body, t, revisit);
    body.instructions.insert(
      std::next(last), assignment(revisit, gen_true_expr(), head));

    targett at = before_havoc(body, head);
    if (at == head)
      body.instructions.splice(head, entry.instructions);
    else
      body.insert_swap(at, entry);
    at = at == head ? std::prev(head, entered.size() + 1) : at;
    for (const std::size_t n : entered)
      checks.uses[n].push_back(at++);
  }

  /// The start of the havoc and the entry condition that k-induction placed
  /// right before \p head.
  static targett before_havoc(goto_programt &body, targett head)
  {
    while (head != body.instructions.begin())
    {
      const targett previous = std::prev(head);
      if (!previous->inductive_step_instruction || belongs_to_bound(*previous))
        break;
      head = previous;
    }
    return head;
  }
};
} // namespace

void interval_bound_checkst::drop(std::size_t i)
{
  bounds[i]->guard = gen_true_expr();
  for (const goto_programt::targett &use : uses[i])
    use->guard = gen_true_expr();
}

interval_bound_checkst
check_interval_bounds(goto_functionst &goto_functions, contextt &context)
{
  interval_bound_checkst checks;
  checks.program = goto_functions;
  checks.bounds = find_bounds(goto_functions);
  check_buildert(checks, context).run();
  return checks;
}
