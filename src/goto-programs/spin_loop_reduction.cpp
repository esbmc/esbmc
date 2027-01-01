#include <goto-programs/partial_order_scope.h>
#include <goto-programs/spin_loop_reduction.h>
#include <irep2/irep2_utils.h>
#include <util/symtab/symbol_generator.h>

#include <functional>
#include <optional>
#include <set>
#include <vector>

namespace
{
using targett = goto_programt::targett;

struct spin_loopt
{
  targett head;
  targett back;
  /// Locals declared before the loop that its body assigns.
  std::vector<expr2tc> locals;
  /// The body's assignments to shared globals.
  std::vector<targett> shared_writes;
};

void collect_address_taken(const expr2tc &e, std::set<irep_idt> &out)
{
  if (is_nil_expr(e))
    return;
  if (is_symbol2t(e))
    return;
  if (is_address_of2t(e))
  {
    std::function<void(const expr2tc &)> symbols = [&](const expr2tc &op) {
      if (is_symbol2t(op))
        out.insert(to_symbol2t(op).thename);
      else if (!is_nil_expr(op))
        op->foreach_operand(symbols);
    };
    symbols(to_address_of2t(e).ptr_obj);
    return;
  }
  e->foreach_operand(
    [&](const expr2tc &op) { collect_address_taken(op, out); });
}

std::set<irep_idt> address_taken(const goto_programt &body)
{
  std::set<irep_idt> out;
  for (const auto &i : body.instructions)
  {
    collect_address_taken(i.guard, out);
    collect_address_taken(i.code, out);
  }
  return out;
}

/// A jump from outside into the loop's middle would skip the snapshot that
/// starts each iteration.
bool entered_only_at_head(
  const goto_programt &body,
  unsigned first,
  unsigned last)
{
  for (const auto &i : body.instructions)
    if (i.is_goto() && (i.location_number < first || i.location_number > last))
      for (const auto &t : i.targets)
        if (t->location_number > first && t->location_number <= last)
          return false;
  return true;
}

/// A forward branch whose targets lie in [first, last].
bool branches_inside(targett it, unsigned first, unsigned last)
{
  if (it->is_backwards_goto())
    return false;
  for (const auto &t : it->targets)
    if (t->location_number < first || t->location_number > last)
      return false;
  return true;
}

/// An instruction that neither writes nor transfers control.
bool is_inert(const goto_programt::instructiont &i)
{
  return i.is_skip() || i.is_location() || i.is_assert() || i.is_assume() ||
         i.type == DEAD || (i.is_other() && is_code_expression2t(i.code));
}

/// Records the assignment \p it in \p loop, if it writes a scalar local that
/// no pointer reaches or a shared global scalar.
bool record_assignment(
  spin_loopt &loop,
  targett it,
  const namespacet &ns,
  const std::set<irep_idt> &escaped,
  const std::set<irep_idt> &declared,
  std::set<irep_idt> &assigned)
{
  const expr2tc &lhs = to_code_assign2t(it->code).target;
  if (!is_symbol2t(lhs) || !(is_number_type(lhs) || is_pointer_type(lhs)))
    return false;
  const irep_idt &name = to_symbol2t(lhs).thename;
  const symbolt *symbol = ns.lookup(name);
  if (!symbol || escaped.contains(name))
    return false;
  if (symbol->static_lifetime)
  {
    if (!is_partial_order_global(ns, name))
      return false;
    loop.shared_writes.push_back(it);
  }
  else if (!declared.contains(name) && assigned.insert(name).second)
    loop.locals.push_back(lhs);
  return true;
}

/// The loop that ends in the backward goto \p back, if its body is
/// straight-line code and branches that stay inside it, with assignments only
/// to scalar locals that no pointer reaches and to shared global scalars.
std::optional<spin_loopt> analyse_loop(
  const goto_programt &body,
  targett back,
  const namespacet &ns,
  const std::set<irep_idt> &escaped)
{
  if (back->targets.size() != 1)
    return {};
  spin_loopt loop{back->get_target(), back, {}, {}};
  const unsigned first = loop.head->location_number;
  const unsigned last = back->location_number + 1;
  if (!entered_only_at_head(body, first, last - 1))
    return {};

  std::set<irep_idt> declared;
  std::set<irep_idt> assigned;
  for (targett it = loop.head; it != back; ++it)
  {
    if (it->is_decl())
      declared.insert(to_code_decl2t(it->code).value);
    else if (
      !(it->is_goto() && branches_inside(it, first, last)) && !is_inert(*it) &&
      !(it->is_assign() &&
        record_assignment(loop, it, ns, escaped, declared, assigned)))
      return {};
  }
  return loop;
}

goto_programt::instructiont
assignment(const expr2tc &lhs, const expr2tc &rhs, const targett &at)
{
  goto_programt::instructiont i(ASSIGN);
  i.code = code_assign2tc(lhs, rhs);
  i.location = at->location;
  i.function = at->function;
  return i;
}

/// Ends each iteration that writes no shared global and leaves the loop's
/// locals as it found them with an assumption that it does not happen: the
/// next iteration starts from the same state, so dropping the iteration loses
/// no behaviour. An iteration that leaves the loop is kept.
void cut_idle_iterations(
  spin_loopt &loop,
  goto_programt &body,
  contextt &context,
  symbol_generator &names)
{
  const targett out = std::next(loop.back);
  const bool top_test =
    loop.head->is_goto() && loop.head->targets.size() == 1 &&
    loop.head->get_target() == out && is_true(loop.back->guard);
  const targett start = top_test ? std::next(loop.head) : loop.head;

  expr2tc changed = gen_false_expr();
  for (const expr2tc &local : loop.locals)
  {
    const symbolt &old = names.new_symbol(context, local->type, "spin_old$");
    const expr2tc old_expr = symbol2tc(local->type, old.id);
    goto_programt::instructiont i = assignment(old_expr, local, start);
    body.insert_swap(start, i);
    changed = or2tc(changed, notequal2tc(local, old_expr));
  }

  if (!loop.shared_writes.empty())
  {
    const symbolt &flag =
      names.new_symbol(context, get_bool_type(), "spin_wrote$");
    const expr2tc wrote = symbol2tc(get_bool_type(), flag.id);
    for (const targett &w : loop.shared_writes)
      body.instructions.insert(
        std::next(w), assignment(wrote, gen_true_expr(), w));
    goto_programt::instructiont i = assignment(wrote, gen_false_expr(), start);
    body.insert_swap(start, i);
    changed = or2tc(changed, wrote);
  }

  goto_programt::instructiont cut(ASSUME);
  cut.guard = top_test ? changed : or2tc(not2tc(loop.back->guard), changed);
  cut.location = loop.back->location;
  cut.function = loop.back->function;
  body.insert_swap(loop.back, cut);
}
} // namespace

unsigned reduce_spin_loops(goto_functionst &goto_functions, contextt &context)
{
  const namespacet ns(context);
  symbol_generator names("partial_order::");
  unsigned reduced = 0;
  for (auto &[name, fn] : goto_functions.function_map)
  {
    if (!is_partial_order_user_function(name, fn))
      continue;
    const std::set<irep_idt> escaped = address_taken(fn.body);
    std::vector<spin_loopt> loops;
    for (targett it = fn.body.instructions.begin();
         it != fn.body.instructions.end();
         ++it)
      if (it->is_backwards_goto())
        if (auto loop = analyse_loop(fn.body, it, ns, escaped))
          loops.push_back(*loop);
    for (spin_loopt &loop : loops)
      cut_idle_iterations(loop, fn.body, context, names);
    reduced += loops.size();
  }
  if (reduced)
    goto_functions.update();
  return reduced;
}
