#include <goto-programs/partial_order_scope.h>
#include <goto-programs/spin_loop_reduction.h>
#include <irep2/irep2_utils.h>
#include <util/symtab/symbol_generator.h>

#include <algorithm>
#include <functional>
#include <map>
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

/// Whether \p e allocates, or has another effect than a nondet value.
bool has_side_effect(const expr2tc &e)
{
  if (is_nil_expr(e))
    return false;
  if (
    is_sideeffect2t(e) &&
    to_sideeffect2t(e).kind != sideeffect2t::allockind::nondet)
    return true;
  bool found = false;
  e->foreach_operand([&](const expr2tc &op) { found |= has_side_effect(op); });
  return found;
}

/// Finds the functions that leave no trace but the value they return: each
/// writes only its own locals, has no loop, and calls only such functions.
class reading_functionst
{
public:
  reading_functionst(const goto_functionst &functions, const namespacet &ns)
    : functions(functions), ns(ns)
  {
  }

  /// Whether \p code calls one of them by name.
  bool is_call(const expr2tc &code)
  {
    const expr2tc &callee = to_code_function_call2t(code).function;
    return is_symbol2t(callee) && contains(to_symbol2t(callee).thename);
  }

private:
  const goto_functionst &functions;
  const namespacet &ns;
  /// A function whose body is being read counts as writing: it is recursive.
  std::map<irep_idt, bool> known{{"c:@F@__ESBMC_yield", true}};

  bool contains(const irep_idt &name)
  {
    const auto [entry, unseen] = known.emplace(name, false);
    const auto fn = functions.function_map.find(name);
    if (
      unseen && fn != functions.function_map.end() && fn->second.body_available)
      entry->second = std::all_of(
        fn->second.body.instructions.begin(),
        fn->second.body.instructions.end(),
        [this](const auto &i) { return only_reads(i); });
    return entry->second;
  }

  bool only_reads(const goto_programt::instructiont &i)
  {
    if (i.is_goto())
      return !i.is_backwards_goto();
    if (i.is_assign())
      return writes_local(to_code_assign2t(i.code).target) &&
             !has_side_effect(to_code_assign2t(i.code).source);
    if (i.is_function_call())
      return writes_local(to_code_function_call2t(i.code).ret) &&
             is_call(i.code);
    return is_inert(i) || i.is_decl() || i.is_return() || i.is_end_function() ||
           i.is_atomic_begin() || i.is_atomic_end();
  }

  /// Whether \p lhs is nil or part of a local, and not reached by a pointer.
  bool writes_local(const expr2tc &lhs) const
  {
    if (is_nil_expr(lhs))
      return true;
    if (is_member2t(lhs))
      return writes_local(to_member2t(lhs).source_value);
    if (is_index2t(lhs))
      return is_array_type(to_index2t(lhs).source_value) &&
             writes_local(to_index2t(lhs).source_value);
    const symbolt *symbol =
      is_symbol2t(lhs) ? ns.lookup(to_symbol2t(lhs).thename) : nullptr;
    return symbol && !symbol->static_lifetime;
  }
};

/// Reads a loop's body and records what it writes: scalar locals that no
/// pointer reaches, and shared global scalars.
class body_readert
{
public:
  body_readert(
    spin_loopt &loop,
    const namespacet &ns,
    const std::set<irep_idt> &escaped,
    reading_functionst &readers)
    : loop(loop), ns(ns), escaped(escaped), readers(readers)
  {
  }

  /// Whether the loop may have the instruction \p it: an inert one, a branch
  /// inside the loop, a write it can record, a call of a function that only
  /// reads, or the start or end of an atomic section.
  bool accepts(targett it)
  {
    if (!tracks_section(*it))
      return false;
    switch (it->type)
    {
    case DECL:
      declared.insert(to_code_decl2t(it->code).value);
      return true;
    case GOTO:
      return branches_inside(
        it, loop.head->location_number, loop.back->location_number + 1);
    case ASSIGN:
      return record_write(it, to_code_assign2t(it->code).target);
    case FUNCTION_CALL:
    {
      const expr2tc &ret = to_code_function_call2t(it->code).ret;
      return readers.is_call(it->code) &&
             (is_nil_expr(ret) || record_write(it, ret));
    }
    case ATOMIC_BEGIN:
    case ATOMIC_END:
      return true;
    default:
      return is_inert(*it);
    }
  }

  bool in_section() const
  {
    return atomic;
  }

private:
  spin_loopt &loop;
  const namespacet &ns;
  const std::set<irep_idt> &escaped;
  reading_functionst &readers;
  std::set<irep_idt> declared, assigned;
  bool atomic = false;

  /// False if an atomic section is nested or a jump may enter or leave it,
  /// since an iteration might then end inside one.
  bool tracks_section(const goto_programt::instructiont &i)
  {
    if (atomic && (i.is_goto() || i.is_target()))
      return false;
    if (!i.is_atomic_begin() && !i.is_atomic_end())
      return true;
    const bool was_atomic = atomic;
    atomic = i.is_atomic_begin();
    return atomic != was_atomic;
  }

  bool record_write(targett it, const expr2tc &lhs)
  {
    if (!is_symbol2t(lhs) || !(is_number_type(lhs) || is_pointer_type(lhs)))
      return false;
    const irep_idt &name = to_symbol2t(lhs).thename;
    const symbolt *symbol = ns.lookup(name);
    if (!symbol || escaped.count(name))
      return false;
    if (symbol->static_lifetime)
    {
      if (!is_partial_order_global(ns, name))
        return false;
      loop.shared_writes.push_back(it);
    }
    else if (!declared.count(name) && assigned.insert(name).second)
      loop.locals.push_back(lhs);
    return true;
  }
};

/// The loop that ends in the backward goto \p back, if it is entered only at
/// its head, a body_readert accepts all of its body, and no iteration ends in
/// an atomic section.
std::optional<spin_loopt> analyse_loop(
  const goto_programt &body,
  targett back,
  const namespacet &ns,
  const std::set<irep_idt> &escaped,
  reading_functionst &readers)
{
  if (back->targets.size() != 1)
    return {};
  spin_loopt loop{back->get_target(), back, {}, {}};
  if (!entered_only_at_head(
        body, loop.head->location_number, back->location_number))
    return {};

  body_readert reader(loop, ns, escaped, readers);
  for (targett it = loop.head; it != back; ++it)
    if (!reader.accepts(it))
      return {};
  if (reader.in_section())
    return {};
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
  reading_functionst readers(goto_functions, ns);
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
        if (auto loop = analyse_loop(fn.body, it, ns, escaped, readers))
          loops.push_back(*loop);
    for (spin_loopt &loop : loops)
      cut_idle_iterations(loop, fn.body, context, names);
    reduced += loops.size();
  }
  if (reduced)
    goto_functions.update();
  return reduced;
}
