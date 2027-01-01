#include <functional>
#include <goto-programs/goto_functions.h>
#include <util/symtab/context.h>

std::unordered_set<irep_idt, irep_id_hash>
reachable_functions(const goto_functionst &goto_functions)
{
  std::unordered_set<irep_idt, irep_id_hash> seen{goto_functions.main_id()};
  std::vector<irep_idt> work{goto_functions.main_id()};
  std::function<void(const expr2tc &)> visit = [&](const expr2tc &e) {
    if (is_nil_expr(e))
      return;
    if (
      is_symbol2t(e) && is_code_type(e->type) &&
      seen.insert(to_symbol2t(e).thename).second)
      work.push_back(to_symbol2t(e).thename);
    e->foreach_operand([&visit](const expr2tc &op) { visit(op); });
  };
  while (!work.empty())
  {
    auto it = goto_functions.function_map.find(work.back());
    work.pop_back();
    if (it == goto_functions.function_map.end() || !it->second.body_available)
      continue;
    for (const auto &instr : it->second.body.instructions)
    {
      visit(instr.code);
      visit(instr.guard);
    }
  }
  return seen;
}

std::set<irep_idt>
collect_address_taken(const goto_functionst &gf, const contextt &context)
{
  std::set<irep_idt> taken;

  std::function<void(const expr2tc &)> scan = [&](const expr2tc &e) {
    if (is_nil_expr(e))
      return;
    if (is_address_of2t(e))
    {
      const expr2tc &obj = to_address_of2t(e).ptr_obj;
      if (is_symbol2t(obj) && is_code_type(obj->type))
        taken.insert(to_symbol2t(obj).thename);
    }
    e->foreach_operand(scan);
  };

  for (const auto &fn : gf.function_map)
    if (fn.second.body_available)
      for (const auto &ins : fn.second.body.instructions)
      {
        scan(ins.code);
        scan(ins.guard);
      }

  // Virtual tables live in the symbol table, not in any body: without this
  // the set would miss every virtual method and the result would be unsound.
  context.foreach_operand([&scan](const symbolt &s) { scan(s.get_value2()); });

  return taken;
}
