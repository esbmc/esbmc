#include <functional>
#include <unordered_set>
#include <goto-programs/goto_functions.h>

bool is_terminating_call(const irep_idt &identifier)
{
  static const std::unordered_set<std::string> terminators = {
    "exit",
    "_Exit",
    "quick_exit",
    "abort",
    "__assert_fail",
    "__assert_rtn",
    "__assert",
    "_wassert",
    "__builtin_unreachable"};
  const std::string &s = identifier.as_string();
  const std::string::size_type at = s.rfind('@');
  return terminators.count(at == std::string::npos ? s : s.substr(at + 1)) != 0;
}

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
