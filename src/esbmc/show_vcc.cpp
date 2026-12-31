#include <esbmc/bmc.h>
#include <fmt/format.h>
#include <iostream>

#include <langapi/language_util.h>
#include <langapi/languages.h>
#include <langapi/mode.h>
#include <util/expr/shared_subexpr.h>
#include <util/irep/migrate.h>

void bmct::show_vcc(std::ostream &out, const symex_target_equationt &eq)
{
  out << "\nVERIFICATION CONDITIONS:\n\n";

  languagest languages(ns, configured_language());
  auto print_shared = [&](const expr2tc &cond) {
    return print_with_shared_subexprs(cond, [&](const expr2tc &e) {
      std::string text;
      languages.from_expr(migrate_expr_back(e), text);
      return text;
    });
  };

  for (symex_target_equationt::SSA_stepst::const_iterator it =
         eq.SSA_steps.begin();
       it != eq.SSA_steps.end();
       ++it)
  {
    if (!it->is_assert() || it->ignore)
      continue;

    if (it->source.pc->location.is_not_nil())
      out << it->source.pc->location << "\n";

    if (!it->comment.empty())
      out << it->comment << "\n";

    symex_target_equationt::SSA_stepst::const_iterator p_it =
      eq.SSA_steps.begin();

    for (unsigned count = 1; p_it != it; ++p_it)
      if (p_it->is_assume() || p_it->is_assignment())
        if (!p_it->ignore)
        {
          const std::string string_value = print_shared(p_it->cond);
          out << "{-" << count << "} " << string_value << "\n";
          count++;
        }

    out << "|--------------------------"
        << "\n";

    const std::string string_value = print_shared(it->cond);
    out << "{" << 1 << "} " << string_value << "\n";

    out << "\n";
  }
}

void bmct::show_vcc(const symex_target_equationt &eq)
{
  const std::string &filename = options.get_option("output");

  if (filename.empty() || filename == "-")
  {
    show_vcc(std::cout, eq);
  }
  else
  {
    std::ofstream out(filename.c_str());
    if (!out)
      log_error("failed to open {}", filename);
    else
      show_vcc(out, eq);
  }
}
