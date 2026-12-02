#include <goto-programs/goto_statistics.h>
#include <util/base/filesystem.h>
#include <util/message/message.h>

goto_statisticst collect_goto_statistics(const goto_functionst &functions)
{
  goto_statisticst stats;
  for (const auto &[name, function] : functions.function_map)
    for (const auto &instruction : function.body.instructions)
    {
      if (!instruction.is_backwards_goto())
        continue;

      const bool library = file_operations::is_bundled_source(
        instruction.location.get_file().as_string());
      ++(library ? stats.library_loops : stats.user_loops);
    }
  return stats;
}

void print_goto_statistics(const goto_statisticst &stats)
{
  log_status("GOTO loops (user): {}", stats.user_loops);
  log_status("GOTO loops (library): {}", stats.library_loops);
}
