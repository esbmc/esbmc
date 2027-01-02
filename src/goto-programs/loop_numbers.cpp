#include <goto-programs/loop_numbers.h>
#include <util/base/i2string.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/base/usr_utils.h>

std::pair<std::string, unsigned> loop_name(
  const goto_programt::instructiont &back_edge,
  const irep_idt &function,
  unsigned position)
{
  const auto &[id, index] =
    back_edge.source_loop.value_or(std::make_pair(function, position));
  return {usr_to_user_name(id.as_string()), index};
}

void show_loop_numbers(
  const goto_programt &goto_program,
  const std::string &function_name)
{
  unsigned position = 0;
  for (const auto &instruction : goto_program.instructions)
  {
    if (instruction.is_backwards_goto())
    {
      unsigned loop_id = instruction.loop_number;

      const auto [display_name, loop_index] =
        loop_name(instruction, function_name, position++);

      log_status(
        "goto-loop Loop {} ({}:{}):\n {}\n",
        loop_id,
        display_name,
        loop_index,
        instruction.location);
    }
  }
}

void show_loop_numbers(const goto_functionst &goto_functions)
{
  for (const auto &it : goto_functions.function_map)
    show_loop_numbers(it.second.body, it.first.as_string());
}
