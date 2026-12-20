#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include "../testing-utils/goto_factory.h"
#include <goto-programs/goto_loops.h>

namespace
{
using membert = std::unordered_set<const goto_programt::instructiont *>;

const goto_programt &main_body(program &P)
{
  for (const auto &[name, function] : P.functions.function_map)
    if (name == "c:@F@main")
      return function.body;
  FAIL("no main");
  std::abort();
}

/// The members of each loop of \p body, outermost first.
std::vector<membert> loops_of(const goto_programt &body)
{
  std::vector<membert> loops;
  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
    if (it->is_backwards_goto())
      loops.push_back(loop_members(body, it->targets.front(), it));
  std::reverse(loops.begin(), loops.end());
  return loops;
}

/// The members of the loop whose head comes first in \p body.
membert first_loop(const goto_programt &body)
{
  auto back = body.instructions.end();
  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
    if (
      it->is_backwards_goto() && (back == body.instructions.end() ||
                                  it->targets.front()->location_number <
                                    back->targets.front()->location_number))
      back = it;
  REQUIRE(back != body.instructions.end());
  return loop_members(body, back->targets.front(), back);
}

/// Whether \p members holds an assignment to the variable named \p var.
bool assigns(const goto_programt &body, const membert &members, char var)
{
  const std::string suffix = std::string("@") + var;
  for (const auto &instr : body.instructions)
    if (instr.is_assign() && members.count(&instr))
    {
      const expr2tc &target = to_code_assign2t(instr.code).target;
      if (!is_symbol2t(target))
        continue;
      const std::string name = to_symbol2t(target).get_symbol_name();
      if (
        name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
        return true;
    }
  return false;
}
} // namespace

TEST_CASE("loop_members follows the loop, not its layout", "[goto_loops]")
{
  SECTION("A while loop holds its body and not what follows it")
  {
    std::istringstream src(
      "int main() { int i = 0, a = 0, b = 0;"
      "  while (i < 10) { a = 1; i++; }"
      "  b = 1; return 0; }");
    program P = goto_factory::get_goto_functions(src);
    const goto_programt &body = main_body(P);
    const auto loops = loops_of(body);
    REQUIRE(loops.size() == 1);
    CHECK(assigns(body, loops[0], 'a'));
    CHECK_FALSE(assigns(body, loops[0], 'b'));
  }

  SECTION("An exit path laid out before the latch is not in the loop")
  {
    std::istringstream src(
      "int main() { unsigned i = 0; int a = 0, b = 0;"
      "head: if (i == 10) goto out; goto latch;"
      "out: a = 1; return 0;"
      "latch: b = 1; i++; goto head; }");
    program P = goto_factory::get_goto_functions(src);
    const goto_programt &body = main_body(P);
    const auto loops = loops_of(body);
    REQUIRE(loops.size() == 1);
    CHECK_FALSE(assigns(body, loops[0], 'a'));
    CHECK(assigns(body, loops[0], 'b'));
  }

  SECTION("A body block laid out past the back edge is in the loop")
  {
    std::istringstream src(
      "int nondet_int(); int main() { int a = 0, b = 0;"
      "head: if (!nondet_int()) goto done; goto body;"
      "latch: goto head;"
      "body: a = 1; goto latch;"
      "done: b = 1; return 0; }");
    program P = goto_factory::get_goto_functions(src);
    const goto_programt &body = main_body(P);
    // `goto latch` is a back edge too; the loop through `head` is the outer.
    const membert loop = first_loop(body);
    CHECK(assigns(body, loop, 'a'));
    CHECK_FALSE(assigns(body, loop, 'b'));
  }

  SECTION("Two back edges to one head make one loop")
  {
    std::istringstream src(
      "int nondet_int(); int main() { int a = 0, b = 0;"
      "head: if (nondet_int()) { a = 1; goto head; }"
      "  if (nondet_int()) { b = 1; goto head; }"
      "  return 0; }");
    program P = goto_factory::get_goto_functions(src);
    const goto_programt &body = main_body(P);
    const auto loops = loops_of(body);
    REQUIRE(loops.size() == 2);
    for (const membert &loop : loops)
    {
      CHECK(assigns(body, loop, 'a'));
      CHECK(assigns(body, loop, 'b'));
    }
  }

  SECTION("A back edge that falls through into a head is not one of its own")
  {
    std::istringstream src(
      "int main() { int i = 0, j, k = 0, a = 0, b = 0;"
      "  while (i < 3) {"
      "    j = 0; do { a = 1; j++; } while (j < 3);"
      "    while (k < 3) { b = 1; k++; }"
      "    i++; }"
      "  return 0; }");
    program P = goto_factory::get_goto_functions(src);
    const goto_programt &body = main_body(P);
    const auto loops = loops_of(body);
    REQUIRE(loops.size() == 3);
    CHECK(assigns(body, loops[1], 'b'));
    CHECK_FALSE(assigns(body, loops[1], 'a'));
  }

  SECTION("An outer loop holds its inner loop, which holds only its own body")
  {
    std::istringstream src(
      "int main() { int i = 0, j, a = 0, b = 0;"
      "  while (i < 3) { j = 0; while (j < 3) { a = 1; j++; } b = 1; i++; }"
      "  return 0; }");
    program P = goto_factory::get_goto_functions(src);
    const goto_programt &body = main_body(P);
    const auto loops = loops_of(body);
    REQUIRE(loops.size() == 2);
    CHECK(assigns(body, loops[0], 'a'));
    CHECK(assigns(body, loops[0], 'b'));
    CHECK(assigns(body, loops[1], 'a'));
    CHECK_FALSE(assigns(body, loops[1], 'b'));
  }
}
