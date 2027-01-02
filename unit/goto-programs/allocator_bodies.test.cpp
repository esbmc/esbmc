#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <util/irep/migrate.h>
#include "../testing-utils/goto_factory.h"

TEST_CASE(
  "an allocator's parameter names are kept on its symbol",
  "[goto-convert]")
{
  // #13861: a goto binary rebuilds a function's type from its symbol.
  std::string code =
    "void free(void *);\n"
    "int main() { void (*f)(void *) = free; f(0); return 0; }\n";
  program p =
    goto_factory::get_goto_functions(code, goto_factory::Architecture::BIT_64);

  const goto_functiont &f = p.functions.function_map.at("c:@F@free");
  REQUIRE(f.body_available);
  const type2tc stored =
    migrate_symbol_type(*p.context.find_symbol("c:@F@free"));
  const irep_idt &name = to_code_type(stored).argument_names.at(0);
  CHECK(!name.empty());
  CHECK(name == to_code_type(f.type).argument_names.at(0));
  CHECK(p.context.find_symbol(name) != nullptr);
}

TEST_CASE("an allocator only called by name gets no body", "[goto-convert]")
{
  std::string code =
    "void free(void *);\n"
    "int main() { free(0); return 0; }\n";
  program p =
    goto_factory::get_goto_functions(code, goto_factory::Architecture::BIT_64);
  CHECK_FALSE(p.functions.function_map.at("c:@F@free").body_available);
}

TEST_CASE(
  "a function with an allocator's name but not its type gets no body",
  "[goto-convert]")
{
  std::string code =
    "void free(int);\n"
    "int main() { void (*f)(int) = free; f(0); return 0; }\n";
  program p =
    goto_factory::get_goto_functions(code, goto_factory::Architecture::BIT_64);
  CHECK_FALSE(p.functions.function_map.at("c:@F@free").body_available);
}
