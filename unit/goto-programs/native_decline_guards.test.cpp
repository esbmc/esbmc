/*******************************************************************
 Module: the native dispatcher's decline path

 convert_native_rec returns false for a statement slot that holds a
 non-code expression, and every enclosing statement passes the
 decline up. try_convert_body_native must then leave dest untouched,
 and a decline must not leave a scope-exit entry on the destructor
 stack, so the whole-body fallback re-converts from a clean state
 (frontends-to-irep2.md §92).
\*******************************************************************/

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include "../testing-utils/goto_factory.h"
#include <goto-programs/goto_convert_functions.h>
#include <util/irep/migrate.h>
#include <util/lang/c_types.h>
#include <irep2/irep2_utils.h>
#include <functional>

namespace
{
struct test_convertt : public goto_convert_functionst
{
  test_convertt(contextt &c, optionst &o, goto_functionst &f)
    : goto_convert_functionst(c, o, f)
  {
  }
  using goto_convert_functionst::try_convert_body_native;
  std::size_t destructor_depth() const
  {
    return targets.destructor_stack.size();
  }
};

locationt line(unsigned n)
{
  locationt loc;
  loc.set_file("test.c");
  loc.set_line(n);
  return loc;
}

const char *const SRC =
  "int x;\n"
  "int main(void) { return x; }\n";

using shapet = std::function<expr2tc(const expr2tc &stmt, const expr2tc &x)>;

// Convert `make(stmt)` as the body of a function and report whether the
// native dispatcher took it. A decline must leave dest empty and the
// destructor stack as it found it.
bool native_accepts(const shapet &make, bool code_operand)
{
  std::string src = SRC;
  program p =
    goto_factory::get_goto_functions(src, goto_factory::Architecture::BIT_64);
  const symbolt *x = p.context.find_symbol("c:@x");
  REQUIRE(x != nullptr);

  const expr2tc xe = symbol_expr2tc(*x);
  const type2tc int_t = migrate_type(int_type());
  const expr2tc code_stmt =
    code_assign2tc(xe, constant_int2tc(int_t, BigInt(1)), line(4));
  const expr2tc stmt = code_operand ? code_stmt : xe;

  const expr2tc body2 = code_block2tc(
    std::vector<expr2tc>{
      code_assign2tc(xe, constant_int2tc(int_t, BigInt(0)), line(3)),
      make(stmt, xe)},
    line(3),
    line(7));

  cmdlinet cmd = goto_factory::get_default_cmdline("test.c");
  optionst opts = goto_factory::get_default_options(cmd);
  goto_functionst functions;
  test_convertt conv(p.context, opts, functions);

  goto_programt dest;
  const bool taken = conv.try_convert_body_native(body2, dest);
  if (!taken)
  {
    CHECK(dest.instructions.empty());
    CHECK(conv.destructor_depth() == 0);
  }
  return taken;
}

void require_declined_only_for_non_code(const shapet &make)
{
  CHECK(native_accepts(make, true));
  CHECK_FALSE(native_accepts(make, false));
}
} // namespace

TEST_CASE("a non-code block operand is declined", "[goto-convert][irep2]")
{
  require_declined_only_for_non_code(
    [](const expr2tc &s, const expr2tc &) { return s; });
}

TEST_CASE("a non-code for init is declined", "[goto-convert][irep2]")
{
  require_declined_only_for_non_code([](const expr2tc &s, const expr2tc &) {
    return code_for2tc(
      s,
      gen_true_expr(),
      expr2tc(),
      code_block2tc(std::vector<expr2tc>{}, line(5), line(5)));
  });
}

TEST_CASE("a non-code label body is declined", "[goto-convert][irep2]")
{
  require_declined_only_for_non_code([](const expr2tc &s, const expr2tc &) {
    return code_label2tc(irep_idt("L"), s);
  });
}
