/*******************************************************************
 Module: the native dispatcher's non-code statement slot

 A statement slot that holds a non-code expression has no meaning in
 the legacy converter either, so the native dispatcher aborts on it
 instead of handing the body to the whole-body fallback
 (frontends-to-irep2.md §92, §93). A code operand in the same slot is
 taken natively.
\*******************************************************************/

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include "../testing-utils/goto_factory.h"
#include <goto-programs/goto_convert_functions.h>
#include <util/irep/migrate.h>
#include <util/lang/c_types.h>
#include <irep2/irep2_utils.h>
#include <functional>
// Windows lacks fork() and <sys/wait.h>, so the abort half is POSIX-only.
#if !defined(_WIN32)
#  include <csignal>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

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

// Convert `make(stmt)` as the body of a function. A code operand must be
// taken natively; a non-code one must abort the process, which is observed
// in a forked child.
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

  if (code_operand)
  {
    goto_programt dest;
    return conv.try_convert_body_native(body2, dest);
  }

#if defined(_WIN32)
  return false;
#else
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0)
  {
    goto_programt dest;
    conv.try_convert_body_native(body2, dest);
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  CHECK(WIFSIGNALED(status));
  CHECK(WTERMSIG(status) == SIGABRT);
  return false;
#endif
}

void require_aborts_only_for_non_code(const shapet &make)
{
  CHECK(native_accepts(make, true));
#if !defined(_WIN32)
  CHECK_FALSE(native_accepts(make, false));
#endif
}
} // namespace

TEST_CASE("a non-code block operand aborts", "[goto-convert][irep2]")
{
  require_aborts_only_for_non_code(
    [](const expr2tc &s, const expr2tc &) { return s; });
}

TEST_CASE("a non-code for init aborts", "[goto-convert][irep2]")
{
  require_aborts_only_for_non_code([](const expr2tc &s, const expr2tc &) {
    return code_for2tc(
      s,
      gen_true_expr(),
      expr2tc(),
      code_block2tc(std::vector<expr2tc>{}, line(5), line(5)));
  });
}

TEST_CASE("a non-code label body aborts", "[goto-convert][irep2]")
{
  require_aborts_only_for_non_code([](const expr2tc &s, const expr2tc &) {
    return code_label2tc(irep_idt("L"), s);
  });
}
