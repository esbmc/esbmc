// A pointer's address read before an object is registered reaches that object
// through the base address-space version (#7855). A pop must forget what was
// tied inside the popped frame, or the next frame reuses a tie the solver no
// longer holds.
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <memory>
#include <irep2/irep2_utils.h>
#include <solvers/smt/smt_conv.h>
#include <solvers/smt/smt_result.h>
#include <solvers/solve.h>
#include <util/config/config.h>
#include <util/config/options.h>
#include <util/lang/c_types.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

SCENARIO(
  "a pop forgets the base address space tied inside it",
  "[solvers][bitwuzla]")
{
  config.ansi_c.set_data_model(configt::LP64);
  contextt ctx;
  namespacet ns(ctx);
  optionst options;
  std::unique_ptr<smt_convt> solver{create_solver("bitwuzla", ns, options)};

  const type2tc int_ptr = pointer_type2tc(get_int32_type());
  const type2tc uintptr = get_uint64_type();
  const expr2tc g =
    address_of2tc(get_int32_type(), symbol2tc(get_int32_type(), "g"));
  const expr2tc p = symbol2tc(int_ptr, "p");
  const expr2tc before = symbol2tc(uintptr, "before");
  solver->assert_expr(equality2tc(before, typecast2tc(uintptr, p)));

  const expr2tc u = symbol2tc(uintptr, "u");
  const expr2tc names_g_elsewhere = and2tc(
    equality2tc(typecast2tc(int_ptr, u), g),
    or2tc(
      notequal2tc(u, typecast2tc(uintptr, g)),
      and2tc(equality2tc(p, g), notequal2tc(before, typecast2tc(uintptr, g)))));

  for (int frame = 0; frame < 2; ++frame)
  {
    solver->push_ctx();
    solver->assert_expr(names_g_elsewhere);
    REQUIRE(solver->dec_solve() == smt_resultt::P_UNSATISFIABLE);
    solver->pop_ctx();
  }
}

SCENARIO(
  "a model ties the base address space only to objects an older read may find",
  "[solvers][bitwuzla]")
{
  config.ansi_c.set_data_model(configt::LP64);
  contextt ctx;
  namespacet ns(ctx);
  optionst options;
  std::unique_ptr<smt_convt> solver{create_solver("bitwuzla", ns, options)};

  const type2tc int_ptr = pointer_type2tc(get_int32_type());
  const type2tc uintptr = get_uint64_type();
  const expr2tc g =
    address_of2tc(get_int32_type(), symbol2tc(get_int32_type(), "g"));
  const expr2tc p = symbol2tc(int_ptr, "p");
  const auto ties = [&](const std::string &obj) {
    return solver->dump_smt().find(
             "(select __ESBMC_addrspace_start_1 #b" + std::string(62, '0') +
             obj + ")") != std::string::npos;
  };
  // g is object 2, after NULL and INVALID.
  const auto ties_g = [&] { return ties("10"); };
  const auto cast = [&] {
    solver->assert_expr(
      equality2tc(typecast2tc(int_ptr, symbol2tc(uintptr, "u")), p));
  };

  // Reading p's address ahead of g's registration, in a frame then popped.
  solver->push_ctx();
  solver->assert_expr(
    notequal2tc(typecast2tc(uintptr, p), symbol2tc(uintptr, "v")));
  solver->assert_expr(notequal2tc(g, gen_zero(int_ptr)));
  cast();
  REQUIRE_FALSE(ties_g());
  REQUIRE(solver->dec_solve() == smt_resultt::P_SATISFIABLE);
  REQUIRE(ties_g());
  solver->pop_ctx();

  solver->assert_expr(notequal2tc(g, gen_zero(int_ptr)));
  cast();
  REQUIRE(solver->dec_solve() == smt_resultt::P_SATISFIABLE);
  REQUIRE_FALSE(ties_g());

  // h, object 3, is registered after that read; a push asserts its range.
  const expr2tc h =
    address_of2tc(get_int32_type(), symbol2tc(get_int32_type(), "h"));
  solver->assert_expr(notequal2tc(h, gen_zero(int_ptr)));
  REQUIRE_FALSE(ties("11"));
  solver->push_ctx();
  REQUIRE(ties("11"));
  solver->pop_ctx();
  REQUIRE(ties("11"));
}
