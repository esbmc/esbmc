// A solver made from a tactic can answer unsat for a satisfiable formula once
// a time limit has stopped several of its checks.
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

TEST_CASE("a timeout of 0 is no limit", "[solvers]")
{
  config.ansi_c.set_data_model(configt::LP64);
  contextt ctx;
  namespacet ns(ctx);
  optionst options;
  options.option_values["z3-opt"] = {"timeout=0"};
  const std::unique_ptr<smt_convt> solver{create_solver("z3", ns, options)};

  // No check can factor this semiprime in 1 ms.
  const type2tc t = get_uint64_type();
  const expr2tc x = symbol2tc(t, "x");
  const expr2tc y = symbol2tc(t, "y");
  const auto num = [&t](uint64_t n) { return constant_int2tc(t, BigInt(n)); };
  for (const expr2tc &factor : {x, y})
  {
    solver->assert_expr(greaterthan2tc(factor, num(1)));
    solver->assert_expr(lessthan2tc(factor, num(uint64_t(1) << 31)));
  }
  solver->assert_expr(
    equality2tc(mul2tc(t, x, y), num(uint64_t(2147483647) * 2147483629)));
  CHECK(solver->dec_solve_within(1) == P_ERROR);
}

TEST_CASE("a limited check never refutes a satisfiable formula", "[solvers]")
{
  config.ansi_c.set_data_model(configt::LP64);
  contextt ctx;
  namespacet ns(ctx);
  optionst options;
  const std::unique_ptr<smt_convt> solver{create_solver("z3", ns, options)};

  const type2tc t = get_int32_type();
  const expr2tc x = symbol2tc(t, "x");
  const auto num = [&t](int n) { return constant_int2tc(t, BigInt(n)); };
  solver->assert_expr(
    and2tc(greaterthanequal2tc(x, num(0)), lessthanequal2tc(x, num(3))));

  // One level stays open, as the path conditions of symex do.
  solver->push_ctx();
  solver->assert_expr(notequal2tc(x, num(0)));
  const expr2tc small = lessthanequal2tc(x, num(1));
  int refuted = 0;
  int stopped = 0;
  // How many checks the limit stops depends on the machine.
  for (int i = 0; i < 20000 && stopped < 200; i++)
  {
    solver->push_ctx();
    solver->assert_expr(i % 2 == 0 ? small : not2tc(small));
    const smt_resultt result = solver->dec_solve_within(1);
    refuted += result == P_UNSATISFIABLE;
    stopped += result == P_ERROR;
    solver->pop_ctx();
  }
  CHECK(refuted == 0);

  // Every level still holds what was asserted in it.
  solver->push_ctx();
  solver->assert_expr(equality2tc(x, num(0)));
  CHECK(solver->dec_solve() == P_UNSATISFIABLE);
  solver->pop_ctx();
  CHECK(solver->dec_solve() == P_SATISFIABLE);
  solver->pop_ctx();
  solver->assert_expr(equality2tc(x, num(0)));
  CHECK(solver->dec_solve() == P_SATISFIABLE);
}
