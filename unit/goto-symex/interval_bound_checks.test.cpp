/*******************************************************************
 Module: Checks of the interval bounds the inductive step assumes
 \*******************************************************************/

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "../testing-utils/goto_factory.h"
#include <goto-programs/abstract-interpretation/interval_bound_checks.h>
#include <goto-programs/goto_k_induction.h>
#include <goto-programs/remove_no_op.h>
#include <goto-symex/equation/symex_target_equation.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <irep2/irep2_utils.h>
#include <solvers/smt/smt_conv.h>
#include <solvers/solve.h>
#include <util/config/config.h>

#include <memory>

namespace
{
/// The symbol of main's local variable @p name.
expr2tc local(const contextt &context, const std::string &name)
{
  expr2tc found;
  context.foreach_operand([&](const symbolt &s) {
    if (s.name == name && !s.static_lifetime)
      found = symbol2tc(migrate_symbol_type(s), s.id);
  });
  REQUIRE_FALSE(is_nil_expr(found));
  return found;
}

/// Whether no assertion of @p program fails in an inductive step that unwinds
/// every loop twice.
bool step_holds(goto_functionst &program, contextt &context)
{
  optionst options = config.options;
  options.set_option("inductive-step", true);
  options.set_option("no-unwinding-assertions", true);
  options.set_option("partial-loops", true);
  options.set_option("unwind", "2");
  options.set_option("context-bound", "-1");
  options.set_option("floatbv", true);
  const namespacet ns(context);
  auto equation = std::make_shared<symex_target_equationt>(ns);
  reachability_treet art(program, ns, options, equation, context);
  art.setup_for_new_explore();
  const auto run = art.get_next_formula();
  // Without a claim left the formula has nothing to refute.
  if (run.remaining_claims == 0)
    return true;
  const auto formula =
    std::dynamic_pointer_cast<symex_target_equationt>(run.target);
  REQUIRE(formula);
  std::unique_ptr<smt_convt> solver(create_solver("", ns, options));
  formula->convert(*solver);
  const smt_resultt result = solver->dec_solve();
  REQUIRE((result == P_SATISFIABLE || result == P_UNSATISFIABLE));
  return result == P_UNSATISFIABLE;
}

/// Adds the bound @p lo <= i to the head of main's first loop to end, as
/// instrument_loop_bounds_after_kind does, and answers whether its checks prove
/// it.
bool proves_lower_bound(const std::string &body, int lo)
{
  std::string code =
    "int nondet_int(void);\nint main(void)\n{\n" + body + "}\n";
  program p =
    goto_factory::get_goto_functions(code, goto_factory::Architecture::BIT_32);
  remove_no_op(p.functions);
  REQUIRE_FALSE(goto_k_induction(p.functions, &p.context, false));
  p.functions.update();

  const expr2tc i = local(p.context, "i");
  auto &instructions =
    p.functions.function_map.at("c:@F@main").body.instructions;
  for (auto it = instructions.begin(); it != instructions.end(); ++it)
    if (it->is_backwards_goto())
    {
      goto_programt::instructiont bound;
      bound.make_assumption(
        lessthanequal2tc(constant_int2tc(i->type, BigInt(lo)), i));
      bound.inductive_step_instruction = true;
      bound.location.comment(interval_bound_comment);
      const auto head = it->targets.front();
      p.functions.function_map.at("c:@F@main").body.insert_swap(head, bound);
      break;
    }

  interval_bound_checkst checks = check_interval_bounds(p.functions, p.context);
  REQUIRE(checks.bounds.size() == 1);

  const bool proved = step_holds(checks.program, p.context);
  // Without the bound nothing is left to fail.
  checks.drop(0);
  CHECK(step_holds(checks.program, p.context));
  CHECK(is_true(checks.bounds[0]->guard));
  return proved;
}
} // namespace

TEST_CASE("a bound that holds is proved", "[interval-bounds]")
{
  CHECK(proves_lower_bound(
    "  int i = 1;\n  while (nondet_int())\n    if (i < 9) i++;\n", 1));
}

TEST_CASE("a bound that fails on entry is refuted", "[interval-bounds]")
{
  CHECK_FALSE(proves_lower_bound(
    "  int i = 0;\n  while (nondet_int())\n    i = 5;\n", 1));
}

TEST_CASE("a bound the body breaks is refuted", "[interval-bounds]")
{
  // i counts down past 1 only after nine iterations, more than the check runs.
  CHECK_FALSE(proves_lower_bound(
    "  int i = 10;\n  while (nondet_int())\n    if (i > 0) i--;\n", 1));
}

TEST_CASE("a bound may not rest on a claim", "[interval-bounds]")
{
  CHECK_FALSE(proves_lower_bound(
    "  int i = 10;\n  while (nondet_int())\n  {\n"
    "    if (i > 0) i--;\n    __ESBMC_assert(i >= 1, \"\");\n  }\n",
    1));
}

TEST_CASE("a bound that fails on a later entry is refuted", "[interval-bounds]")
{
  // The outer loop enters the inner one again with i == 0.
  CHECK_FALSE(proves_lower_bound(
    "  int i = 1;\n  while (nondet_int())\n  {\n"
    "    while (nondet_int())\n      i = 5;\n    i = 0;\n  }\n",
    1));
}

TEST_CASE("an inner loop's bound is proved", "[interval-bounds]")
{
  CHECK(proves_lower_bound(
    "  int i = 1;\n  while (nondet_int())\n  {\n    i = 1;\n"
    "    while (nondet_int())\n      i = 5;\n  }\n",
    1));
}

TEST_CASE("a do-while loop's bound is checked", "[interval-bounds]")
{
  CHECK_FALSE(proves_lower_bound(
    "  int i = 10;\n  do\n    if (i > 0) i--;\n  while (nondet_int());\n", 1));
  CHECK(proves_lower_bound(
    "  int i = 10;\n  do\n    if (i > 1) i--;\n  while (nondet_int());\n", 1));
}
