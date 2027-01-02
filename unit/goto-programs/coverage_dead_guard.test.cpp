#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <goto-programs/goto_coverage.h>
#include <irep2/irep2_utils.h>
#include <langapi/language_util.h>
#include <util/config/config.h>

namespace
{
std::string dead_text(
  const expr2tc &probe_guard,
  const std::string &comment,
  bool dead_code_check = true)
{
  config.options.set_option("dead-code-check", dead_code_check);
  contextt context;
  namespacet ns(context);
  goto_functionst functions;
  goto_functiont &f = functions.function_map["f"];
  f.body_available = true;
  goto_programt::targett it = f.body.add_instruction(SKIP);
  goto_coveraget coverage(ns, functions, "main.c");
  coverage.insert_assert(f.body, it, probe_guard, comment);
  goto_coveraget::all_claims = coverage.build_cond_assert_claims();
  REQUIRE(goto_coveraget::all_claims.size() == 1);
  return goto_coveraget::all_claims.begin()->second;
}
} // namespace

TEST_CASE(
  "dead-code guard of a k-path probe is its goal, not a double negation",
  "[goto-cover]")
{
  // #7302: the probe for the goal `a && b` asserts the simplified `!a || !b`.
  const expr2tc a = symbol2tc(get_bool_type(), "a");
  const expr2tc b = symbol2tc(get_bool_type(), "b");
  expr2tc probe = not2tc(and2tc(a, b));
  simplify(probe);
  REQUIRE(is_or2t(probe));

  contextt context;
  namespacet ns(context);
  CHECK(dead_text(probe, "a && b") == from_expr(ns, "", and2tc(a, b)));
}

TEST_CASE(
  "dead-code guard of a branch probe strips its negation",
  "[goto-cover]")
{
  const expr2tc c = symbol2tc(get_bool_type(), "c");
  contextt context;
  namespacet ns(context);
  CHECK(dead_text(not2tc(c), "!c") == from_expr(ns, "", c));
}

TEST_CASE(
  "dead-code guard text is built only under --dead-code-check",
  "[goto-cover]")
{
  const expr2tc c = symbol2tc(get_bool_type(), "c");
  CHECK(dead_text(not2tc(c), "!c", false).empty());
}
