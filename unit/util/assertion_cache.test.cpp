#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <irep2/irep2_expr.h>
#include <irep2/irep2_utils.h>
#include <util/message/message.h>
#include <util/ssa/cache.h>

namespace
{
expr2tc symbol(const std::string &name, unsigned version)
{
  return symbol2tc(
    get_int32_type(),
    irep_idt(name),
    symbol_renaming_level::level2,
    0,
    version,
    0,
    0);
}

void add_claim(symex_target_equationt::SSA_stepst &steps, const expr2tc &cond)
{
  steps.emplace_back();
  auto &s = steps.back();
  s.type = symex_targett::ASSERT;
  s.guard = gen_true_expr();
  s.cond = cond;
}

expr2tc claim_on(const expr2tc &x)
{
  return notequal2tc(x, constant_int2tc(get_int32_type(), BigInt(0)));
}
} // namespace

TEST_CASE("assertion_cache drops a repeated claim inside one equation")
{
  assertion_cache cache(true);
  symex_target_equationt::SSA_stepst eq;
  add_claim(eq, claim_on(symbol("c:t.c@1@F@main@x", 1)));
  add_claim(eq, claim_on(symbol("c:t.c@1@F@main@x", 1)));

  cache.run(eq);

  auto it = eq.begin();
  REQUIRE_FALSE(it->ignore);
  REQUIRE((++it)->ignore);
}

TEST_CASE("assertion_cache keeps nothing from one equation to the next")
{
  // Another k or interleaving reuses SSA names with different definitions, so
  // the same (claim, guard) in a later equation has not been checked (#10276).
  assertion_cache cache(true);
  const expr2tc claim = claim_on(symbol("c:t.c@1@F@main@x", 1));

  symex_target_equationt::SSA_stepst first;
  add_claim(first, claim);
  cache.run(first);
  REQUIRE_FALSE(first.front().ignore);

  symex_target_equationt::SSA_stepst second;
  add_claim(second, claim);
  cache.run(second);
  REQUIRE_FALSE(second.front().ignore);
}
