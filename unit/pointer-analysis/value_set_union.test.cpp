// A member-less union constant, as gen_zero builds for an empty union (#7468),
// has no datatype_members; reading one must not index into them (#7498).

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <irep2/irep2_utils.h>
#include <pointer-analysis/value_set.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

TEST_CASE("A member-less union constant points at nothing", "[value_set]")
{
  contextt context;
  const namespacet ns(context);
  const value_sett values(ns);
  const type2tc empty = union_type2tc(
    std::vector<type2tc>{},
    std::vector<irep_idt>{},
    std::vector<irep_idt>{},
    "empty");
  const expr2tc value = gen_zero(empty);
  REQUIRE(is_constant_union2t(value));
  REQUIRE(to_constant_union2t(value).datatype_members.empty());

  value_setst::valuest dest;
  values.get_value_set(value, dest);
  CHECK(dest.empty());
}
