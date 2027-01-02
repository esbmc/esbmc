// A member-less union constant, as gen_zero builds for an empty union (#7468),
// has no datatype_members; reading one must not index into them (#7498).

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <irep2/irep2_utils.h>
#include <pointer-analysis/value_set.h>
#include <util/arith/arith_tools.h>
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

TEST_CASE("A reference has the alignment its object states", "[value_set]")
{
  const auto reference_alignment = [](const typet &type) {
    symbolt sym;
    sym.id = sym.name = "x";
    sym.set_type(type);
    contextt context;
    REQUIRE_FALSE(context.move(sym));
    const namespacet ns(context);

    value_setst::valuest dest;
    value_sett(ns).get_reference_set(symbol2tc(get_int32_type(), "x"), dest);
    REQUIRE(dest.size() == 1);
    return to_object_descriptor2t(dest.front()).alignment;
  };

  typet type = signedbv_typet(32);
  CHECK(reference_alignment(type) == 1);
  type.set("alignment", from_integer(32, unsignedbv_typet(64)));
  CHECK(reference_alignment(type) == 32);
}
