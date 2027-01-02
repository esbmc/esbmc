// The address a counterexample prints is the one the model gives: the member
// that pointer_expr() names must sit at the pointer's own offset.
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <irep2/irep2_utils.h>
#include <solvers/prop/pointer_logic.h>
#include <util/config/config.h>
#include <util/expr/type_byte_size.h>

namespace
{
const type2tc int32 = signedbv_type2tc(32);

expr2tc
object_at(const pointer_logict &logic, unsigned object, const BigInt &offset)
{
  const expr2tc address = logic.pointer_expr(
    pointer_logict::pointert(object, offset), pointer_type2tc(int32));
  return to_address_of2t(address).ptr_obj;
}

type2tc record(
  const std::vector<type2tc> &members,
  const std::vector<irep_idt> &names,
  bool overlaid = false)
{
  return overlaid ? union_type2tc(members, names, names, "u", false)
                  : struct_type2tc(members, names, names, "s", false);
}

type2tc pair_type()
{
  return record({int32, int32}, {"a", "b"});
}
} // namespace

TEST_CASE("an offset names the member that starts there", "[solvers]")
{
  config.ansi_c.set_data_model(configt::LP64);
  pointer_logict logic;

  SECTION("struct with an empty member, an array and a nested struct")
  {
    const type2tc row = array_type2tc(int32, gen_ulong(3), false);
    const type2tc type = record(
      {int32, record({}, {}), row, pair_type()}, {"head", "none", "row", "in"});
    const expr2tc s = symbol2tc(type, "s");
    const unsigned id = logic.add_object(s);

    REQUIRE(object_at(logic, id, 0) == s);
    for (const int offset : {4, 8, 12, 16, 20})
    {
      const expr2tc object = object_at(logic, id, offset);
      REQUIRE(object != s);
      const expr2tc found = compute_pointer_offset(object);
      REQUIRE(to_constant_int2t(found->simplify()).value == offset);
    }
    REQUIRE(object_at(logic, id, 20)->type == int32);
  }

  SECTION("the members of a union share its start")
  {
    const type2tc type = record({int32, pair_type()}, {"small", "both"}, true);
    const unsigned id = logic.add_object(symbol2tc(type, "u"));
    const expr2tc object = object_at(logic, id, 4);
    REQUIRE(is_member2t(object));
    REQUIRE(to_member2t(object).member == "b");
  }

  SECTION("no member holds an offset outside the struct")
  {
    const expr2tc s = symbol2tc(pair_type(), "s");
    const unsigned id = logic.add_object(s);
    REQUIRE(object_at(logic, id, -4) == s);
    REQUIRE(object_at(logic, id, 8) == s);
  }
}
