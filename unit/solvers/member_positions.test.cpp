// A tuple field is found by name in a table built once per struct type (plan
// section 16, Q5). Verdicts do not show how often the table is built, so this
// checks its address.
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <memory>
#include <string>
#include <vector>
#include <irep2/irep2_utils.h>
#include <solvers/smt/smt_solver.h>
#include <solvers/solve.h>
#include <util/config/config.h>
#include <util/config/options.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

extern solver_creator create_new_bitwuzla_solver;

namespace
{
type2tc struct_of(const std::vector<irep_idt> &names)
{
  std::vector<type2tc> members(names.size(), get_int32_type());
  return struct_type2tc(members, names, names, "S", false);
}
} // namespace

TEST_CASE("a member name gives its position in the struct", "[solvers][tuple]")
{
  config.ansi_c.set_data_model(configt::LP64);
  contextt ctx;
  namespacet ns(ctx);
  optionst options;
  tuple_iface *tuple_api = nullptr;
  array_iface *array_api = nullptr;
  fp_convt *fp_api = nullptr;
  const std::unique_ptr<smt_solver_baset> solver{
    create_new_bitwuzla_solver(options, ns, &tuple_api, &array_api, &fp_api)};
  REQUIRE(solver != nullptr);

  const type2tc abc = struct_of({"a", "b", "c"});

  SECTION("every member is found")
  {
    REQUIRE(solver->get_member_name_field(abc, irep_idt("a")) == 0);
    REQUIRE(solver->get_member_name_field(abc, irep_idt("b")) == 1);
    REQUIRE(solver->get_member_name_field(abc, irep_idt("c")) == 2);
  }

  SECTION("types that differ in member order do not share a table")
  {
    REQUIRE(solver->get_member_name_field(abc, irep_idt("a")) == 0);
    REQUIRE(
      solver->get_member_name_field(
        struct_of({"c", "b", "a"}), irep_idt("a")) == 2);
  }

  SECTION("equal types share a table, whichever node names them")
  {
    const type2tc same = struct_of({"a", "b", "c"});
    REQUIRE(same.get() != abc.get());
    const auto *table = &solver->positions_of_members(abc);
    REQUIRE(&solver->positions_of_members(abc) == table);
    REQUIRE(&solver->positions_of_members(same) == table);
    REQUIRE(&solver->positions_of_members(same) == table);
  }

  SECTION("a repeated name gives its first position")
  {
    REQUIRE(
      solver->get_member_name_field(
        struct_of({"a", "b", "b"}), irep_idt("b")) == 1);
  }

  SECTION("a pointer is looked up in the struct that encodes it")
  {
    REQUIRE(
      solver->get_member_name_field(
        pointer_type2tc(get_int32_type()), irep_idt("pointer_offset")) == 1);
  }

  SECTION("a name the struct does not have is an error")
  {
    REQUIRE_THROWS_AS(
      solver->get_member_name_field(abc, irep_idt("d")), std::string);
  }
}
