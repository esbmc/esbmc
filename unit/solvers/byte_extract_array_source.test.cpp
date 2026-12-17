// convert_byte_extract() handles an array source by reading its bits as one
// bitvector (#12271). A Kani transmute from an array to a struct produces such
// a node and no C input does, so the conversion is driven directly.
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <memory>
#include <irep2/irep2_utils.h>
#include <solvers/smt/smt_conv.h>
#include <solvers/smt/smt_result.h>
#include <solvers/solve.h>
#include <util/arith/arith_tools.h>
#include <util/config/config.h>
#include <util/config/options.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

SCENARIO(
  "a byte extract over an array source reads the array's bytes",
  "[solvers][byteops]")
{
  config.ansi_c.set_data_model(configt::LP64);
  contextt ctx;
  namespacet ns(ctx);
  optionst options;

  const type2tc u16 = get_uint16_type();
  const type2tc arr_type =
    array_type2tc(u16, from_integer(2, size_type2()), false);
  const expr2tc arr = symbol2tc(arr_type, "a");
  auto element = [&](unsigned i) {
    return index2tc(u16, arr, from_integer(i, get_int32_type()));
  };
  auto field = [&](unsigned byte_offset) {
    return byte_extract2tc(
      u16, arr, from_integer(byte_offset, get_int32_type()), false);
  };

  GIVEN("a solver holding the array")
  {
    std::unique_ptr<smt_convt> solver{create_solver("", ns, options)};
    REQUIRE(solver != nullptr);

    THEN("each 16-bit field equals the element at that offset")
    {
      solver->assert_expr(or2tc(
        notequal2tc(field(0), element(0)), notequal2tc(field(2), element(1))));
      REQUIRE(solver->dec_solve() == P_UNSATISFIABLE);
    }
    THEN("a field differs from the neighbouring element")
    {
      solver->assert_expr(notequal2tc(field(0), element(1)));
      REQUIRE(solver->dec_solve() == P_SATISFIABLE);
    }
  }
}
