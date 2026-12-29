// Under --smt-during-symex, --multi-property encodes a claim's steps again
// inside a pushed context of the solver that already holds them (#13327). What
// the first encoding noted about a stored float must outlive the pop, as the
// steps do.
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <memory>
#include <irep2/irep2_utils.h>
#include <solver_config.h>
#include <solvers/smt/smt_conv.h>
#include <solvers/smt/smt_result.h>
#include <solvers/solve.h>
#include <util/config/config.h>
#include <util/config/options.h>
#include <util/lang/c_types.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

static const char *const backends[] = {
#ifdef Z3
  "z3",
#endif
#ifdef BITWUZLA
  "bitwuzla",
#endif
};

TEST_CASE(
  "a pop keeps the bits a float stored in an array came from",
  "[solvers]")
{
  config.ansi_c.set_data_model(configt::LP64);
  const type2tc uint = get_uint32_type();
  const type2tc single = float_type2();
  const type2tc array = array_type2tc(single, gen_ulong(2), false);
  const expr2tc bits = symbol2tc(uint, "bits");
  const expr2tc index = symbol2tc(get_uint64_type(), "i");
  const expr2tc after = symbol2tc(array, "after");
  const expr2tc store = equality2tc(
    after,
    with2tc(
      array, symbol2tc(array, "before"), index, bitcast2tc(single, bits)));
  // The bits of a NaN are lost in the float, so they must come from the store.
  const expr2tc read = bitcast2tc(uint, index2tc(single, after, index));

  for (const char *backend : backends)
  {
    contextt ctx;
    namespacet ns(ctx);
    optionst options;
    std::unique_ptr<smt_convt> solver{create_solver(backend, ns, options)};

    solver->convert_assign(store);
    solver->push_ctx();
    solver->convert_assign(store);
    solver->pop_ctx();
    solver->assert_expr(notequal2tc(read, bits));
    REQUIRE(solver->dec_solve() == smt_resultt::P_UNSATISFIABLE);
  }
}
