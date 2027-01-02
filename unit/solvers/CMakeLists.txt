# SMT-backend unit tests. Each backend guards its own block on the
# canonical ENABLE_<solver> flag so the suite still builds when the user
# disables a solver.

new_unit_test(solver_unsat_assumptions_test
              "solver_unsat_assumptions.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")
# solver_config.h says which backends this build has.
target_include_directories(solver_unsat_assumptions_test
  PRIVATE ${CMAKE_BINARY_DIR}/src/solvers)

if(ENABLE_Z3)
  # Link against `solverz3` (the static lib carrying z3_conv.cpp) rather
  # than ${Z3_LIB} directly: solverz3 already pulls in fmt::fmt, the right
  # Z3 lib, and on BUILD_STATIC the required -pthread, libgomp, -ldl. This
  # also makes z3_convt and create_new_z3_solver available so the test can
  # exercise ESBMC's overload (not just Z3's underlying numeral API).
  # `bigint` is named explicitly even though util_esbmc transitively pulls
  # it in today — keeps the link line correct if that transitive edge
  # disappears.
  new_unit_test(z3_bigint_test "z3_bigint_mk_smt_int.test.cpp"
                "solverz3;smt;smttuple;smtfp;prop;util_esbmc;bigint")
  target_include_directories(z3_bigint_test
    PRIVATE ${Z3_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src/solvers/z3)

  new_unit_test(z3_diagnostics_test "z3_diagnostics.test.cpp"
                "solverz3;smt;smttuple;smtfp;prop;util_esbmc;bigint")
  target_include_directories(z3_diagnostics_test
    PRIVATE ${Z3_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src/solvers/z3)

  new_unit_test(z3_interrupted_check_test "z3_interrupted_check.test.cpp"
                "solvers;util_esbmc;filesystem;bigint")

  # Drives array_convt's bounded select/store directly: the boundary they guard
  # is unreachable from C input, so only a unit test can pin it. Z3 serves
  # merely as a concrete backend for the flattener to sit on.
  new_unit_test(array_conv_bounded_index_test
                "array_conv_bounded_index.test.cpp"
                "solverz3;smt;smttuple;smtfp;prop;util_esbmc;bigint")
  target_include_directories(array_conv_bounded_index_test
    PRIVATE ${Z3_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src/solvers/z3)
endif()

if(ENABLE_BITWUZLA)
  # Links `solverbitw` (the static lib carrying bitwuzla_conv.cpp) so the test
  # can construct the backend directly: mk_*_sort is not reachable through
  # smt_convt, and the sort cache it pins is a property of the backend, not of
  # any query it answers. `solvers` supplies create_solver for the model half.
  # Only the backend's own source dir is named here. Bitwuzla's include dirs
  # arrive as a usage requirement of PkgConfig::Bitwuzla, which solverbitw
  # links with the plain signature; naming that imported target here instead
  # is a configure error, as pkg_check_modules created it in the solver's
  # directory scope rather than GLOBAL.
  new_unit_test(bitwuzla_sort_cache_test "bitwuzla_sort_cache.test.cpp"
                "solvers;util_esbmc;filesystem;bigint")
  target_include_directories(bitwuzla_sort_cache_test
    PRIVATE ${CMAKE_SOURCE_DIR}/src/solvers/bitwuzla)

  # Any backend would do: the table is in smt_solver_baset.
  new_unit_test(member_positions_test "member_positions.test.cpp"
                "solvers;util_esbmc;filesystem;bigint")

  new_unit_test(solver_assumptions_test "solver_assumptions.test.cpp"
                "solvers;util_esbmc;filesystem;bigint")

  new_unit_test(int_to_ptr_push_pop_test "int_to_ptr_push_pop.test.cpp"
                "solvers;util_esbmc;filesystem;bigint")

  # Forks a child per allocation failure point.
  if(NOT WIN32)
    new_unit_test(bitwuzla_out_of_memory_test
                  "bitwuzla_out_of_memory.test.cpp"
                  "solvers;util_esbmc;filesystem;bigint")
  endif()

  new_unit_test(bitwuzla_frees_its_terms_test
                "bitwuzla_frees_its_terms.test.cpp"
                "solvers;util_esbmc;filesystem;bigint")
endif()

if(ENABLE_SMTLIB)
  # Verdict scanner shared by the one-shot subprocess backends (bitwuzllob,
  # neurosym); lives in the smtlib library. util_esbmc supplies the logging
  # and filesystem symbols the rest of the translation unit pulls in.
  new_unit_test(oneshot_verdict_test "oneshot_verdict.test.cpp"
                "smtlib;filesystem;util_esbmc;fmt::fmt")
endif()

# The SMT equivalence checker for simplifier rewrites (#4625). The installed
# checker aborts on a mismatch, so only a direct call can assert that it
# detects one. Any built-in solver serves; `solve` picks the default.
# Links the `solvers` interface target rather than a named backend: solve.cpp
# registers every backend compiled in, so the creator symbols must all be
# present. Whichever is the default answers the queries.
new_unit_test(simplification_equivalence_test
              "simplification_equivalence.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")

# The node tuple flattener's update(), driven directly: the field-preservation
# contract it broke is unreachable from C input, so no regression test states
# it. `solvers` rather than a named backend -- whichever is built in answers.
new_unit_test(tuple_node_update_test "tuple_node_update.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")

new_unit_test(reencode_keeps_sources_test "reencode_keeps_sources.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")
# solver_config.h says which backends this build has.
target_include_directories(reencode_keeps_sources_test
  PRIVATE ${CMAKE_BINARY_DIR}/src/solvers)

new_unit_test(byte_extract_array_source_test "byte_extract_array_source.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")

# Bounds on a tuple field index, over both flatteners. The mismatch that made
# them read and write out of bounds needs an expression whose struct type
# disagrees with its AST's sort, which no C input produces.
new_unit_test(tuple_field_bounds_test "tuple_field_bounds.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")

new_unit_test(pointer_member_offset_test "pointer_member_offset.test.cpp"
              "solvers;util_esbmc;filesystem;bigint")
