add_library(gotoprograms goto_convert.cpp goto_function.cpp goto_functions.cpp goto_main.cpp
  goto_sideeffects.cpp goto_program.cpp goto_check.cpp goto_inline.cpp
  remove_no_op.cpp goto_convert_functions.cpp remove_unreachable.cpp
  remove_library_assertions.cpp exception_typeid.cpp exception_globals.cpp remove_exceptions.cpp python_exception_reachability.cpp lower_longjmp.cpp
  builtin_functions.cpp show_claims.cpp property_verdict.cpp destructor.cpp set_claims.cpp
  add_race_assertions.cpp add_restrict_assertions.cpp rw_set.cpp goto_binary_reader.cpp static_analysis.cpp
  goto_program_serialization.cpp goto_function_serialization.cpp
  read_bin_goto_object.cpp read_cbmc_goto_object.cpp cbmc_adapter.cpp lift_call_expressions.cpp goto_program_irep.cpp format_strings.cpp
  loop_numbers.cpp goto_statistics.cpp goto_loops.cpp goto_functions_algorithm.cpp goto_loop_simplify.cpp goto_array_loop_summary.cpp goto_ensures_loop_summary.cpp write_goto_binary.cpp
  goto_k_induction.cpp write_footprint.cpp goto_termination.cpp goto_recurrent_state.cpp loopst.cpp goto_coverage.cpp goto_coverage_rm.cpp k_path_spanning.cpp goto_cfg.cpp goto_loop_invariant.cpp goto_invariant_synthesis.cpp
  goto_atomicity_check.cpp frame_enforcer.cpp contracts/contracts.cpp goto_structure.cpp
  partial_order_scope.cpp spin_loop_reduction.cpp static_race_check.cpp)
add_library(gotoalgorithms loop_unroll.cpp mark_decl_as_non_det.cpp assign_params_as_non_det.cpp goto_check_uninit_vars.cpp goto_check_unchecked_return.cpp dead_store_analysis.cpp goto_check_excessive_alloc.cpp scalarize_structs.cpp)

if(ENABLE_GOTO_CONTRACTOR)
    include(SetupIbex)
    add_library(gotocontractor goto_contractor.cpp)
    target_include_directories(gotocontractor PUBLIC ${IBEX_INCLUDE_DIRS} ${IBEX_INCLUDE_DIRS}/ibex ${IBEX_INCLUDE_DIRS}/ibex/3rd)
    target_link_libraries(gotocontractor PUBLIC esbmc_common gotoprograms PkgConfig::IBEX)
endif()

add_subdirectory(abstract-interpretation)
target_link_libraries(gotoalgorithms PUBLIC gotoprograms PRIVATE abstract-interpretation)

# gotocontractor uses ait<> which calls ai_baset virtual methods from abstract-interpretation.
# Declaring the cycle lets CMake emit --start-group on static-link builds.
if(ENABLE_GOTO_CONTRACTOR)
    target_link_libraries(gotocontractor PRIVATE abstract-interpretation)
endif()
target_link_libraries(gotoprograms PUBLIC esbmc_common pointeranalysis PRIVATE bigint usr_utils langapi nlohmann_json::nlohmann_json)
target_link_libraries(gotoalgorithms PUBLIC esbmc_common)
