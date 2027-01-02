add_library(symex
  engine/symex_main.cpp
  engine/inductive_claims.cpp
  engine/symex_assign.cpp
  engine/symex_goto.cpp
  engine/symex_function.cpp
  engine/symex_other.cpp
  engine/symex_dereference.cpp
  engine/symex_stack.cpp
  engine/symex_valid_object.cpp
  engine/dynamic_allocation.cpp
  engine/split_structs.cpp
  engine/builtin_functions/memory_alloc.cpp
  engine/builtin_functions/io.cpp
  engine/builtin_functions/cpp_memory.cpp
  engine/builtin_functions/threads.cpp
  engine/builtin_functions/va_arg.cpp
  engine/builtin_functions/memory_ops.cpp
  engine/builtin_functions/object_size.cpp
  engine/builtin_functions/run_builtin.cpp
  engine/builtin_functions/bounded_math.cpp
  engine/builtin_functions/python_builtins.cpp
  engine/builtin_functions/misc.cpp
  engine/builtin_functions/witness.cpp

  state/goto_symex_state.cpp
  state/renaming.cpp

  scheduler/execution_state.cpp
  scheduler/reachability_tree.cpp
  scheduler/reachability_tree_cin.cpp

  equation/symex_target.cpp
  equation/symex_target_equation.cpp
  equation/slice.cpp
  equation/symex_symmetry.cpp
  equation/features.cpp
  equation/ssa_step_algorithm.cpp
  equation/memory_model_rounds.cpp
  equation/memory_model_sc.cpp

  trace/goto_trace.cpp
  trace/build_goto_trace.cpp
  trace/printf_formatter.cpp
  trace/html.cpp
  trace/json.cpp
  trace/sarif.cpp

  witness/heap_reads.cpp
  witness/witnesses.cpp

  testgen/pytest.cpp
  testgen/ctest.cpp

  symex_invariant.cpp)

target_link_libraries(symex
  PUBLIC  esbmc_common smt gotoprograms pointeranalysis abstract-interpretation
  PRIVATE solvers nlohmann_json::nlohmann_json yaml-cpp::yaml-cpp fmt::fmt usr_utils
)

if(WIN32)
  target_link_libraries(symex PRIVATE wsock32 ws2_32)
endif()