# Module to setup and configure clang tidy for ESBMC. The checks live in
# .clang-tidy at the repository root.

include_guard(GLOBAL)

# Builds every generated file that a C++ source includes (see
# add_generated_sources), so clang-tidy can parse the tree without a full build.
add_custom_target(generated_sources)

if(ENABLE_CLANG_TIDY)
    message(STATUS "Clang-tidy enabled")
    find_program(CLANG_TIDY clang-tidy)
    if(NOT CLANG_TIDY)
        message(FATAL_ERROR "clang-tidy not found!")
    endif()
    set(CMAKE_CXX_CLANG_TIDY "${CLANG_TIDY}")
endif()
