if(NOT ENABLE_SMTLIB)
  set(ESBMC_ENABLE_smtlib 0 PARENT_SCOPE)
  return()
endif()

find_package(BISON 2.6.1 REQUIRED)
find_package(FLEX 2.6.1 REQUIRED)

bison_target(smtliby smtlib.ypp ${CMAKE_CURRENT_BINARY_DIR}/smtlib.cpp COMPILE_FLAGS "-d -psmtlib")
flex_target(smtlibl smtlib_tok.lpp ${CMAKE_CURRENT_BINARY_DIR}/lexer.cpp COMPILE_FLAGS "--header-file=smtlib_tok.hpp -Psmtlib_tok -osmtlib_tok.cpp ${OS_FLEX_SMTLIB_FLAGS}")
add_flex_bison_dependency(smtlibl smtliby)
add_generated_sources(${BISON_smtliby_OUTPUTS} ${FLEX_smtlibl_OUTPUTS})

# For Coverage
configure_file(smtlib.ypp  ${CMAKE_BINARY_DIR}/smtlib.ypp COPYONLY)
configure_file(smtlib_tok.lpp  ${CMAKE_BINARY_DIR}/smtlib_tok.lpp COPYONLY)

add_library(smtlib smtlib_conv.cpp oneshot_process.cpp ${CMAKE_CURRENT_BINARY_DIR}/smtlib.cpp ${CMAKE_CURRENT_BINARY_DIR}/lexer.cpp)
# oneshot_process.cpp calls file_operations, so name filesystem here rather
# than leaving each consumer to list it after smtlib: with static archives a
# consumer that lists it first drops the symbols before smtlib asks for them.
target_link_libraries(smtlib PUBLIC esbmc_common filesystem fmt::fmt PRIVATE smt smtfp)
target_include_directories(smtlib
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}
)

# The smtlib backend needs a larger-than-default stack size (at least in Debug
# builds) because the data structures built for the S-exprs in solver responses
# could be very large and the std::list destructors use a lot of stack space

# 20 MB ought to be enough for everyone
set(stacksize_dec 20971520)
set(stacksize_hex 0x1400000)

include(CheckLinkerFlag)

set(stacksize_variants
    "/STACK:${stacksize_dec}"             # MSVC
    "-Wl,-stack_size,${stacksize_hex}"    # ld.lld, ld64 on macOS, see issue #1212
    "-Wl,-z,stack-size=${stacksize_dec}"  # ld.bfd, ld.gold
)

set(stacksize_flag "")
foreach(flag IN LISTS stacksize_variants)
  string(MAKE_C_IDENTIFIER "${flag}" _flag_id)
  check_linker_flag(CXX "${flag}" ${_flag_id})
  if(${_flag_id})
    set(stacksize_flag "${flag}")
    break()
  endif()
endforeach()

if(stacksize_flag)
  message(STATUS "Setting stack-size for executables to 20 MiB via '${stacksize_flag}'")
  add_link_options("${stacksize_flag}")
else()
  message(WARNING
          "Unable to find flag to set stack-size for executables; "
          "option --smtlib might produce stack overflows for deeply nested "
          "terms; please let the ESBMC developers know about the compiler and "
          "linker used.")
endif()

# Add to solver link
target_link_libraries(solvers INTERFACE smtlib)

set(ESBMC_ENABLE_smtlib 1 PARENT_SCOPE)
set(ESBMC_AVAILABLE_SOLVERS "${ESBMC_AVAILABLE_SOLVERS} smtlib" PARENT_SCOPE)
