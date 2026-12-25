if(BUILD_STATIC)
  message(FATAL_ERROR "The experimental Rust frontend requires shared library support")
endif()
if(CMAKE_CROSSCOMPILING OR NOT (
   (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
    CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$") OR
   (APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")))
  message(FATAL_ERROR "The experimental Rust frontend requires Linux x86_64 or macOS arm64")
endif()
set(RUSTC "" CACHE FILEPATH "Pinned rustc executable for the experimental Rust frontend")
if(NOT IS_ABSOLUTE "${RUSTC}" OR NOT EXISTS "${RUSTC}")
  message(FATAL_ERROR "Set RUSTC to the absolute path of the pinned rustc executable")
endif()
execute_process(COMMAND "${RUSTC}" --version --verbose
  RESULT_VARIABLE rustc_result OUTPUT_VARIABLE rustc_version)
if(NOT rustc_result EQUAL 0 OR NOT rustc_version MATCHES "commit-hash: f53b654a8882fd5fc036c4ca7a4ff41ce32497a6\n")
  message(FATAL_ERROR "Rust frontend requires rustc commit f53b654a8 (nightly-2026-05-01)")
endif()
execute_process(COMMAND "${RUSTC}" --print sysroot
  RESULT_VARIABLE rustc_result OUTPUT_VARIABLE rust_sysroot OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT rustc_result EQUAL 0 OR NOT IS_ABSOLUTE "${rust_sysroot}")
  message(FATAL_ERROR "Could not determine the pinned rustc sysroot")
endif()
string(REGEX MATCH "host: ([^\n]+)" _ "${rustc_version}")
set(rust_host "${CMAKE_MATCH_1}")
file(GLOB rustc_dev "${rust_sysroot}/lib/rustlib/${rust_host}/lib/librustc_interface-*.rmeta")
if(NOT rustc_dev)
  message(FATAL_ERROR "Install rustc-dev for nightly-2026-05-01 to enable the Rust frontend")
endif()
message(STATUS "Experimental Rust frontend is supported only from this build tree")
install(CODE "message(FATAL_ERROR \"The experimental Rust frontend is supported only from the build tree\")")
set(rust_driver "${CMAKE_CURRENT_BINARY_DIR}/esbmc-rust-driver")
set(rust_runtime "${CMAKE_CURRENT_BINARY_DIR}/libesbmc.rlib")
add_custom_command(OUTPUT "${rust_driver}"
  COMMAND env "ESBMC_RUST_SYSROOT=${rust_sysroot}"
    "${RUSTC}" --edition=2021 --crate-name esbmc_rust_driver
    "${CMAKE_CURRENT_SOURCE_DIR}/driver.rs"
    -Clink-arg=-Wl,-rpath,${rust_sysroot}/lib -o "${rust_driver}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/driver.rs" VERBATIM)
add_custom_command(OUTPUT "${rust_runtime}"
  COMMAND "${RUSTC}" --crate-name esbmc --crate-type rlib
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime.rs" -o "${rust_runtime}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/runtime.rs" VERBATIM)
add_custom_target(esbmc-rust-artifacts DEPENDS "${rust_driver}" "${rust_runtime}")

add_library(rustfrontend STATIC rust_frontend.cpp rust_mir.cpp rust_mir_file.cpp)
add_dependencies(rustfrontend esbmc-rust-artifacts)
target_compile_definitions(rustfrontend PRIVATE
  ESBMC_RUST_DRIVER="${rust_driver}"
  ESBMC_RUST_RUNTIME="${rust_runtime}")
target_link_libraries(rustfrontend PRIVATE gotoprograms irep2 filesystem ESBMC::boost)
