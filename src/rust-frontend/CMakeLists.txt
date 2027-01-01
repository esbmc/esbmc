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
# The hash in its name ties the driver to this exact rustc.
file(GLOB rustc_library RELATIVE "${rust_sysroot}/lib"
  "${rust_sysroot}/lib/librustc_driver-*${CMAKE_SHARED_LIBRARY_SUFFIX}")
if(NOT rustc_library)
  message(FATAL_ERROR "No librustc_driver in ${rust_sysroot}/lib")
endif()
set(rust_flags --edition=2021)
if(ENABLE_WERROR)
  list(APPEND rust_flags -D warnings)
endif()
# Next to esbmc, as when installed.
set(rust_driver "${CMAKE_BINARY_DIR}/src/esbmc/esbmc-rust-driver")
set(rust_runtime "${CMAKE_CURRENT_BINARY_DIR}/libesbmc.rlib")
add_custom_command(OUTPUT "${rust_driver}"
  COMMAND env "ESBMC_RUST_RUNTIME=${rust_runtime}"
    "${RUSTC}" ${rust_flags} --crate-name esbmc_rust_driver
    "${CMAKE_CURRENT_SOURCE_DIR}/driver.rs" -o "${rust_driver}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/driver.rs" "${rust_runtime}" VERBATIM)
add_custom_command(OUTPUT "${rust_runtime}"
  COMMAND "${RUSTC}" ${rust_flags} --crate-name esbmc --crate-type rlib
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime.rs" -o "${rust_runtime}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/runtime.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/collections.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/classes.rs"
    "${CMAKE_CURRENT_SOURCE_DIR}/escapes.rs" VERBATIM)
add_custom_target(esbmc-rust-artifacts DEPENDS "${rust_driver}")
install(PROGRAMS "${rust_driver}" DESTINATION bin)

add_library(rustfrontend STATIC rust_frontend.cpp rust_mir.cpp rust_mir_file.cpp)
add_dependencies(rustfrontend esbmc-rust-artifacts)
target_compile_definitions(rustfrontend PRIVATE
  ESBMC_RUST_SYSROOT="${rust_sysroot}"
  ESBMC_RUST_TOOLCHAIN="nightly-2026-05-01"
  ESBMC_RUST_HOST="${rust_host}"
  ESBMC_RUSTC_LIBRARY="${rustc_library}")
target_link_libraries(rustfrontend PRIVATE gotoprograms irep2 filesystem ESBMC::boost)
