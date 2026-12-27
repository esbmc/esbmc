if(ENABLE_SOLIDITY_FRONTEND)
  # we have set minimium LLVM version to 11
  if(LLVM_VERSION_MAJOR STREQUAL "14" OR LLVM_VERSION_MAJOR STREQUAL "15")
    message(FATAL_ERROR
        "Unsupported LLVM version (${LLVM_VERSION_MAJOR}).
         LLVM 14 and 15 have incomplete or unstable support for ExtInt and BitInt features,
         which are required for the Solidity frontend to function properly.
         Please use LLVM 11-13 for stable ExtInt support or LLVM 16+ for stable BitInt support.")
  endif()
  set(SOLIDITY_FRONTEND_TARGETS solidityfrontend)
endif()

if(ENABLE_PYTHON_FRONTEND)
  set(PYTHON_FRONTEND_TARGETS pythonfrontend pysrclib)
endif()

if(ENABLE_LD_FRONTEND)
  set(LD_FRONTEND_TARGETS ldfrontend)
endif()

if(ENABLE_RUST_FRONTEND)
  set(RUST_FRONTEND_TARGETS rustfrontend)
endif()

if(ENABLE_GOTO_CONTRACTOR)
  set(GOTO_CONTRACTOR_TARGETS gotocontractor)
endif()

if(ENABLE_LLM)
  set(LLM_TARGETS llm llm_goto)
endif()

if(ENABLE_JIMPLE_FRONTEND)
  set(JIMPLE_FRONTEND_TARGETS jimple)
endif()

# A custom target always runs, so the version ID is re-derived on every build
# rather than once when the build tree is configured, which is what made
# --git-hash report the configure-time commit instead of the compiled one.
# buildidobj.py leaves the file untouched when only its timestamp would change,
# so the flail rule below, and the relink after it, still only fire when the ID
# actually changes.
add_custom_target(esbmc_buildid
  COMMAND ${Python_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/buildidobj.py ${CMAKE_CURRENT_BINARY_DIR}/buildidobj.txt
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/buildidobj.txt
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Generating ESBMC version ID"
  VERBATIM
)
set(BUILD_ID_OBJ_OUT ${CMAKE_CURRENT_BINARY_DIR}/buildidobj.txt)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/buildidobj.c
  COMMAND ${Python_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/flail.py -o ${CMAKE_CURRENT_BINARY_DIR}/buildidobj.c ${BUILD_ID_OBJ_OUT}
  DEPENDS  ${BUILD_ID_OBJ_OUT} ${CMAKE_SOURCE_DIR}/scripts/flail.py esbmc_buildid
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Flailing build ID object"
  VERBATIM
)

# Everything the driver does -- option handling, GOTO preparation, the BMC
# strategies, reporting -- lives in a library so unit tests can reach it. The
# executable keeps the entry point and the two definitions that only make sense
# for a real binary: the build ID stamped into it, and the language mode table.
add_library(esbmc-driver
    parseoptions/bmc_strategy.cpp
    parseoptions/command_line_options.cpp
    parseoptions/driver.cpp
    parseoptions/function_contracts.cpp
    parseoptions/goto_program.cpp
    parseoptions/k_induction.cpp
    parseoptions/process_goto_program.cpp
    parseoptions/property_monitors.cpp
    parseoptions/ts_strategy.cpp
    bmc.cpp property_report.cpp ranking_cegis.cpp ranking_synthesis.cpp non_termination.cpp show_vcc.cpp options.cpp)
if(ENABLE_LLM)
  target_sources(esbmc-driver PRIVATE llm_invariant_synthesis.cpp)
endif()
target_include_directories(esbmc-driver
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(esbmc-driver PUBLIC
                            esbmc_common
                            ${OLD_FRONTEND_TARGETS} ${SOLIDITY_FRONTEND_TARGETS} ${PYTHON_FRONTEND_TARGETS}
                            ${LD_FRONTEND_TARGETS} ${RUST_FRONTEND_TARGETS}
                            ${GOTO_CONTRACTOR_TARGETS} ${JIMPLE_FRONTEND_TARGETS}
                            clangcfrontend clangcppfrontend symex langapi transition-system-extraction transition-system-engines
                            solvers clibs gotoalgorithms cache ESBMC::boost goto2c goto2lean ${LLM_TARGETS} ${OS_INCLUDE_LIBS}
                            nlohmann_json::nlohmann_json)

if(ENABLE_RUST_FRONTEND)
  target_compile_definitions(esbmc-driver PUBLIC ENABLE_RUST_FRONTEND)
endif()

add_executable(esbmc main.cpp globals.cpp ${CMAKE_CURRENT_BINARY_DIR}/buildidobj.c)
target_link_libraries(esbmc PRIVATE esbmc-driver)
if(MSVC)
  # Windows counterpart of the large stack main.cpp asks for elsewhere: its
  # default is 1MB, so deeply nested expressions overflow sooner still. The
  # reserve is address space, committed on demand.
  target_link_options(esbmc PRIVATE /STACK:536870912)
  target_sources(esbmc PRIVATE esbmc.manifest)
endif()
# mimalloc (when ENABLE_MIMALLOC resolved to a target): MI_OVERRIDE makes it
# replace the global allocator for the whole executable, speeding the
# allocation-heavy symex path. MIMALLOC_TARGET is empty if mimalloc was
# requested but unavailable.
if(MIMALLOC_TARGET STREQUAL "mimalloc-obj")
  # Add mimalloc's object file to the link. Under -static, also allow
  # multiple definitions: glibc's static malloc.o defines malloc/free/realloc
  # as *strong* symbols (and gets force-pulled by other libs), so neither
  # archive ordering nor object-file preference avoids the clash — only
  # --allow-multiple-definition lets the link succeed, taking mimalloc's
  # definition (linked first) and dropping libc's. This is the standard
  # workaround for overriding malloc under -static glibc.
  target_sources(esbmc PRIVATE $<TARGET_OBJECTS:mimalloc-obj>)
  if(BUILD_STATIC)
    target_link_options(esbmc PRIVATE LINKER:--allow-multiple-definition)
  endif()
elseif(MIMALLOC_TARGET)
  # Shared/dynamic libc: the archive override interposes fine. Link last so its
  # malloc/operator new override wins.
  target_link_libraries(esbmc PRIVATE ${MIMALLOC_TARGET})
endif()
if(MIMALLOC_TARGET)
  target_compile_definitions(esbmc PRIVATE ESBMC_MIMALLOC)
  if(MIMALLOC_TARGET STREQUAL "mimalloc-obj")
    target_include_directories(esbmc PRIVATE ${mimalloc_SOURCE_DIR}/include)
  endif()
endif()
install(TARGETS esbmc DESTINATION bin)
install(FILES ${CMAKE_SOURCE_DIR}/include/esbmc.h DESTINATION include)
