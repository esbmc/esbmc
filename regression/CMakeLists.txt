# Adds tests as regression
include(CTest)
include(RegressionMemory)
enable_testing()

# Use Python3_EXECUTABLE if set (from build.sh), otherwise find Python
if(DEFINED Python3_EXECUTABLE)
    set(Python_EXECUTABLE ${Python3_EXECUTABLE})
    message(STATUS "Using Python3_EXECUTABLE: ${Python_EXECUTABLE}")
else()
    find_package(Python)
    # TODO: Use add dependency
endif()

set(ESBMC_REGRESSION_TOOL "${CMAKE_CURRENT_SOURCE_DIR}/testing_tool.py")

# Per-test timeout, injected into the runner via
# the ESBMC_REGRESS_TIMEOUT environment variable
#so the Python side never needs its own default.
set(ESBMC_REGRESS_TIMEOUT 1200 CACHE STRING
    "Per-test timeout in seconds for regression tests")
# Grace the ctest TIMEOUT property gets *on top of* the runner's own
# ESBMC_REGRESS_TIMEOUT budget. The runner (testing_tool.py) enforces the real
# budget internally: it kills ESBMC at ESBMC_REGRESS_TIMEOUT and, for
# KNOWNBUG/FUTURE tests, accepts the timeout as satisfying the expected-fail
# contract instead of erroring. That accept-and-return path needs a few seconds
# (SIGTERM grace + final communicate) to complete. If ctest's own TIMEOUT
# property equals ESBMC_REGRESS_TIMEOUT, ctest kills the runner mid-teardown and
# reports a hard "Timeout" before the accept logic can run, defeating it. The
# grace keeps ESBMC's compute budget unchanged while letting the runner finish.
set(ESBMC_REGRESS_TIMEOUT_GRACE 30 CACHE STRING
    "Seconds added to the ctest TIMEOUT property over the runner's own budget")
set(ESBMC_REGRESS_MEMORY_LIMIT 8192 CACHE STRING
    "Per-test virtual memory limit")

# cov-regression: the minimal coverage suite. One test name per line;
# together with the unit tests it covers exactly the lines the full
# regression suite covers (100% parity, line-level verified).
# A pull request lists its new tests in a file of its own under COV_TESTS.d,
# so concurrent pull requests do not conflict at the end of COV_TESTS.
file(GLOB cov_manifests CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/COV_TESTS.d/*")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/COV_TESTS")
    list(PREPEND cov_manifests "${CMAKE_CURRENT_SOURCE_DIR}/COV_TESTS")
endif()
set(ESBMC_COV_TESTS "")
foreach(manifest IN LISTS cov_manifests)
    file(STRINGS "${manifest}" cov_manifest)
    list(FILTER cov_manifest EXCLUDE REGEX "^#")
    list(FILTER cov_manifest EXCLUDE REGEX "^[ \t]*$")
    list(APPEND ESBMC_COV_TESTS ${cov_manifest})
endforeach()

# MEMORY_COST: "<test name> <GB>" per memory-heavy test, from
# scripts/regression_memory.py. Each becomes a RESOURCE_GROUPS "mem" cost, which
# ctest honours only under --resource-spec-file (see aux-build-unix.yml).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/MEMORY_COST" mem_cost_lines
     REGEX "^[^#]")
set(ESBMC_MEM_COST_TESTS "")
set(ESBMC_MEM_COST_GB "")
foreach(line IN LISTS mem_cost_lines)
    string(REGEX MATCH "^(.+) ([0-9]+)$" _ "${line}")
    list(APPEND ESBMC_MEM_COST_TESTS "${CMAKE_MATCH_1}")
    list(APPEND ESBMC_MEM_COST_GB "${CMAKE_MATCH_2}")
endforeach()

option(ENABLE_SANITIZER_CI
    "Restrict regression to CORE mode for sanitizer-instrumented CI runs" OFF)

if(BENCHBRINGUP)
  # To run a specific benchmark in Github workflow and download the log archive when completed
  #   - BENCHMARK_TO_RUN: user-specified benchmark to run
  #   - LOG_DIR: log directory to be archived
  #   - TEST_TIMEOUT: timeout for each test case in a benchmark
  if(NOT DEFINED ENV{BENCHMARK_TO_RUN} OR
     NOT DEFINED ENV{LOG_DIR} OR
     NOT DEFINED ENV{TEST_TIMEOUT})
   message( FATAL_ERROR "Please make sure ENV vars `BENCHMARK_TO_RUN`, `LOG_DIR` and `TEST_TIMEOUT` are defined" )
  endif()

  # Override the cache value with the CI-supplied one.
  set(ESBMC_REGRESS_TIMEOUT $ENV{TEST_TIMEOUT})
  message(STATUS "Benchmark to run: $ENV{BENCHMARK_TO_RUN} with timeout ${ESBMC_REGRESS_TIMEOUT}")
  set(BENCHBRINGUP_ARGS --benchbringup)
endif()

# Computed after any BENCHBRINGUP override so it tracks the final budget.
math(EXPR ESBMC_REGRESS_CTEST_TIMEOUT
     "${ESBMC_REGRESS_TIMEOUT} + ${ESBMC_REGRESS_TIMEOUT_GRACE}")

# Capabilities this host and build actually provide. A test declaring
# "REQUIRES <name>" in its test.desc is reported SKIPPED where the name is
# absent, rather than failing for a reason that has nothing to do with ESBMC
# (issue #1400). Keep these names in sync with KNOWN_CAPABILITIES in
# testing_tool.py, which rejects any name it does not recognise.
include(CheckIncludeFile)
set(ESBMC_TEST_CAPABILITIES "")

check_include_file(uchar.h ESBMC_HAVE_UCHAR_H)
if(ESBMC_HAVE_UCHAR_H)
    list(APPEND ESBMC_TEST_CAPABILITIES uchar_h)
endif()

check_include_file(error.h ESBMC_HAVE_ERROR_H)
if(ESBMC_HAVE_ERROR_H)
    list(APPEND ESBMC_TEST_CAPABILITIES error_h)
endif()

# --32 reads the bundled 32-bit libc that c2goto builds, not the host's own
# headers, so the capability follows that build option rather than the host
# CPU. Apple Silicon keeps it on and runs the --32 tests; the aarch64 Linux
# build turns it off (scripts/build.sh), which is the case #1400 was filed
# about.
if(ESBMC_BUNDLE_LIBC AND ESBMC_BUNDLE_LIBC_32BIT)
    list(APPEND ESBMC_TEST_CAPABILITIES arch32)
endif()

# A test whose input is x86-only: clang's SSE/MMX intrinsic headers reject any
# other target, and x86 asm register constraints do not compile there.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
    list(APPEND ESBMC_TEST_CAPABILITIES arch_x86)
endif()

if(ESBMC_BUNDLE_LIBC)
    list(APPEND ESBMC_TEST_CAPABILITIES bundled_libc)
endif()

if(ESBMC_CLANG_HEADERS_BUNDLED)
    list(APPEND ESBMC_TEST_CAPABILITIES bundled_clang_headers)
endif()

# The bundled musl libm is only reached where the host's own <math.h> does not
# shadow it. On Windows the UCRT headers declare cosf/pow themselves, so no
# /esbmc-vfs libm source ever enters the goto program.
if(NOT WIN32)
    list(APPEND ESBMC_TEST_CAPABILITIES bundled_libm)
endif()

# value_sett::to_expr materialises a descriptor's offset through the host's
# `unsigned long` (gen_ulong), so a negative offset wraps at 32 bits on LLP64
# and at 64 bits elsewhere. The two constants get opposite out-of-bounds
# verdicts, so a test pinning either one holds on LP64 hosts only.
include(CheckTypeSize)
check_type_size("long" ESBMC_SIZEOF_LONG)
if(ESBMC_SIZEOF_LONG EQUAL 8)
    list(APPEND ESBMC_TEST_CAPABILITIES lp64_host)
endif()

# A `z3` executable is on PATH. The smtlib backend reads model values from a
# solver it spawns over a pipe (--smtlib-solver-prog), which it implements on
# POSIX only -- see the _WIN32 arm of smtlib_convt::smtlib_convt. A linked z3
# is not enough: the test names the program for a shell to look up.
if(NOT WIN32)
    find_program(ESBMC_TEST_Z3_BINARY z3)
    if(ESBMC_TEST_Z3_BINARY)
        list(APPEND ESBMC_TEST_CAPABILITIES z3_binary)
    endif()
endif()

# A test can name a script with a shebang line as a program to run.
if(NOT WIN32)
    list(APPEND ESBMC_TEST_CAPABILITIES posix_host)
endif()

# The per-test budget is long enough for a test that takes minutes to solve.
# ESBMC_REGRESS_TIMEOUT is one global number, so a test needing more than a
# short leg allows has no way to ask for more; without this it is reported as
# a hard timeout on every PR. The PR workflow sets 120 (build-unix.yml), the
# default is 1200.
if(ESBMC_REGRESS_TIMEOUT GREATER_EQUAL 600)
    list(APPEND ESBMC_TEST_CAPABILITIES long_timeout)
endif()

# A test outside regression/cvc that selects the backend with --cvc5.
if(ENABLE_CVC5)
    list(APPEND ESBMC_TEST_CAPABILITIES cvc5)
endif()

# A test that selects the backend with --boolector.
if(ENABLE_BOOLECTOR)
    list(APPEND ESBMC_TEST_CAPABILITIES boolector)
endif()

string(REPLACE ";" "," ESBMC_TEST_CAPABILITIES_ARG "${ESBMC_TEST_CAPABILITIES}")
message(STATUS "Regression capabilities: ${ESBMC_TEST_CAPABILITIES_ARG}")

# Tests covering behaviour that is genuinely OS-specific -- resource limits,
# threading, signals, memory mapping, filesystem semantics -- named as
# "<folder>/<test>". The macOS CI leg runs only the python/ suite, so without
# this a change of that kind passes on Linux and fails on macOS with no signal
# from CI; #6617 was fixed twice for exactly that reason. These carry the
# platform-sensitive label, which the macOS and Windows legs also select (#6619).
set(ESBMC_PLATFORM_SENSITIVE_TESTS
    # Deep expression nesting: needs the large-stack thread main.cpp spawns,
    # since raising RLIMIT_STACK does not grow the main thread's stack on
    # macOS even though setrlimit reports success (#6618).
    esbmc/deep_binary_chain_pass
    esbmc/deep_binary_chain_fail
    # The NumPy model is found by its path, which is '\'-separated on
    # Windows (#10272).
    numpy/windows_model_path_column_view
    numpy/windows_model_path_column_view_fail
    numpy/windows_model_path_reversed_view_write
    numpy/windows_model_path_reversed_view_write_fail
    numpy/windows_model_path_sum
    numpy/windows_model_path_sum_fail
    numpy/windows_model_path_zeros_index
    numpy/windows_model_path_zeros_index_fail)

# An optional 5th argument names a backend to run the suite under. The tool
# string is shlex-split by testing_tool.py, so the extra option rides along with
# the binary; --default-solver only applies when the test itself names no
# solver, leaving solver-specific tests on their own backend (esbmc/esbmc#1118).
function(add_esbmc_regression_test folder modes test)
    set(solver "${ARGN}")
    set(test_name "regression/${folder}/${test}")
    set(tool "${ESBMC_BIN}")
    set(extra_labels "")
    if(solver)
        set(test_name "${test_name}[${solver}]")
        set(tool "${ESBMC_BIN} --default-solver=${solver}")
        set(extra_labels ";cross-backend;cross-backend/${solver}")
    endif()
    if("${folder}/${test}" IN_LIST ESBMC_PLATFORM_SENSITIVE_TESTS)
        string(APPEND extra_labels ";platform-sensitive")
    endif()
    if("${test_name}" IN_LIST ESBMC_COV_TESTS)
        string(APPEND extra_labels ";cov-regression")
    endif()
    add_test(NAME ${test_name}
             COMMAND ${Python_EXECUTABLE} ${ESBMC_REGRESSION_TOOL}
                     --tool=${tool}
                     --regression=${CMAKE_CURRENT_SOURCE_DIR}/${folder}
                     --modes ${modes}
                     --file=${test}
                     --capabilities=${ESBMC_TEST_CAPABILITIES_ARG}
                     ${BENCHBRINGUP_ARGS}) # additional args for BENCHBRINGUP workflow
    # Timeout and memory limit are passed via environment
    set_tests_properties(${test_name}
      PROPERTIES SKIP_RETURN_CODE 10
      TIMEOUT ${ESBMC_REGRESS_CTEST_TIMEOUT}
      LABELS "regression;${folder}/${extra_labels}")
    esbmc_set_regression_environment(${test_name} ${ESBMC_REGRESS_TIMEOUT})
    list(FIND ESBMC_MEM_COST_TESTS "${test_name}" mem_idx)
    if(mem_idx GREATER -1)
        list(GET ESBMC_MEM_COST_GB ${mem_idx} mem_gb)
        set_tests_properties(${test_name} PROPERTIES RESOURCE_GROUPS "mem:${mem_gb}")
    endif()
endfunction()

function(add_esbmc_regression folder modes)
    subdirlist(SUBDIRS ${CMAKE_CURRENT_SOURCE_DIR}/${folder})
    if(${folder} STREQUAL "quixbugs")
        list(REMOVE_ITEM SUBDIRS bucketsort)
    endif()
    if(${folder} STREQUAL "ld")
        # WP3 benchmark dataset, not a CTest test (no test.desc)
        list(REMOVE_ITEM SUBDIRS benchmarks)
    endif()
    if(${folder} STREQUAL "rust-frontend")
        # Native-execution oracle, not a CTest test (no test.desc)
        list(REMOVE_ITEM SUBDIRS oracle)
    endif()
    foreach(test ${SUBDIRS})
        add_esbmc_regression_test(${folder} "${modes}" ${test} ${ARGN})
    endforeach()
endfunction()

# conditionally enable regression suites based on configured support
if(ENABLE_BITWUZLA)
    set(REGRESSIONS_BITWUZLA bitwuzla)
endif()
if(ENABLE_BITWUZLLOB AND ENABLE_SMTLIB AND NOT WIN32)
    # The backend is only built when smtlib is (see its CMakeLists.txt). The
    # suite drives it through a z3-based sh stand-in for Mallob's mono mode
    # (Mallob itself is Linux/MPI-only), so it needs a z3 binary and a POSIX
    # shell. Also look next to a --DZ3_DIR passed for linking, so a build that
    # bundled z3 but has no system z3 still runs the suite.
    find_program(ESBMC_BITWUZLLOB_TEST_Z3 z3 HINTS "${Z3_DIR}/bin" "${Z3_DIR}")
    if(ESBMC_BITWUZLLOB_TEST_Z3)
        set(REGRESSIONS_BITWUZLLOB bitwuzllob)
    else()
        message(WARNING "bitwuzllob regression suite disabled: no z3 binary found on PATH or in Z3_DIR")
    endif()
endif()
if(ENABLE_NEUROSYM AND ENABLE_SMTLIB AND NOT WIN32)
    # Like bitwuzllob: the suite drives the backend through a z3-based sh
    # stand-in for NeuroSym's batch mode (NeuroSym itself needs a Python +
    # PyTorch checkout), so it needs a z3 binary and a POSIX shell.
    find_program(ESBMC_NEUROSYM_TEST_Z3 z3 HINTS "${Z3_DIR}/bin" "${Z3_DIR}")
    if(ESBMC_NEUROSYM_TEST_Z3)
        set(REGRESSIONS_NEUROSYM neurosym)
    else()
        message(WARNING "neurosym regression suite disabled: no z3 binary found on PATH or in Z3_DIR")
    endif()
endif()
if(ENABLE_CVC4)
    set(REGRESSIONS_CVC cvc)
endif()
if(ENABLE_CVC5)
    set(REGRESSIONS_CVC cvc)
endif()
if(ENABLE_MATHSAT)
    set(REGRESSIONS_MATHSAT mathsat)
endif()
if(ENABLE_YICES)
    set(REGRESSIONS_YICES yices)
endif()
if(ENABLE_SMTLIB)
    set(REGRESSIONS_SMTLIB smtlib)
endif()
if(ENABLE_Z3)
    set(REGRESSIONS_Z3 z3 ir-ra)
endif()
if(ENABLE_SOLIDITY_FRONTEND)
    set(REGRESSIONS_SOLIDITY esbmc-solidity)
endif()
if(ENABLE_GOTO_CONTRACTOR)
    set(REGRESSIONS_GOTO_CONTRACTOR Interval-analysis-ibex-contractor)
endif()
if(ENABLE_JIMPLE_FRONTEND)
    set(REGRESSIONS_JIMPLE jimple)
endif()
if(ENABLE_LD_FRONTEND)
    set(REGRESSIONS_LD ld)
endif()
if(ENABLE_RUST_FRONTEND)
    set(REGRESSIONS_RUST rust-frontend)
endif()
if(ENABLE_LLM)
    set(REGRESSIONS_LLM llm)
endif()
if(ENABLE_PYTHON_FRONTEND)
    set(REGRESSIONS_PYTHON python)
    set(REGRESSIONS_PYTHON_INTENSIVE python-intensive)
    set(REGRESSIONS_CONSENSUS consensus)
    set(REGRESSIONS_MOPSA mopsa)
    set(REGRESSIONS_NUMPY numpy)
    set(REGRESSIONS_HUMANEVAL humaneval)
    set(REGRESSIONS_QUIXBUGS quixbugs)
    set(REGRESSIONS_TYPEEVALPY typeevalpy)
    set(REGRESSIONS_PYTHON_COVERAGE python-coverage)
    set(REGRESSIONS_PYTHON_CONTRACTS python-contracts)
    set(REGRESSIONS_AI_GENERATED_CODE ai-generated-code)
endif()

if(ESBMC_CHERI_CLANG)
    set(REGRESSIONS_CHERI cheri-c
                          cheri-128
       )
endif()

# list of C++98/03 test suites
set(REGRESSIONS_CPP03 esbmc-cpp/cpp
                      esbmc-cpp/cbmc
                      esbmc-cpp/destructors
                      esbmc-cpp/polymorphism_bringup
                      esbmc-cpp/polymorphism_bringup_overload
                      esbmc-cpp/inheritance
                      esbmc-cpp/inheritance_bringup
                      esbmc-cpp/bug_fixes
                      esbmc-cpp/OM_sanity_checks
                      esbmc-cpp/string
                      esbmc-cpp/stream
                      esbmc-cpp/gcc-template-tests
                      esbmc-cpp/template
                      esbmc-cpp/algorithm
                      esbmc-cpp/deque
                      esbmc-cpp/list
                      esbmc-cpp/forward_list
                      esbmc-cpp/map
                      esbmc-cpp/unordered_map
                      esbmc-cpp/unordered_multimap
                      esbmc-cpp/multimap
                      esbmc-cpp/multiset
                      esbmc-cpp/priority_queue
                      esbmc-cpp/queue
                      esbmc-cpp/set
                      esbmc-cpp/unordered_multiset
                      esbmc-cpp/unordered_set
                      esbmc-cpp/stack
                      esbmc-cpp/unix
                      esbmc-cpp/vector
                      esbmc-cpp/try_catch
                      esbmc-cpp/functional
                      esbmc-cpp/bitset
                      esbmc-cpp/unwindsetname
                      )
# list of C++11 test suites
set(REGRESSIONS_CPP11 esbmc-cpp11/alignas
                      esbmc-cpp11/array
                      esbmc-cpp11/constructors
                      esbmc-cpp11/cpp
                      esbmc-cpp11/lambda
                      esbmc-cpp11/new-delete
                      esbmc-cpp11/reference
                      esbmc-cpp11/template
                      esbmc-cpp11/tuple
                      )

# list of C++14 test suites
set(REGRESSIONS_CPP14 esbmc-cpp14/cpp
                      esbmc-cpp14/deduced-return-type
                      esbmc-cpp14/lambda
                      esbmc-cpp14/template
                      )

# list of C++17 test suites
set(REGRESSIONS_CPP17 esbmc-cpp17/cpp
                      esbmc-cpp17/lambda
                      )

# list of C++20 test suites
set(REGRESSIONS_CPP20 esbmc-cpp20/cpp)

# list of C++23 test suites
set(REGRESSIONS_CPP23 esbmc-cpp23/cpp)

# enable test case geeneration
set(TEST_GENERATION witnesses/test_case_generation)

# NOTE: In order to make the best of the concurrency set sort the tests from the slowest to fastest.
if(APPLE)
    set(REGRESSIONS esbmc-unix
                    esbmc-unix2
                    esbmc
                    ${REGRESSIONS_SOLIDITY}
                    cbmc
                    cstd
                    llvm
                    floats
                    floats-regression
                    ${REGRESSIONS_JIMPLE}
                    k-induction
                    k-induction-parallel
                    termination
                    multi-property-matrix
                    nonz3
                    ${REGRESSIONS_BITWUZLA}
                    ${REGRESSIONS_BITWUZLLOB}
                    ${REGRESSIONS_NEUROSYM}
                    ${REGRESSIONS_CVC}
                    ${REGRESSIONS_MATHSAT}
                    ${REGRESSIONS_YICES}
                    ${REGRESSIONS_Z3}
                    incremental-smt
                    ${REGRESSIONS_CPP03}
                    ${REGRESSIONS_CPP11}
                    ${REGRESSIONS_CPP14}
                    ${REGRESSIONS_CPP17}
                    ${REGRESSIONS_CPP20}
                    ${REGRESSIONS_CPP23}
                    extensions
                    ${REGRESSIONS_CHERI}
                    ${REGRESSIONS_PYTHON}
                    ${REGRESSIONS_PYTHON_INTENSIVE}
                    ${REGRESSIONS_CONSENSUS}
                    ${REGRESSIONS_MOPSA}
                    ${REGRESSIONS_NUMPY}
                    ${REGRESSIONS_HUMANEVAL}
                    ${REGRESSIONS_QUIXBUGS}
                    ${REGRESSIONS_TYPEEVALPY}
                    ${REGRESSIONS_PYTHON_COVERAGE}
                    ${REGRESSIONS_PYTHON_CONTRACTS}
                    ${REGRESSIONS_AI_GENERATED_CODE}
                    ${REGRESSIONS_LD}
                    ${REGRESSIONS_RUST}
                    ${REGRESSIONS_LLM}
                    ${TEST_GENERATION}
                    ltl
                    goto-transcoder
                    goto2lean
                    loop-invariants
                    field-sensitivity
       )
elseif(WIN32)
    # FUTURE: Add floats-regression esbmc-cpp/cpp
    set(REGRESSIONS esbmc
                    cbmc
                    cstd
                    llvm
                    floats
                    k-induction
                    termination
                    multi-property-matrix
                    windows
                    ${REGRESSIONS_JIMPLE}
                    ${REGRESSIONS_BITWUZLA}
                    ${REGRESSIONS_BITWUZLLOB}
                    ${REGRESSIONS_NEUROSYM}
                    ${REGRESSIONS_CVC}
                    ${REGRESSIONS_MATHSAT}
                    ${REGRESSIONS_YICES}
                    ${REGRESSIONS_SMTLIB}
                    ${REGRESSIONS_Z3}
                    ltl
                    goto-transcoder
       )
else()
  if(NOT BENCHBRINGUP)
    set(REGRESSIONS esbmc-unix
                    esbmc-unix2
                    esbmc
                    ${REGRESSIONS_SOLIDITY}
                    ${REGRESSIONS_OLD_FRONTEND}
                    cbmc
                    cstd
                    llvm
                    floats
                    floats-regression
                    k-induction
                    termination
                    multi-property-matrix
                    csmith
                    k-induction-parallel
                    cuda/benchmarks
                    cuda/Supported_long_time
                    nonz3
                    ${REGRESSIONS_BITWUZLA}
                    ${REGRESSIONS_BITWUZLLOB}
                    ${REGRESSIONS_NEUROSYM}
                    ${REGRESSIONS_CVC}
                    ${REGRESSIONS_MATHSAT}
                    ${REGRESSIONS_YICES}
                    ${REGRESSIONS_SMTLIB}
                    ${REGRESSIONS_Z3}
                    incremental-smt
                    ${REGRESSIONS_CPP23}
                    ${REGRESSIONS_CPP20}
                    ${REGRESSIONS_CPP17}
                    ${REGRESSIONS_CPP14}
                    ${REGRESSIONS_CPP11}
                    ${REGRESSIONS_CPP03}
                    ${REGRESSIONS_GOTO_CONTRACTOR}
                    ${REGRESSIONS_JIMPLE}
                    extensions
                    cuda/COM_sanity_checks
                    linux
                    ${REGRESSIONS_CHERI}
                    ${REGRESSIONS_PYTHON}
                    ${REGRESSIONS_PYTHON_INTENSIVE}
                    ${REGRESSIONS_CONSENSUS}
                    ${REGRESSIONS_MOPSA}
                    ${REGRESSIONS_NUMPY}
                    ${REGRESSIONS_HUMANEVAL}
                    ${REGRESSIONS_QUIXBUGS}
                    ${REGRESSIONS_TYPEEVALPY}
                    ${REGRESSIONS_PYTHON_COVERAGE}
                    ${REGRESSIONS_PYTHON_CONTRACTS}
                    ${REGRESSIONS_AI_GENERATED_CODE}
                    ${REGRESSIONS_LD}
                    ${REGRESSIONS_RUST}
                    ${REGRESSIONS_LLM}
                    ${TEST_GENERATION}
                    ltl
                    goto-coverage
                    goto-transcoder
                    goto2lean
                    parallel-solving
                    loop-invariants
                    field-sensitivity
                    function_contract
                    witnesses_validate/reachsafety-violationwitness
                    witnesses_validate/reachsafety-correctnesswitness
                    witnesses_validate/termination-violationwitness
                    witnesses_validate/memsafety-violationwitness
       )
  else()
    set(REGRESSIONS $ENV{BENCHMARK_TO_RUN}) # run a single user-specified benchmark
    # create a directory at config time. Test logs will be saved in this directory.
    set(OUT_DIR $ENV{LOG_DIR})
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${OUT_DIR})
  endif()
endif()

# CORE is a budget, not just a verdict: no CORE test may exceed 30 seconds.
# CORE is what every platform and every reduced configuration runs -- the
# Windows and macOS legs below, and the CORE_REGRESSION_ONLY builds (coverage,
# sanitizers) -- so a slow CORE test is paid for on every one of them, and it is
# the set a contributor waits on before a PR can merge. A test that needs longer
# belongs in THOROUGH, which runs on Linux only.
#
# Measure in the DebugOpt PR build, not in a coverage or sanitizer build. Those
# instrument every basic block and run at -j4: the same tests measure a median
# 4.0x slower there (p90 5.5x), so a 30s rule applied to their numbers demotes
# tests that take 5s in the build that actually gates PRs.
#
# To re-check, take a green `Build ESBMC (ubuntu-24.04)` job and read the
# durations ctest prints:
#     gh api repos/esbmc/esbmc/actions/jobs/<job-id>/logs \
#       | grep -oP 'Test\s+#\d+:\s+\S+\s+\.*\s+\S+\s+[\d.]+\s+sec'
# then cross-reference each name against its test.desc first line; only CORE
# rows count. 410 tests were moved CORE -> THOROUGH on this basis on 2026-09-09
# (runs 34333868660 DebugOpt and 34322944627 coverage); nothing then exceeded
# 30s in either configuration.
#
# The slow/very-slow lists further down are a different thing: they widen the
# per-test *timeout* for tests that legitimately sit near the cap, and say
# nothing about which mode a test belongs in.
foreach(regression IN LISTS REGRESSIONS)
    if(WIN32 OR APPLE) # FUTURE: configure suites using an option
        set(MODES CORE KNOWNBUG FUTURE)
    else()
        set(MODES CORE KNOWNBUG FUTURE THOROUGH)
    endif()
    # ENABLE_SANITIZER_CI mirrors CORE_REGRESSION_ONLY but is keyed on the
    # sanitizer workflow rather than benchmark bring-up. Sanitizer-instrumented
    # builds run 3-5x slower; restricting to CORE keeps each leg of the matrix
    # inside the workflow's 90-minute budget.
    if(CORE_REGRESSION_ONLY OR ENABLE_SANITIZER_CI)
      set(MODES CORE)
    endif()
    add_esbmc_regression("${regression}" "${MODES}")
endforeach()

# Cross-backend regression testing (esbmc/esbmc#1118). Off unless a backend is
# named, so an ordinary build registers exactly the tests it did before. Each
# named backend re-registers CROSS_BACKEND_SUITES as
# `regression/<suite>/<test>[<backend>]`, labelled `cross-backend` and
# `cross-backend/<backend>`, so one backend can be run on its own:
#     cmake -DCROSS_BACKEND_SOLVERS="z3;bitwuzla" ...
#     ctest -L "cross-backend/z3"
# smtlib additionally needs a solver binary, which has to be supplied through
# the same mechanism (--smtlib-solver-prog), and that program's own timeout can
# change verdicts -- so it is deliberately not enabled by default here.
set(CROSS_BACKEND_SOLVERS "" CACHE STRING
    "Backends to additionally run CROSS_BACKEND_SUITES under, e.g. z3;bitwuzla")
set(CROSS_BACKEND_SUITES "esbmc" CACHE STRING
    "Suites re-run under every entry of CROSS_BACKEND_SOLVERS")

if(CROSS_BACKEND_SOLVERS)
    string(REPLACE " " ";" _available_solvers "${ESBMC_AVAILABLE_SOLVERS}")
    list(REMOVE_ITEM _available_solvers "")

    foreach(solver IN LISTS CROSS_BACKEND_SOLVERS)
        if(NOT solver IN_LIST _available_solvers)
            message(FATAL_ERROR
                    "CROSS_BACKEND_SOLVERS names '${solver}', which this build "
                    "does not have. Available: ${_available_solvers}")
        endif()
        foreach(suite IN LISTS CROSS_BACKEND_SUITES)
            if(NOT IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${suite}")
                message(FATAL_ERROR "CROSS_BACKEND_SUITES names '${suite}', which is not a suite")
            endif()
            add_esbmc_regression("${suite}" "${MODES}" "${solver}")
        endforeach()
    endforeach()
    message(STATUS "Cross-backend regression: ${CROSS_BACKEND_SUITES} x ${CROSS_BACKEND_SOLVERS}")
endif()

# Tests that legitimately run close to the per-test TIMEOUT on CI's Linux
# runners (locally ~20-30s; CI ~75-110s; CI cap 120s, leaving no headroom).
# Double their TIMEOUT relative to the global cap so transient CI slowness
# doesn't flap them, while keeping the rest of the suite's fail-fast budget
# unchanged.
math(EXPR ESBMC_REGRESS_TIMEOUT_SLOW "${ESBMC_REGRESS_TIMEOUT} * 2")
set(_slow_regression_tests
    "regression/humaneval/humaneval_34"
    "regression/humaneval/humaneval_54"
    # humaneval_111 / _153 / _161 used to fast-crash with
    # "X() requires constant string" during conversion; with the
    # consteval+nondet fallback in PR #4811 they now reach symex and
    # need the extra budget to finish on slower CI runners.
    "regression/humaneval/humaneval_111"
    "regression/humaneval/humaneval_129"
    "regression/humaneval/humaneval_153"
    "regression/humaneval/humaneval_161"
    # humaneval_109 (move_one_ball) verifies SUCCESSFUL but is slow: ~32s on a
    # fast local build, and it exceeds the 120s per-test cap on the DebugOpt
    # static Linux runner (sorted()/min()/index()/slice+concat over a list under
    # --smt-during-symex --smt-symex-guard --bitwuzla). Give it the 2x budget so
    # transient CI slowness doesn't time it out (#5189).
    "regression/humaneval/humaneval_109"
    # humaneval_90 used to fast-crash with the member2t assertion
    # ("source->type->type_id == struct_id ...") when next_smallest()'s
    # inline optional comparison (None | int == 2) was lowered. With the
    # materialise-before-member fix the crash is gone and ESBMC reaches the
    # real sorted(set(lst)) symex, which does not converge under the default
    # budget. It stays KNOWNBUG; the larger inner timeout lets testing_tool
    # record the KNOWNBUG verdict instead of ctest hard-killing the run.
    "regression/humaneval/humaneval_90"
    # humaneval_39 used to fast-abort in get_significand_width when prime_fib's
    # math.sqrt() was applied to an any-typed value. With the nondet
    # over-approximation fix the abort is gone and ESBMC reaches the real
    # prime_fib symex (a `while True` loop over a growing Fibonacci list),
    # which does not converge under the default budget. It stays KNOWNBUG; the
    # larger inner timeout lets testing_tool record the KNOWNBUG verdict
    # instead of ctest hard-killing the run.
    "regression/humaneval/humaneval_39"
    # humaneval_145 used to fast-fail with "TypeError: str() expects a string
    # argument" when order_by_points()'s nested digits_sum(n) ran `str(n)` on an
    # unresolved (any_type) parameter. With the str()-of-unresolved-arg fix
    # (PR #5225) the spurious error is gone and ESBMC reaches the real
    # order_by_points symex (sorted(key=digits_sum) with a str(int)+int(digit)
    # comprehension under --unwind 20), which does not converge under the
    # default budget. It stays KNOWNBUG; the larger inner timeout lets
    # testing_tool record the KNOWNBUG verdict instead of ctest hard-killing.
    "regression/humaneval/humaneval_145"
    # humaneval_93 used to fast-fail with "Unsupported reassignment from dict to
    # list" when encode()'s `dict([(i, chr(ord(i) + 2)) for i in vowels])` was
    # rejected during conversion. With the dict()-over-comprehension lowering
    # (PR #5223) the spurious error is gone and ESBMC reaches the real encode
    # symex (swapcase + dict-populate loop + join over the message under
    # --unwind 20), which does not converge under the default budget. It stays
    # KNOWNBUG; the larger inner timeout lets testing_tool record the KNOWNBUG
    # verdict instead of ctest hard-killing the run.
    "regression/humaneval/humaneval_93"
    "regression/quixbugs/flatten_fail"
    "regression/quixbugs/next_palindrome"
    "regression/quixbugs/pascal"
    "regression/ai-generated-code/two_sum"
    # lis_fail runs the real longest-increasing-subsequence body (dict +
    # list-comprehension over range + max()) under its
    # --incremental-bmc/--smt-during-symex/--bitwuzla config, landing at ~107s
    # on the DebugOpt Linux runner (~125s locally) -- right at the 120s cap with
    # no headroom -- so transient CI scheduling jitter tips it over (it timed
    # out at 120.02s in #5236, a run that does not touch its code path). Give it
    # the 2x budget like the other borderline quixbugs tests.
    "regression/quixbugs/lis_fail"
    # next_permutation(_fail) used to fast-crash with "Tuple unpacking only
    # supports simple names, not Subscript". With subscript-target unpacking
    # support (#4792) the swap converts and ESBMC reaches the real nested-loop
    # symex (plus reversed()/slice-assign), which does not converge. These stay
    # KNOWNBUG; the larger inner timeout lets testing_tool record the KNOWNBUG
    # verdict instead of ctest hard-killing the run.
    "regression/quixbugs/next_permutation"
    "regression/quixbugs/next_permutation_fail"
    # powerset_fail reaches VERIFICATION FAILED since #8537 but takes 91-124s
    # on the DebugOpt Linux runner, so the 120s cap kills it intermittently.
    "regression/quixbugs/powerset_fail"
    # Bitwuzla rebuilds p from two 32-bit halves of &x in each of the three
    # claims: 98-104s on the DebugOpt Linux runner against the 120s cap.
    "regression/esbmc/null_offset_stale_value_set"
    # Verifies with the expected verdict but slowed 2.5x after #9294 (#9516):
    # 9-33s to 44-68s on the DebugOpt Linux runner, and runner noise pushed it
    # past the 120s cap on unrelated PRs.
    "regression/esbmc-cpp/cpp/vector_reserve_realloc_nested"
    # #10965 stops carrying a struct that holds a pointer, so flat_map's vector
    # copies are no longer folded (#10982): ~20s locally, ~4.5x that on the
    # DebugOpt Linux runner.
    "regression/esbmc-cpp/cpp/github_7797_flat_map_update"
    # depth_first_search_fail builds a small Node graph and recurses over each
    # node's `successors` list. Under the object-model migration (#3067) every
    # instance is a heap Class* and a Class* read out of a list into a recursive
    # call carries an imprecise (unknown) points-to, so deep unwinding triggers a
    # failed-symbol dereference cascade that does not converge (the original
    # --unwind 5 ran >10min). The test's bound was lowered to --unwind 2, which
    # still reaches the expected VERIFICATION FAILED in ~30s locally; the 2x
    # budget covers the DebugOpt Linux runner's slowdown. The points-to-precision
    # regression is tracked separately.
    "regression/quixbugs/depth_first_search_fail"
    # breadth_first_search_fail used to fast-fail with
    # "NameError: name 'Queue' is not defined" because aliased deque imports
    # were not resolved. With PR #5008 the alias fix and popleft/appendleft
    # support land, so ESBMC now reaches the real BFS symex (deque + set +
    # 6-node graph). breadth_first_search does not converge under
    # --incremental-bmc (the __memcpy_impl loop in the list OM, string.c:278),
    # stays KNOWNBUG and passes by timing out, so it runs at the base budget.
    # breadth_first_search_fail is CORE since #7235 and reaches its
    # VERIFICATION FAILED at ~123s on the DebugOpt Linux runner, so the 2x
    # budget is what keeps it off the 120s cap -- removing it flaps the test.
    "regression/quixbugs/breadth_first_search_fail"
    # reverse_linked_list used to fast-crash with a SIGSEGV when comparing a
    # None-handle (pointer-width int) against a by-value Node struct via ==.
    # With the pointer-identity reconciliation fix (PR #5274) the crash is gone
    # and ESBMC reaches the real linked-list reversal symex (list-equality +
    # loop scalability wall), which does not converge under --incremental-bmc.
    # It stays KNOWNBUG; the larger inner timeout lets testing_tool record the
    # KNOWNBUG verdict instead of ctest hard-killing the run.
    "regression/quixbugs/reverse_linked_list"
    # github_2335_1 verifies SUCCESSFUL but sits exactly on the cap: ~30s
    # locally, 120.15s on the DebugOpt Linux runner. Its cost is one k
    # iteration of the --no-reachable-memory-leak closure over a 30-object heap
    # (10 slots x 3 nodes), so bounding --k-step does not shrink it. With no
    # headroom it flaps on runner jitter, and has timed out at exactly 120.15s
    # in #6609 and #6611 -- neither of which touches its code path (#6611 adds
    # only two test directories and no source at all).
    "regression/esbmc/github_2335_1"
    # github_4435 was a soundness false alarm on the SV-COMP libvsync
    # bounded_mpmc_check_full benchmark; the underlying deref unit
    # mismatch is fixed by PR #4939, but the full benchmark
    # (6055-line preprocessed libvsync) does not converge under
    # `--unlimited-k-steps` on CI runners. Marked FUTURE (BMC scalability);
    # the larger inner timeout lets testing_tool record the FUTURE
    # verdict instead of ctest hard-killing the run.
    "regression/esbmc-unix/github_4435"
    # github_4782_object_size pinned the old crash where a non-array pointer
    # reaching __ESBMC_get_object_size (a set() of user objects in a graph
    # traversal) dereferenced an empty deref item. PR #4805 keeps the receiver
    # list-typed, so the array protocol -- and that crash -- is no longer
    # taken; under --incremental-bmc the (correct) program now hits the same
    # symbolic-list scalability wall as quixbugs/topological_ordering and does
    # not converge. Marked KNOWNBUG; the larger inner timeout lets testing_tool
    # record the KNOWNBUG verdict instead of ctest hard-killing the run (#4805).
    "regression/python/github_4782_object_size"
    # dict65_4 and dictcomp_readback_func_fail still verify with the expected
    # verdict, but PR #4805's list-OM copy/compare changes slowed them across
    # the 120s cap on the DebugOpt Linux runner (dict65_4 ~89s->~121s,
    # dictcomp ~110s->~117s locally). They stay CORE; the 2x budget gives the
    # extra headroom so they finish and match instead of being hard-killed.
    "regression/python/dict65_4"
    "regression/python/dictcomp_readback_func_fail"
    # math_log-rec1 and multi_dimensional_array_1-success are THOROUGH
    # --boolector tests that still verify SUCCESSFUL with the expected verdict,
    # but making --irep2-bodies the default (V.4.4) adds the goto-convert
    # round-trip's overhead, tipping these already-borderline tests across the
    # 120s cap on the DebugOpt Linux runner (both hit ~120s in #5366 CI; locally
    # ~47s / ~114s with Bitwuzla, verdict-identical with --no-irep2-bodies). The
    # 2x budget restores headroom; the W1 round-trip removal will later reclaim
    # the overhead.
    "regression/esbmc/math_log-rec1"
    "regression/esbmc/multi_dimensional_array_1-success"
    # str_rsplit verifies SUCCESSFUL but is heavy: under --incremental-bmc it
    # climbs to k=5 before the forward condition converges, re-running symex and
    # a fresh Bitwuzla query at each step over the str/list operational models
    # (rsplit + list-equality + __memcmp_impl). It lands at ~106s on the DebugOpt
    # Linux runner -- right at the 120s cap with no headroom -- so the slower
    # macOS arm64 runner tips it over (timed out at 120s in #5579 CI, a run that
    # does not touch its code path). Give it the 2x budget so transient
    # runner-speed differences don't flap it.
    "regression/python/str_rsplit"
    # set_variadic_methods verifies SUCCESSFUL but is heavy: under
    # --incremental-bmc it climbs k while re-running symex over the set/list
    # operational models (variadic union/intersection/difference fold to
    # __ESBMC_list_extend + __memcpy_impl loops), re-encoding ~1400 VCCs and a
    # fresh Bitwuzla query each step. It lands ~137s locally and timed out at
    # 120.71s on the DebugOpt Linux runner in #5705 CI -- a run that does not
    # touch its code path. Give it the 2x budget so transient CI slowness does
    # not flap it.
    "regression/python/set_variadic_methods"
    # github_4634 verifies SUCCESSFUL but searches without a k bound
    # (--incremental-bmc --unlimited-k-steps, with --data-races-check and
    # --state-hashing), so its cost is set by how many steps it takes to
    # converge rather than by a fixed unwind. It measures ~107s locally
    # against the 120s cap and timed out on the DebugOpt Linux runner in
    # #7073 CI -- a comment-only change that cannot reach its code path.
    "regression/esbmc/github_4634"
    # nn-tanh_5_unsafe is a single --boolector float query: 16.7s on x86_64 but
    # over the 120s cap on aarch64, where the whole floats-regression suite runs
    # ~3x slower while the rest of the suite matches x86 to within 5%. The
    # Boolector aarch64 FP slowdown is tracked in #7308; the 2x budget keeps the
    # armv8 leg green meanwhile.
    "regression/floats-regression/nn-tanh_5_unsafe"
    "regression/consensus/get_subtree_index"
    "regression/consensus/compute_shuffled_index"
    # 70-116s on the DebugOpt Linux runner; hit the 120s cap in #10866 CI.
    "regression/cuda/Supported_long_time/056_pass"
    # 66-111s on the DebugOpt Linux runner at -j2. -j3 (#13219) takes the first
    # to the 120s cap and the others within 11s of it.
    "regression/quixbugs/shortest_path_lengths"
    "regression/python/github_11484"
    "regression/numpy/np_linalg_runtime_svd_hermitian_success"
)
math(EXPR ESBMC_REGRESS_CTEST_TIMEOUT_SLOW
     "${ESBMC_REGRESS_TIMEOUT_SLOW} + 30")

# Tests that exceed even the 2x slow tier on Debug+Opt Linux runners.
math(EXPR ESBMC_REGRESS_TIMEOUT_VERY_SLOW "${ESBMC_REGRESS_TIMEOUT} * 3")
math(EXPR ESBMC_REGRESS_CTEST_TIMEOUT_VERY_SLOW
     "${ESBMC_REGRESS_TIMEOUT_VERY_SLOW} + 30")
set(_very_slow_regression_tests
    # humaneval_62 (derivative) verifies SUCCESSFUL but is heavy: its body is a
    # list comprehension over enumerate(xs) followed by a slice
    # ([(i * x) for i, x in enumerate(xs)][1:]) under --unwind 20, which unwinds
    # the list-OM loops 20x and feeds a large bit-vector query (encode ~16s +
    # Bitwuzla ~54s locally). It times out at the 120s per-test cap on the
    # DebugOpt static Linux runner; an assertions-on build measures ~248s, the
    # same band as the other tests in this tier. Give it the 3x budget so it
    # doesn't flap.
    "regression/humaneval/humaneval_62"
    # list-slice-step-reverse verifies SUCCESSFUL but is symex-bound (reverse
    # slicing under --unwind 7 --smt-symex-guard --bitwuzla). It is ~70s locally
    # but on the DebugOpt Linux runner it is still mid-symex when the 120s cap
    # fires, so 2x has no guaranteed headroom; give it the 3x budget.
    "regression/python/list-slice-step-reverse"
    # problem1_fail was FUTURE for scalability (#4932); it converges now, at
    # ~90s under the harness on a local RelWithDebInfo build. humaneval_62
    # above is ~70s locally against ~248s with assertions on, and that ratio
    # puts this past the 2x tier's 240s (#7679). Its VmPeak is ~4.7GiB against
    # the global 8GiB RLIMIT_AS, which has no per-test override.
    "regression/python-intensive/problem1_fail"
)

# KNOWNBUG tests that only ever end by timeout. Waiting for the whole budget
# tells nothing more; the bug counts as fixed once the test ends in a quarter.
math(EXPR ESBMC_REGRESS_TIMEOUT_SHORT "${ESBMC_REGRESS_TIMEOUT} / 4")
math(EXPR ESBMC_REGRESS_CTEST_TIMEOUT_SHORT
     "${ESBMC_REGRESS_TIMEOUT_SHORT} + ${ESBMC_REGRESS_TIMEOUT_GRACE}")
set(_timeout_only_knownbug_tests
    # Even a graph with one edge takes minutes (#4802).
    "regression/quixbugs/shortest_paths"
    "regression/quixbugs/shortest_paths_fail"
)

foreach(_t IN LISTS _slow_regression_tests)
    if(TEST ${_t})
        # Three coupled budgets to keep aligned:
        #  - ctest TIMEOUT (outer): hard kill -- if it fires first the
        #    test is reported FAILED by ctest, the testing_tool's
        #    KNOWNBUG regex check never runs, and the build fails.
        #  - ESBMC_REGRESS_TIMEOUT env (inner): testing_tool's own
        #    timeout. When it fires, testing_tool gracefully terminates
        #    the ESBMC subprocess and continues to do its regex check
        #    against partial output, so a KNOWNBUG test correctly
        #    decides "no SUCCESSFUL printed -> KNOWNBUG satisfied".
        # The outer must comfortably exceed the inner so testing_tool
        # wins the race (kill + grace + regex check time).
        set_tests_properties(${_t} PROPERTIES
          TIMEOUT ${ESBMC_REGRESS_CTEST_TIMEOUT_SLOW}
        )
        esbmc_set_regression_environment(${_t} ${ESBMC_REGRESS_TIMEOUT_SLOW})
    endif()
endforeach()
foreach(_t IN LISTS _timeout_only_knownbug_tests)
    if(TEST ${_t})
        set_tests_properties(${_t} PROPERTIES
          TIMEOUT ${ESBMC_REGRESS_CTEST_TIMEOUT_SHORT}
        )
        esbmc_set_regression_environment(${_t} ${ESBMC_REGRESS_TIMEOUT_SHORT})
    endif()
endforeach()
foreach(_t IN LISTS _very_slow_regression_tests)
    if(TEST ${_t})
        set_tests_properties(${_t} PROPERTIES
          TIMEOUT ${ESBMC_REGRESS_CTEST_TIMEOUT_VERY_SLOW}
        )
        esbmc_set_regression_environment(${_t} ${ESBMC_REGRESS_TIMEOUT_VERY_SLOW})
    endif()
endforeach()

if(ENABLE_LIBCXX_TESTS)
    add_subdirectory(libcxx)
endif()
