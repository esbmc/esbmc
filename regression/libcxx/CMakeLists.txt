if(NOT DOWNLOAD_DEPENDENCIES AND NOT FETCHCONTENT_SOURCE_DIR_LIBCXX_TESTS)
    message(FATAL_ERROR
        "Set FETCHCONTENT_SOURCE_DIR_LIBCXX_TESTS to a local libcxx source directory "
        "or enable DOWNLOAD_DEPENDENCIES")
endif()

include(FetchContent)

# Only the test sources and support headers are needed.
set(libcxx_version 21.1.3)
fetchcontent_declare(libcxx_tests
    URL "https://github.com/llvm/llvm-project/releases/download/llvmorg-${libcxx_version}/libcxx-${libcxx_version}.src.tar.xz"
    URL_HASH SHA256=598f301eda6ae83e0a9cb219933d01ac0a298c78d04f43a7d017a5b8b3346c71
    SOURCE_SUBDIR do-not-configure-libcxx)
fetchcontent_makeavailable(libcxx_tests)

set(LIBCXX_TEST_STANDARDS "11;14;17;20;23;26" CACHE STRING
    "C++ language modes for libc++ tests")
set(test_root "${libcxx_tests_SOURCE_DIR}/test")
set(LIBCXX_TEST_ROOT "${test_root}" CACHE INTERNAL "libc++ test sources for CI bundles")
set(discovery "${CMAKE_CURRENT_SOURCE_DIR}/discover.py")
option(LIBCXX_RUN_EXCLUDED "Also register excluded libc++ test cases" OFF)
if(NOT LIBCXX_RUN_EXCLUDED)
    set(exclusions "${CMAKE_CURRENT_SOURCE_DIR}/excluded.yaml")
    set(exclusion_args --exclude "${exclusions}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${discovery}" ${exclusions})
execute_process(
    COMMAND "${Python_EXECUTABLE}" "${discovery}" "${test_root}/std"
        --standards ${LIBCXX_TEST_STANDARDS} ${exclusion_args}
    OUTPUT_VARIABLE cases OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT cases)
    message(FATAL_ERROR "No libc++ tests found in ${test_root}/std")
endif()

string(REPLACE "\n" ";" cases "${cases}")
foreach(entry IN LISTS cases)
    string(SUBSTRING "${entry}" 0 2 std)
    string(SUBSTRING "${entry}" 3 -1 case)
    set(name "regression/libcxx/cxx${entry}")
    if(case MATCHES "[.]fail[.]cpp$")
        add_test(NAME "${name}" COMMAND "${CMAKE_COMMAND}"
            "-DESBMC=$<TARGET_FILE:esbmc>" "-DTEST_ROOT=${test_root}"
            "-DCASE=${case}" "-DSTD=${std}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/reject.cmake")
    else()
        add_test(NAME "${name}" COMMAND esbmc --parse-only --std "c++${std}"
            "-I${test_root}/support" "${test_root}/std/${case}")
    endif()
    set_tests_properties("${name}" PROPERTIES
        LABELS "regression;libcxx;libcxx-cxx${std}" TIMEOUT 30)
endforeach()
