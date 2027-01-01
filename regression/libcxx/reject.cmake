if(NOT EXISTS "${TEST_ROOT}/std/${CASE}")
    message(FATAL_ERROR "Missing libc++ test source: ${CASE}")
endif()

# WILL_FAIL would also accept unrelated exit codes such as a timeout.
execute_process(
    COMMAND "${ESBMC}" --parse-only --std "c++${STD}"
        "-I${TEST_ROOT}/support" "${TEST_ROOT}/std/${CASE}"
    RESULT_VARIABLE result)
if(NOT result STREQUAL "6")
    message(FATAL_ERROR "Expected a frontend rejection (6) for ${CASE}, got ${result}")
endif()
