function(esbmc_set_regression_environment test_name timeout)
    string(REGEX REPLACE "^regression/([^/]+)/.*" "\\1" suite "${test_name}")
    set(memory_limit "${ESBMC_REGRESS_MEMORY_LIMIT}")
    if(DEFINED ESBMC_REGRESS_MEMORY_LIMIT_${suite})
        set(memory_limit "${ESBMC_REGRESS_MEMORY_LIMIT_${suite}}")
    endif()
    set_tests_properties(${test_name} PROPERTIES
        ENVIRONMENT "ESBMC_REGRESS_TIMEOUT=${timeout};ESBMC_REGRESS_MEMORY_LIMIT=${memory_limit}")
endfunction()
