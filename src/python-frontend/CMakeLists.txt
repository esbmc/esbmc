# `mangle` function is defined in src/scripts/cmake/Utils.cmake
  mangle(${CMAKE_CURRENT_BINARY_DIR}/pythonastgen.c  # an C file output containing python code
         ${CMAKE_CURRENT_SOURCE_DIR} # the input directory folder where python files are located
         RECURSIVE 1
         WILDCARD *.py
         SINGLE
         PREFIX esbmc_pythonastgen_
         MACRO ESBMC_FLAIL
         ACC_HEADERS_INTO ${CMAKE_CURRENT_BINARY_DIR}/pythonastgen.h
         LIST_DIRECTORIES FALSE
  )

# The canonical form of every operational model, computed once with the
# build's Python and bundled beside the sources above. A run whose interpreter
# and bundled sources are those it was built from takes it instead of parsing
# the models again (parser/model_cache.py); any other run parses them.
# The first python3 on PATH, which is the one a run looks for.
set(Python3_FIND_STRATEGY LOCATION)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
file(GLOB_RECURSE python_frontend_sources CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/*.py")
# The cache is keyed by the set of sources too, and a removed one is no
# dependency that changed. Written only when the list differs.
string(REPLACE ";" "\n" python_frontend_source_list "${python_frontend_sources}")
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/python_frontend_sources.txt
     CONTENT "${python_frontend_source_list}\n" @ONLY)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/model_cache.pickle
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/parser/model_cache.py
          ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/model_cache.pickle
  DEPENDS ${python_frontend_sources}
          ${CMAKE_CURRENT_BINARY_DIR}/python_frontend_sources.txt
  COMMENT "Canonicalising the Python operational models"
  VERBATIM)
mangle(${CMAKE_CURRENT_BINARY_DIR}/pythonmodelcache.c
       ${CMAKE_CURRENT_BINARY_DIR}
       model_cache.pickle
       SINGLE
       PREFIX esbmc_pythonmodelcache_
       MACRO ESBMC_FLAIL
       ACC_HEADERS_INTO ${CMAKE_CURRENT_BINARY_DIR}/pythonmodelcache.h
  )

# The parser's bytecode, bundled beside its sources so that a run imports it
# instead of compiling them again (scripts/parser_bytecode.py). The models and
# stubs are the parser's input and __main__.py is run, not imported.
set(parser_modules "")
set(parser_bytecode "")
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sys; print(sys.implementation.cache_tag)"
  OUTPUT_VARIABLE python_cache_tag
  OUTPUT_STRIP_TRAILING_WHITESPACE)
foreach(source IN LISTS python_frontend_sources)
  file(RELATIVE_PATH module ${CMAKE_CURRENT_SOURCE_DIR} ${source})
  if(NOT module MATCHES "^(models|stubs)/|(^|/)__main__\\.py$")
    list(APPEND parser_modules ${module})
    string(REGEX REPLACE "([^/]+)\\.py$" "__pycache__/\\1.${python_cache_tag}.pyc"
           bytecode ${module})
    list(APPEND parser_bytecode ${bytecode})
  endif()
endforeach()
set(parser_bytecode_dir ${CMAKE_CURRENT_BINARY_DIR}/parser_bytecode)
file(MAKE_DIRECTORY ${parser_bytecode_dir})
list(TRANSFORM parser_bytecode PREPEND ${parser_bytecode_dir}/
     OUTPUT_VARIABLE parser_bytecode_files)
add_custom_command(OUTPUT ${parser_bytecode_files}
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_SOURCE_DIR}/scripts/parser_bytecode.py
          ${CMAKE_CURRENT_SOURCE_DIR} ${parser_bytecode_dir} ${parser_modules}
  DEPENDS ${python_frontend_sources} ${CMAKE_SOURCE_DIR}/scripts/parser_bytecode.py
  COMMENT "Compiling the Python parser"
  VERBATIM)
mangle(${CMAKE_CURRENT_BINARY_DIR}/pythonbytecode.c
       ${parser_bytecode_dir}
       ${parser_bytecode}
       SINGLE
       PREFIX esbmc_pythonbytecode_
       MACRO ESBMC_FLAIL
       ACC_HEADERS_INTO ${CMAKE_CURRENT_BINARY_DIR}/pythonbytecode.h
  )

add_library(pythonfrontend STATIC
            python_language.cpp
            python_converter.cpp
            converter/converter_binop.cpp
            converter/converter_class.cpp
            converter/converter_compare.cpp
            converter/converter_dunder.cpp
            converter/converter_expr.cpp
            converter/converter_numpy_dtype.cpp
            converter/value_kinds.cpp
            converter/converter_funcall.cpp
            converter/converter_funcdef.cpp
            converter/converter_stmt.cpp
            converter/converter_view_escape.cpp
            converter/converter_view_builtins.cpp
            converter/converter_view_hoist.cpp
            converter/converter_view_rebind.cpp
            converter/converter_symbols.cpp
            converter/converter_tuple_shape.cpp
            converter/converter_types.cpp
            converter/converter_unop.cpp
            converter/converter_util.cpp
            param_annotations.cpp
            python_adjust.cpp
            class/python_class.cpp
            class/python_class_builder.cpp
            consteval/python_consteval.cpp
            python-dict/dict_core.cpp
            python-dict/dict_nested.cpp
            python-dict/dict_construction.cpp
            python-dict/dict_access.cpp
            python-dict/dict_type_resolution.cpp
            python-dict/dict_assignment.cpp
            python-dict/dict_methods.cpp
            python-dict/dict_compare.cpp
            python_expr_builder.cpp
            exception/python_exception_handler.cpp
            lambda/python_lambda.cpp
            python-list/list_type_inference.cpp
            python-list/list_construction.cpp
            python-list/list_mutation.cpp
            python-list/list_access.cpp
            python-list/list_strided_consumers.cpp
            python-list/list_query.cpp
            python-list/list_string_ops.cpp
            python-list/list_comprehension.cpp
            python-list/list_set_ops.cpp
            python-list/typed_list.cpp
            math/python_math.cpp
            math/bounded_math.cpp
            set/python_set.cpp
            type/python_typechecking.cpp
            pythonastgen.c
            pythonmodelcache.c
            pythonbytecode.c
            module/module_manager.cpp
            module/module_locator.cpp
            module/model_reach.cpp
            converter/converter_model_reach.cpp
            python_annotation/annotation_intrinsics.cpp
            python_annotation/annotation_parser.cpp
            python_annotation/annotation_utils.cpp
            python_annotation/function_values.cpp
            symbol_id.cpp
            attribute_elements.cpp
            type/element_type_registry.cpp
            type/type_handler.cpp
            math/cmath_lowering_policy.cpp
            math/complex_handler.cpp
            math/complex_handler_utils.cpp
            function_call/builtins.cpp
            function_call/expr.cpp
            function_call/str_conv.cpp
            numpy/numpy_call_expr.cpp
            numpy/numpy_dtype.cpp
            numpy/numpy_random.cpp
            numpy/numpy_nditer.cpp
            numpy/dense_spectrum.cpp
            numpy/ndarray_shape.cpp
            function_call/builder.cpp
            string/string_builder.cpp
            string/string_handler.cpp
            string/string_method_handler.cpp
            string/string_handler_utils.cpp
            exception/exception_utils.cpp
            string/char_utils.cpp
            math/math_guard_utils.cpp
            math/parse_float.cpp
            math/python_round.cpp
            tuple/tuple_handler.cpp
            math/convert_float_literal.cpp
            dynamic_type/dynamic_type_handler.cpp)

target_include_directories(pythonfrontend
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${CMAKE_BINARY_DIR}/src/python-frontend
)

target_link_libraries(pythonfrontend PUBLIC esbmc_common nlohmann_json::nlohmann_json
  PRIVATE fmt::fmt bigint clangcfrontend_stuff clangcppfrontend)

add_executable(python2goto python2goto.cpp)
target_include_directories(python2goto
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_sources(python2goto PRIVATE python_blank_library.cpp)
target_link_libraries(python2goto PRIVATE
  esbmc_common pythonfrontend clangcfrontend clangcppfrontend symex langapi
  solvers clibs gotoalgorithms cache goto2c
  filesystem ESBMC::boost ${OS_INCLUDE_LIBS}
  nlohmann_json::nlohmann_json)

set(pysrc_goto ${CMAKE_CURRENT_BINARY_DIR}/pysrc64.goto)
set(pysrc_c    ${CMAKE_CURRENT_BINARY_DIR}/pysrc64.c)
file(GLOB_RECURSE python_model_files CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/models/*.py")

set(pysrc_entry ${CMAKE_CURRENT_BINARY_DIR}/library_entry.py)
file(WRITE ${pysrc_entry}
     "# Entry module for python2goto: the models are what gets compiled.\n")

add_custom_command(OUTPUT ${pysrc_goto}
  COMMAND python2goto library_entry.py --output ${pysrc_goto}
  DEPENDS python2goto ${python_model_files} ${pysrc_entry}
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Generating Python operational models ${pysrc_goto}"
  VERBATIM)

add_custom_command(OUTPUT ${pysrc_c}
  COMMAND ${Python_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/flail.py
          -o ${pysrc_c} ${pysrc_goto}
  DEPENDS ${pysrc_goto} ${CMAKE_SOURCE_DIR}/scripts/flail.py
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Converting ${pysrc_goto} to data"
  VERBATIM)

add_library(pysrclib ${pysrc_c} python_library.cpp)
target_include_directories(pysrclib
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(pysrclib PUBLIC esbmc_common PRIVATE fmt::fmt)
