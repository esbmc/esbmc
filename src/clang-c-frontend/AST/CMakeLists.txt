add_library(clangcfrontendast build_ast.cpp vfs_adapter.cpp)
target_include_directories(clangcfrontendast
    PRIVATE ${CLANG_INCLUDE_DIRS}
)
# On macOS, -fno-rtti emits private type information for std::exception, and
# then no `catch (const std::exception &)` in esbmc matches libc++'s exceptions.
if(NOT LLVM_ENABLE_RTTI)
  set_target_properties(clangcfrontendast PROPERTIES COMPILE_FLAGS "-fno-rtti")
endif()
target_link_libraries(clangcfrontendast PUBLIC esbmc_common filesystem ${ESBMC_CLANG_LIBS})
