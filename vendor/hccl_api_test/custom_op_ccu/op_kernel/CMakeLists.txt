set(HCCL_API_TEST_KERNEL_OPTIONS -I${CMAKE_SOURCE_DIR}/include)

# set custom compile options
if ("${CMAKE_BUILD_TYPE}x" STREQUAL "Debugx")
    list(APPEND HCCL_API_TEST_KERNEL_OPTIONS -g -O0)
endif()
add_ops_compile_options(ALL OPTIONS ${HCCL_API_TEST_KERNEL_OPTIONS})

add_kernels_compile()
