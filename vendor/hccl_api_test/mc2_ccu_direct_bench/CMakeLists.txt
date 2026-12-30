# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "NPU architecture of the MC2 client kernels")
set(MPI_HOME "" CACHE PATH "MPI installation prefix; empty means the MPI found in PATH")
set(MC2_INCLUDE_DIR "" CACHE PATH "directory that provides adv_api/hccl/hccl_mc2.h")
set(MC2_LIB_DIR "" CACHE PATH "directory that provides libmc2_client.so")

find_package(ASC REQUIRED)

project(mc2_ccu_direct_bench LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH is not set; source the CANN set_env.sh first")
endif()
set(ASCEND_ROOT $ENV{ASCEND_HOME_PATH})

if("${MC2_INCLUDE_DIR}" STREQUAL "")
    # A packaged CANN keeps the AscendC API tree (adv_api/...) under asc/include;
    # bisheng adds it implicitly, the CXX host pass needs it explicitly.
    foreach(mc2_include_candidate
        "${ASCEND_ROOT}/include"
        "${ASCEND_ROOT}/asc/include"
        "${ASCEND_ROOT}/aarch64-linux/asc/include"
        "${ASCEND_ROOT}/x86_64-linux/asc/include")
        if(EXISTS "${mc2_include_candidate}/adv_api/hccl/hccl_mc2.h")
            set(MC2_INCLUDE_DIR "${mc2_include_candidate}")
            break()
        endif()
    endforeach()
endif()
if(NOT EXISTS "${MC2_INCLUDE_DIR}/adv_api/hccl/hccl_mc2.h")
    message(FATAL_ERROR
        "adv_api/hccl/hccl_mc2.h was not found under ${ASCEND_ROOT}/include or "
        "${ASCEND_ROOT}/asc/include. ASCEND_HOME_PATH must point at a CANN package "
        "that provides Mc2AcquireCcResCtx/Mc2CcKernelLaunch.")
endif()
if("${MC2_LIB_DIR}" STREQUAL "")
    set(MC2_LIB_DIR "${ASCEND_ROOT}/lib64")
    if(NOT EXISTS "${MC2_LIB_DIR}/libmc2_client.so" AND
       EXISTS "${ASCEND_ROOT}/aarch64-linux/lib64/libmc2_client.so")
        set(MC2_LIB_DIR "${ASCEND_ROOT}/aarch64-linux/lib64")
    endif()
endif()
if(NOT EXISTS "${MC2_LIB_DIR}/libmc2_client.so")
    message(FATAL_ERROR "libmc2_client.so was not found under ${MC2_LIB_DIR}; pass -DMC2_LIB_DIR=<dir>")
endif()

if("${MPI_HOME}" STREQUAL "")
    find_path(MPI_INCLUDE_DIR mpi.h)
    find_library(MPI_LIBRARY NAMES mpi)
    if(NOT MPI_INCLUDE_DIR OR NOT MPI_LIBRARY)
        message(FATAL_ERROR "mpi.h/libmpi.so were not found; pass -DMPI_HOME=<mpi prefix>")
    endif()
    get_filename_component(MPI_LIB_DIR "${MPI_LIBRARY}" DIRECTORY)
else()
    set(MPI_INCLUDE_DIR "${MPI_HOME}/include")
    set(MPI_LIB_DIR "${MPI_HOME}/lib")
    if(NOT EXISTS "${MPI_INCLUDE_DIR}/mpi.h")
        message(FATAL_ERROR "mpi.h was not found under ${MPI_INCLUDE_DIR}")
    endif()
endif()

set(MC2_CCU_DIRECT_BENCH_INCLUDES
    "${CMAKE_CURRENT_SOURCE_DIR}/common"
    "${ASCEND_ROOT}/include"
    "${ASCEND_ROOT}/include/hccl"
    "${ASCEND_ROOT}/include/hcomm"
    "${ASCEND_ROOT}/pkg_inc"
    "${ASCEND_ROOT}/pkg_inc/hcomm"
    "${MC2_INCLUDE_DIR}"
    "${MPI_INCLUDE_DIR}"
)

set(MC2_CCU_DIRECT_BENCH_LINK_DIRS
    "${MC2_LIB_DIR}"
    "${ASCEND_ROOT}/lib64"
    "${MPI_LIB_DIR}"
)
set(MC2_CCU_DIRECT_BENCH_RPATH
    "${MC2_LIB_DIR}"
    "${ASCEND_ROOT}/lib64"
    "${MPI_LIB_DIR}"
)

# ascendc_library already contributes the AscendC host runtime libraries.
set(MC2_CCU_DIRECT_BENCH_LIBS
    mc2_client
    hccl
    hcomm
    msprofiler
    mpi
    pthread
)

set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
set(CMAKE_INSTALL_RPATH "${MC2_CCU_DIRECT_BENCH_RPATH}")
set(CMAKE_BUILD_RPATH "${MC2_CCU_DIRECT_BENCH_RPATH}")

function(add_mc2_ccu_direct_bench_target target op_source device_source)
    set(kernel_lib "${target}_kernels")
    ascendc_library(${kernel_lib} STATIC "device/${device_source}")
    target_compile_options(${kernel_lib} PRIVATE --npu-arch=${CMAKE_ASC_ARCHITECTURES})

    add_executable(${target}
        src/mc2_ccu_direct_bench.cc
        opbase/${op_source}
    )
    target_include_directories(${target} PRIVATE ${MC2_CCU_DIRECT_BENCH_INCLUDES})
    target_link_directories(${target} PRIVATE ${MC2_CCU_DIRECT_BENCH_LINK_DIRS})
    target_link_libraries(${target} PRIVATE ${kernel_lib} ${MC2_CCU_DIRECT_BENCH_LIBS})
    # DT_RPATH instead of DT_RUNPATH: the selected libmc2_client.so must win
    # over an older copy reachable through LD_LIBRARY_PATH.
    target_link_options(${target} PRIVATE -Wl,--disable-new-dtags)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2>
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Werror>
        # Newer CANN packages deprecate headers we still compile against; keep
        # that a warning like the mc2_collective samples do.
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-error=deprecated-declarations>
        $<$<COMPILE_LANGUAGE:CXX>:-fstack-protector-strong>
    )
    # OpenMPI's C++ bindings do not build with -Werror; the benchmark only uses
    # the MPI C API.
    target_compile_definitions(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:OMPI_SKIP_MPICXX>
    )
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endfunction()

# Binary names carry the operator token that analyze_hccl_api_profiling.py uses
# to map a profiling directory back to its operator.
add_mc2_ccu_direct_bench_target(mc2_all_gather_test mc2_allgather_test.cc mc2_all_gather.asc)
add_mc2_ccu_direct_bench_target(mc2_all_reduce_test mc2_allreduce_test.cc mc2_all_reduce.asc)
add_mc2_ccu_direct_bench_target(mc2_reduce_scatter_test mc2_reducescatter_test.cc mc2_reduce_scatter.asc)
add_mc2_ccu_direct_bench_target(mc2_alltoall_test mc2_alltoall_test.cc mc2_all_to_all.asc)
add_mc2_ccu_direct_bench_target(mc2_alltoallv_test mc2_alltoallv_test.cc mc2_all_to_all_v.asc)
