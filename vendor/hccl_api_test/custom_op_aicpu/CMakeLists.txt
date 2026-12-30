cmake_minimum_required(VERSION 3.16.0)
project(opp)

include(cmake/config.cmake)
include(cmake/func.cmake)
include(cmake/intf.cmake)

option(HCCL_API_TEST_COMM_ONLY "Delay Commit for communication-only diagnosis" OFF)
set(HCCL_API_TEST_COMM_ONLY_VALUE 0)
set(HCCL_API_TEST_MEASUREMENT_MODE normal)
set(HCCL_API_TEST_DELAY_NOPS 0)
if(HCCL_API_TEST_COMM_ONLY)
    set(HCCL_API_TEST_COMM_ONLY_VALUE 1)
    set(HCCL_API_TEST_MEASUREMENT_MODE comm_only)
    set(HCCL_API_TEST_DELAY_NOPS 5000000)
endif()
set(HCCL_API_TEST_ALG_OP "" CACHE STRING "Operator alias for forced algorithm selection")
set(HCCL_API_TEST_ALG_CONFIG "" CACHE STRING "Forced HCCL algorithm configuration")
if((HCCL_API_TEST_ALG_OP STREQUAL "" AND NOT HCCL_API_TEST_ALG_CONFIG STREQUAL "") OR
   (NOT HCCL_API_TEST_ALG_OP STREQUAL "" AND HCCL_API_TEST_ALG_CONFIG STREQUAL ""))
    message(FATAL_ERROR "HCCL_API_TEST_ALG_OP and HCCL_API_TEST_ALG_CONFIG must be set together")
endif()
if(NOT HCCL_API_TEST_ALG_CONFIG STREQUAL "")
    if(NOT HCCL_API_TEST_ALG_OP MATCHES "^(allgather|reducescatter|allreduce|alltoall|alltoallv)$")
        message(FATAL_ERROR "Unsupported HCCL_API_TEST_ALG_OP: ${HCCL_API_TEST_ALG_OP}")
    endif()
    # algConfig 允许对外算法名（如 sole[mesh]）
    string(LENGTH "${HCCL_API_TEST_ALG_CONFIG}" HCCL_API_TEST_ALG_LENGTH)
    # Keep external configuration brackets intact in the generated header and
    # package marker. Validate transport characters, not the SDK's grammar.
    string(REPLACE "[" "" HCCL_API_TEST_ALG_CHECK "${HCCL_API_TEST_ALG_CONFIG}")
    string(REPLACE "]" "" HCCL_API_TEST_ALG_CHECK "${HCCL_API_TEST_ALG_CHECK}")
    if(HCCL_API_TEST_ALG_LENGTH GREATER 127 OR
       NOT HCCL_API_TEST_ALG_CHECK MATCHES "^[A-Za-z0-9_.:=,+-]*$")
        message(FATAL_ERROR "Invalid HCCL_API_TEST_ALG_CONFIG: use 1-127 ASCII letters, digits, _ . : = , + - [ ]; no whitespace or quotes")
    endif()
    set(HCCL_API_TEST_PACKAGE_OPERATOR "${HCCL_API_TEST_ALG_OP}")
    set(HCCL_API_TEST_PACKAGE_ALGORITHM "${HCCL_API_TEST_ALG_CONFIG}")
else()
    set(HCCL_API_TEST_PACKAGE_OPERATOR "none")
    set(HCCL_API_TEST_PACKAGE_ALGORITHM "auto")
endif()
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/hccl_api_test_package.info.in
    ${CMAKE_CURRENT_BINARY_DIR}/hccl_api_test_package.info
    @ONLY
)

if(ENABLE_CROSS_COMPILE)
    if(${CMAKE_SYSTEM_PROCESSOR} STREQUAL x86_64)
        set(CROSS_COMPILE_PLATFORM aarch64)
    else()
        set(CROSS_COMPILE_PLATFORM x86_64)
    endif()
    set(PLATFORM ${CMAKE_SYSTEM_PROCESSOR})
    set(CMAKE_COMPILE_COMPILER_LIBRARY ${ASCEND_CANN_PACKAGE_PATH}/${PLATFORM}-linux/devlib/linux/${CROSS_COMPILE_PLATFORM}/)
    set(CMAKE_COMPILE_RUNTIME_LIBRARY ${ASCEND_CANN_PACKAGE_PATH}/${PLATFORM}-linux/devlib/${CROSS_COMPILE_PLATFORM}/)
    if(CMAKE_CROSS_LIBRARY_PATH)
        set(CMAKE_COMPILE_COMPILER_LIBRARY ${CMAKE_CROSS_LIBRARY_PATH})
        set(CMAKE_COMPILE_RUNTIME_LIBRARY ${CMAKE_CROSS_LIBRARY_PATH})
    endif()
    set(CMAKE_SYSTEM_PROCESSOR ${CROSS_COMPILE_PLATFORM})
    set(CMAKE_COMPILE ${CMAKE_CXX_COMPILER})
    set(CMAKE_CXX_COMPILER ${CMAKE_CROSS_PLATFORM_COMPILER})
else()
    set(CMAKE_COMPILE ${CMAKE_CXX_COMPILER})
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/framework)
    add_subdirectory(framework)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
if(ENABLE_TEST AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/testcases)
    add_subdirectory(testcases)
endif()

# modify vendor_name in install.sh and upgrade.sh
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/scripts/upgrade.sh
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/scripts
    COMMAND cp -r ${CMAKE_SOURCE_DIR}/scripts/* ${CMAKE_BINARY_DIR}/scripts/
    COMMAND sed -i "s/vendor_name=customize/vendor_name=${vendor_name}/g" ${CMAKE_BINARY_DIR}/scripts/*
)
add_custom_target(modify_vendor ALL DEPENDS ${CMAKE_BINARY_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/scripts/upgrade.sh)

get_system_info(SYSTEM_INFO)

# gen version.info
add_custom_target(gen_version_info ALL
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/cmake/util/gen_version_info.sh ${ASCEND_CANN_PACKAGE_PATH} ${CMAKE_CURRENT_BINARY_DIR}
)

if(NOT ASCEND_PACK_SHARED_LIBRARY)
    install(DIRECTORY ${CMAKE_BINARY_DIR}/scripts/ DESTINATION . FILE_PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_READ)

    install(FILES ${CMAKE_SOURCE_DIR}/custom.proto DESTINATION packages OPTIONAL)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/version.info
            DESTINATION packages/vendors/${vendor_name}/)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/hccl_api_test_package.info
            DESTINATION packages/vendors/${vendor_name}/)

    # CPack config
    set(CPACK_PACKAGE_NAME ${CMAKE_PROJECT_NAME})
    set(CPACK_PACKAGE_VERSION ${CMAKE_PROJECT_VERSION})
    set(CPACK_PACKAGE_DESCRIPTION "CPack opp project")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "CPack opp project")
    set(CPACK_PACKAGE_DIRECTORY ${CMAKE_INSTALL_PREFIX})
    set(CPACK_PACKAGE_FILE_NAME "custom_opp_${SYSTEM_INFO}.run")
    set(CPACK_GENERATOR External)
    set(CPACK_CMAKE_GENERATOR "Unix Makefiles")
    set(CPACK_EXTERNAL_ENABLE_STAGING TRUE)
    set(CPACK_EXTERNAL_PACKAGE_SCRIPT ${CMAKE_SOURCE_DIR}/cmake/makeself.cmake)
    set(CPACK_EXTERNAL_BUILT_PACKAGES ${CPACK_PACKAGE_DIRECTORY}/_CPack_Packages/Linux/External/${CPACK_PACKAGE_FILE_NAME}/${CPACK_PACKAGE_FILE_NAME})
    include(CPack)
endif()
