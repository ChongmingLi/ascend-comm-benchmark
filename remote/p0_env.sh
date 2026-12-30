#!/usr/bin/env bash
# Source in a fresh shell per backend.
mpi=${MPI_HOME:-/usr/local/mpich}
if [[ "$1" == mc2_ccu_direct ]]; then
    source "${CCU_CANN_ENV:-/opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh}" || return 1
    unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR
elif [[ "$1" == aicpu_ts ]]; then
    source "${AICPU_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}" || return 1
    export ASCEND_CUSTOM_OPP_PATH="${AICPU_VENDOR:-/home/benchmark/gap-bench/run-20261228b/opp-aicpu/vendors/customize}"
    export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
    export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
    test -r "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info" || return 1
else
    return 2
fi
export MPI_HOME="$mpi"
export PATH="$mpi/bin:$PATH"
export LD_LIBRARY_PATH="$mpi/lib:${LD_LIBRARY_PATH:-}"
unset HCCL_TEST_USE_DEVS HCCL_API_TEST_CAPTURE_MODE
export HCCL_TEST_PROFILING=0
