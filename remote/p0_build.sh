#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
repo=${HCCL_API_TEST_REPO:-/home/benchmark/hccl_api_test}
python3 p0_stage.py "$repo" source
sha256sum p0_stage.py p0_rank.h p0_build.sh p0_env.sh > build-inputs.sha256
(
    source ./p0_env.sh mc2_ccu_direct
    cmake -S source/mc2_ccu_direct_bench -B ccu -DMPI_HOME="$mpi"
    cmake --build ccu --parallel 4 --target mc2_alltoall_test mc2_all_gather_test mc2_all_reduce_test mc2_alltoallv_test
    sha256sum ccu/bin/* > ccu.sha256
)
(
    source ./p0_env.sh aicpu_ts
    make -C source -j3 ASCEND_DIR="$ASCEND_HOME_PATH" MPI_HOME="$mpi" bin/alltoall_test bin/all_reduce_test bin/all_gather_test bin/alltoallv_test
    sha256sum source/bin/* > aicpu.sha256
)
