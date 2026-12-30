#!/usr/bin/env bash
# Rebuild the isolated AICPU OPP package and the MC2 CCU Direct binaries that
# run-gap-bench.sh needs. The 950PR container restart wiped the previous
# /tmp run root, so both artifacts are recreated in a persistent directory.
set -u
set -o pipefail
export LC_ALL=C
run=${1:-}
if [[ -z "$run" || "$run" != /* ]]; then
    echo 'Usage: prepare-artifacts.sh NEW_ABSOLUTE_RUN_DIR' >&2
    exit 2
fi
repo=${HCCL_API_TEST_REPO:-/home/benchmark/hccl_api_test}
mpi=${MPI_ROOT:-/usr/local/mpich}
aicpu_env=${AICPU_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
ccu_env=${CCU_CANN_ENV:-/opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh}
mkdir -p "$run/logs" || exit 2
date -Is > "$run/prepare-started.txt"
git -C "$repo" rev-parse HEAD > "$run/hccl-api-test.commit"

aicpu_rc=0
(
    source "$aicpu_env" || exit 4
    export PATH="$mpi/bin:$PATH"
    pkg="$repo/custom_op_aicpu/build_out/custom_opp_ubuntu_x86_64.run"
    test -r "$pkg" || exit 3
    sha256sum "$pkg" "$ASCEND_HOME_PATH/lib64/libhcomm.so"
    mkdir "$run/opp-aicpu" || exit 1
    unset ASCEND_CUSTOM_OPP_PATH
    "$pkg" --quiet --install-path="$run/opp-aicpu" || exit $?
    export ASCEND_CUSTOM_OPP_PATH="$run/opp-aicpu/vendors/customize"
    export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
    export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
    test -f "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info" || exit 4
    cat "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info"
    ldd "$repo/bin/alltoall_test" | grep 'libcust_opapi\|libhcomm\|libmpi'
    ldd "$repo/bin/alltoallv_test" | grep 'libcust_opapi\|libhcomm\|libmpi'
) > "$run/logs/aicpu-prepare.log" 2>&1 || aicpu_rc=$?
printf '%s\n' "$aicpu_rc" > "$run/logs/aicpu-prepare.status"

ccu_rc=0
(
    source "$ccu_env" || exit 4
    export PATH="$mpi/bin:$PATH"
    cmake -S "$repo/mc2_ccu_direct_bench" -B "$run/build-mc2-ccu" -DMPI_HOME="$mpi" &&
        cmake --build "$run/build-mc2-ccu" --parallel 6
) > "$run/logs/build-mc2-ccu.log" 2>&1 || ccu_rc=$?
printf '%s\n' "$ccu_rc" > "$run/logs/mc2-ccu-build.status"
ls -l "$run/build-mc2-ccu/bin" >> "$run/logs/build-mc2-ccu.log" 2>&1
date -Is > "$run/prepare-finished.txt"
printf 'aicpu=%s ccu=%s\n' "$aicpu_rc" "$ccu_rc" | tee "$run/prepare-status.txt"
(( aicpu_rc == 0 && ccu_rc == 0 ))