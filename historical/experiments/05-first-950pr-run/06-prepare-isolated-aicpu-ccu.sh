set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
(
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export PATH=/usr/local/mpich/bin:$PATH
    pkg="$repo/custom_op_aicpu/build_out/custom_opp_ubuntu_x86_64.run"
    sha256sum "$pkg" "$ASCEND_HOME_PATH/lib64/libhcomm.so" | tee "$run/logs/aicpu-fingerprints.txt"
    mkdir "$run/opp-aicpu" || exit 1
    unset ASCEND_CUSTOM_OPP_PATH
    "$pkg" --quiet --install-path="$run/opp-aicpu" > "$run/logs/aicpu-install.log" 2>&1
    rc=$?
    cat "$run/logs/aicpu-install.log"
    (( rc == 0 )) || exit "$rc"
    export ASCEND_CUSTOM_OPP_PATH="$run/opp-aicpu/vendors/customize"
    export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
    export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
    test -f "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info" || exit 4
    cat "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info"
    ldd "$repo/bin/all_gather_test" | grep 'libcust_opapi\|libhcomm'
    cd "$run/hccl-smoke" || exit 1
    bash "$repo/run_benchmark_aicpu.sh" --mode all --skip-build --check --ops allgather,allreduce -d fp16 -n 2 -p 2 -b 4K -e 4K -f 2 --sync mpi --mpich-dir /usr/local/mpich --dry-run
) > "$run/logs/aicpu-prepare.log" 2>&1
rc=$?
echo "AICPU_PREPARE_RC=$rc"
cat "$run/logs/aicpu-prepare.log"
printf '%s\n' "$rc" > "$run/logs/aicpu-prepare.status"
(
    source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
    cmake -S "$run/asc-comm/examples/ccu/ccu_direct/10_ccu_transfer" -B "$run/build-ccu-write" -DSCENARIO_NUM=2 &&
      cmake --build "$run/build-ccu-write" --parallel 6
) > "$run/logs/build-ccu-write.log" 2>&1
ccu=$?
echo "CCU_BUILD_RC=$ccu"
tail -22 "$run/logs/build-ccu-write.log"
printf '%s\n' "$ccu" > "$run/logs/ccu-build.status"
exit "$rc"
