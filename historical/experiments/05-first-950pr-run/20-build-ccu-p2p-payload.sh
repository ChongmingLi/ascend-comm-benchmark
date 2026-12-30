set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
payload="$repo/build/package/asc-comm/payload"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="$payload/lib64:${LD_LIBRARY_PATH:-}"
include_flags="-I$payload/asc/include/comm_api -I$payload/asc/impl/comm_api"
cmake -S "$repo/examples/ccu/ccu_direct/10_ccu_transfer" -B "$run/build-ccu-write-payload" -Dasccomm_DIR="$payload/lib64/cmake" -DSCENARIO_NUM=2 "-DCMAKE_ASC_FLAGS=$include_flags -L$payload/lib64" > "$run/logs/build-ccu-write-payload.log" 2>&1 &&
    cmake --build "$run/build-ccu-write-payload" --parallel 6 >> "$run/logs/build-ccu-write-payload.log" 2>&1
rc=$?
echo "CCU_P2P_PAYLOAD_BUILD_RC=$rc"
printf '%s\n' "$rc" > "$run/logs/ccu-p2p-payload.status"
tail -26 "$run/logs/build-ccu-write-payload.log"
echo '--- native smoke ---'
cat "$run/logs/smoke-v3-status.tsv"
find "$run" -maxdepth 2 -name '*measure.rank*.log' -o -name '*validate.rank*.log' | head -14
if test -f "$run/logs/collective-execution.tsv"; then cat "$run/logs/collective-execution.tsv"; fi
