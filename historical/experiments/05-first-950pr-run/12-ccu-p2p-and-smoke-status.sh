set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
cmake -S "$repo/examples/ccu/ccu_direct/10_ccu_transfer" -B "$run/build-ccu-write-local" -Dasccomm_DIR="$repo/cmake" -DSCENARIO_NUM=2 >"$run/logs/build-ccu-write-local.log" 2>&1 &&
 cmake --build "$run/build-ccu-write-local" --parallel 6 >>"$run/logs/build-ccu-write-local.log" 2>&1
rc=$?
echo "CCU_P2P_BUILD_RETRY=$rc"
tail -25 "$run/logs/build-ccu-write-local.log"
echo '--- two-rank run ---'
grep -E '^20[0-9]{2}-' "$run/logs/hccl-smoke-v3-availability.txt" 2>/dev/null | tail -9 || true
tail -8 "$run/logs/smoke-v3-status.tsv" 2>/dev/null || true
tail -12 "$run/hccl-smoke-v3/stdout.log" 2>/dev/null || true
tail -3 "$run/logs/build-status.txt"
