set -u
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
export PATH=/usr/local/mpich/bin:$PATH
mkdir -p "$run/ccu-diagnosis"
(
  cmake -S "$repo/mc2_ccu_direct_bench" -B "$run/build-mc2-ccu" -DMPI_HOME=/usr/local/mpich &&
    cmake --build "$run/build-mc2-ccu" --parallel 6
) > "$run/logs/build-mc2-ccu.log" 2>&1 &
pid=$!
cd "$run/asc-comm" || exit 1
find . -type f -name '*.sh' -exec sed -i 's/\r$//' {} +
bash build.sh --help > "$run/logs/asccomm-build-help.txt" 2>&1
head -65 "$run/logs/asccomm-build-help.txt"
echo '--- SDK export references ---'
head -90 cmake/asccomm-config.cmake
echo '--- Native run states ---'
tail -8 "$run/logs/smoke-status.tsv" 2>/dev/null || true
tail -12 "$run/hccl-smoke-v2/stdout.log" 2>/dev/null || true
grep -E '^20[0-9]{2}-' "$run/logs/hccl-smoke-v2-availability.txt" | tail -5 || true
wait "$pid"
rc=$?
echo "BUILD_MC2_CCU_RC=$rc"
printf '%s\n' "$rc" > "$run/logs/mc2-ccu-build.status"
tail -24 "$run/logs/build-mc2-ccu.log"
