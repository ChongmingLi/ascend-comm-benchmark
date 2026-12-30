set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
payload="$repo/build/package/asc-comm/payload"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="$payload/lib64:${LD_LIBRARY_PATH:-}"
include_flags="-I$payload/asc/include/comm_api -I$payload/asc/impl/comm_api"
cmake -S "$repo/examples/ccu/ccu_direct/10_ccu_transfer" -B "$run/build-ccu-write-final" -Dasccomm_DIR="$payload/lib64/cmake" -DSCENARIO_NUM=2 "-DCMAKE_ASC_FLAGS=$include_flags" "-DCMAKE_EXE_LINKER_FLAGS=-L$payload/lib64" > "$run/logs/build-ccu-write-final.log" 2>&1 &&
    cmake --build "$run/build-ccu-write-final" --parallel 6 >> "$run/logs/build-ccu-write-final.log" 2>&1
rc=$?
echo "CCU_P2P_BUILD_RC=$rc"
printf '%s\n' "$rc" > "$run/logs/ccu-p2p-final.status"
tail -26 "$run/logs/build-ccu-write-final.log"
cat "$run/logs/smoke-v3-status.tsv"
for suffix in shmem-mte shmem-udma hccl-two-rank-measured hccl-four-rank-sweep; do
  if test -f "$run/logs/$suffix-availability.txt"; then echo "--- $suffix"; grep -E '^20[0-9]{2}-' "$run/logs/$suffix-availability.txt" | tail -3; fi
done
