set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
payload="$repo/build/package/asc-comm/payload"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
isolated="$run/ccu-pair-headers"
mkdir "$isolated"
cp -a "$payload/asc/include/comm_api/ccu" "$isolated/"
echo '--- Prefer paired host-launch header from the same asc-comm payload. ---'
sed -i 's|#include <ccu/ccu_host_launch.h>|#include "../ccu_host_launch.h"|' "$isolated/ccu/ccu_api/asc_ccu.h"
export LD_LIBRARY_PATH="$payload/lib64:${LD_LIBRARY_PATH:-}"
include_flags="-I$isolated -I$payload/asc/include/comm_api -I$payload/asc/impl/comm_api"
cmake -S "$repo/examples/ccu/ccu_direct/10_ccu_transfer" -B "$run/build-ccu-write-matching" -Dasccomm_DIR="$payload/lib64/cmake" -DSCENARIO_NUM=2 "-DCMAKE_ASC_FLAGS=$include_flags" "-DCMAKE_EXE_LINKER_FLAGS=-L$payload/lib64" > "$run/logs/build-ccu-write-matching.log" 2>&1 &&
    cmake --build "$run/build-ccu-write-matching" --parallel 6 >> "$run/logs/build-ccu-write-matching.log" 2>&1
rc=$?
echo "CCU_P2P_BUILD_MATCHING_RC=$rc"
printf '%s\n' "$rc" > "$run/logs/ccu-p2p-matching.status"
tail -24 "$run/logs/build-ccu-write-matching.log"
echo '--- Actual HCCL queue ---'
if test -f "$run/logs/hccl-two-rank-measured-availability.txt"; then
  grep -E '^20[0-9]{2}-' "$run/logs/hccl-two-rank-measured-availability.txt" | tail -4
fi
if test -f "$run/hccl-two-rank-measured/stdout.log"; then tail -16 "$run/hccl-two-rank-measured/stdout.log"; fi
if test -f "$run/logs/collective-execution-v2.tsv"; then cat "$run/logs/collective-execution-v2.tsv"; fi
