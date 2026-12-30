set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
payload="$repo/build/package/asc-comm/payload"
isolated="$run/ccu-pair-headers"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
sed -i '/^#include "ccu\/ccu_host_launch\.h"/c\#include "../ccu_host_launch.h"' "$isolated/ccu/ccu_api/asc_ccu.h"
grep -n 'include.*ccu_host_launch.h' "$isolated/ccu/ccu_api/asc_ccu.h"
export LD_LIBRARY_PATH="$payload/lib64:${LD_LIBRARY_PATH:-}"
include_flags="-I$isolated -I$payload/asc/include/comm_api -I$payload/asc/impl/comm_api"
cmake -S "$repo/examples/ccu/ccu_direct/10_ccu_transfer" -B "$run/build-ccu-write-matching" -Dasccomm_DIR="$payload/lib64/cmake" -DSCENARIO_NUM=2 "-DCMAKE_ASC_FLAGS=$include_flags" "-DCMAKE_EXE_LINKER_FLAGS=-L$payload/lib64" >"$run/logs/build-ccu-p2p-aligned.log" 2>&1 &&
    cmake --build "$run/build-ccu-write-matching" --parallel 6 >>"$run/logs/build-ccu-p2p-aligned.log" 2>&1
rc=$?
echo "CCU_P2P_ALIGNED_RC=$rc"
tail -17 "$run/logs/build-ccu-p2p-aligned.log"
echo '--- recent four-card availability ---'
grep -E '^20[0-9]{2}-' "$run/native-four-rank/availability.txt" | tail -9
ls -1 "$run/native-four-rank/"
