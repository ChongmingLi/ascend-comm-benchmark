set -u
run=/tmp/fusion-bench-950pr.eVGO1n
case_dir="$run/hccl-two-rank-measured"
echo '--- correctness and profiler errors ---'
grep -nE 'check_result|success|fail|FATAL|ERROR|missing|4096 ' "$case_dir/stdout.log" | head -58
echo '--- retained diagnostic files ---'
find "$case_dir" -type f | grep -E 'stdout|analysis|\.csv$|\.log$' | head -44
echo '--- profiler root causes ---'
find "$case_dir" -type f \( -iname '*analysis*.log' -o -iname '*analyze*.log' \) -print0 | xargs -0 -r grep -nHE 'FATAL|ERROR|WARNING' | head -42
echo '--- local executables ---'
ls /home/benchmark/hccl_test/bin /home/benchmark/hccl_api_test/hccl_test/bin 2>/dev/null || true
grep -nE 'ccu_host_launch.h' "$run/ccu-pair-headers/ccu/ccu_api/asc_ccu.h"
