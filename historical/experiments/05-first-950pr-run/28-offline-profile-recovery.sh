set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
target="$run/hccl-two-rank-measured/benchmark_20261228_191959"
echo '--- original export status ---'
sed -n '19,26p;47,54p' "$run/hccl-two-rank-measured/stdout.log"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
echo "OFFLINE_EXPORT_CANN=$ASCEND_HOME_PATH"
command -v msprof
for mode in hccl api; do
    profile=$(find "$target/initial/$mode" -type d -name 'PROF_*' | head -1)
    echo "EXPORT_INPUT=$profile"
    if test -n "$profile"; then
      ls -1 "$profile"
      msprof --export=on --output="$profile" > "$run/logs/recover-prof-$mode.log" 2>&1 </dev/null
      echo "EXPORT_RC=$?"
      tail -18 "$run/logs/recover-prof-$mode.log"
      find "$profile" -name 'msprof_*.json' | head -3
    fi
done
timeout 60s python3 "$repo/scripts/analyze_hccl_ccu_profiling.py" "$run/ccu-smoke/profile" -p 2 -b 4K -e 4K -f 2 -d fp16 -w 5 -n 10 --api-launch-mode mc2_ccu_direct --output "$run/ccu-smoke/analysis-dtype" > "$run/logs/ccu-smoke-analysis-dtype.log" 2>&1 </dev/null
rc=$?
echo "CCU_ANALYSIS_DTYPE_RC=$rc"
tail -17 "$run/logs/ccu-smoke-analysis-dtype.log"
