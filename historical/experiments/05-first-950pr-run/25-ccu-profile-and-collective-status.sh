set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
if test -d "$run/ccu-smoke/profile"; then
  printf '%s\n' '--- profiler artifact types ---'
  find "$run/ccu-smoke/profile" -type f | head -20
  printf '%s\n' '--- analysis command ---'
  printf '%s\n' "python3 $repo/scripts/analyze_hccl_ccu_profiling.py $run/ccu-smoke/profile -p 2 -b 4K -e 4K -f 2 -w 5 -n 10 --api-launch-mode mc2_ccu_direct --output $run/ccu-smoke/analysis"
  timeout 60s python3 "$repo/scripts/analyze_hccl_ccu_profiling.py" "$run/ccu-smoke/profile" -p 2 -b 4K -e 4K -f 2 -w 5 -n 10 --api-launch-mode mc2_ccu_direct --output "$run/ccu-smoke/analysis" </dev/null
  echo "ANALYSIS_RC=$?"
fi
printf '%s\n' '--- collective status ---'
tail -18 "$run/hccl-two-rank-measured/stdout.log" 2>/dev/null || true
tail -5 "$run/logs/collective-execution-v2.tsv" 2>/dev/null || true
tail -4 "$run/logs/build-udma.log"
