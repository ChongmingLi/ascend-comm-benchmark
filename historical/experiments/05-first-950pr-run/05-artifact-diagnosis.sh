set -u
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
source /usr/local/Ascend/ascend-toolkit/set_env.sh
printf 'CANN %s\n' "$ASCEND_HOME_PATH"
find "$repo/custom_op_aicpu" -maxdepth 4 -type f -name 'custom_opp*.run' -print -exec stat -c '%s %y %n' {} \;
ls -la "$repo/custom_op_aicpu/build_out" 2>/dev/null || true
sed -n '1370,1415p;1430,1468p' "$repo/run_benchmark_aicpu.sh"
printf '\n--- Build progress ---\n'
for f in "$run/logs/build-mte.log" "$run/logs/build-udma.log" "$run/logs/ubmem-status.txt"; do
  if test -f "$f"; then echo "----- $f"; tail -8 "$f"; fi
done
du -sh "$run/build-"* 2>/dev/null || true
