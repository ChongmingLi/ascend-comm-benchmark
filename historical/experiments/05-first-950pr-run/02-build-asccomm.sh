set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
export LC_ALL=C
for flavor in 9.2.1 cann93; do
  sdk="/opt/ascend-sdks/$flavor/ascend-toolkit"
  (
    source "$sdk/set_env.sh"
    echo "SDK_ROOT=$ASCEND_HOME_PATH"
    cmake -S "$repo/examples/aicore/asccomm/11_asccomm_ubmem_perf" -B "$run/build-ubmem-$flavor" -DCMAKE_ASC_ARCHITECTURES=dav-3510 &&
      cmake --build "$run/build-ubmem-$flavor" --parallel 6
  ) >"$run/logs/build-ubmem-$flavor.log" 2>&1
  rc=$?
  printf 'ubmem %s %s\n' "$flavor" "$rc" | tee -a "$run/logs/build-status.txt"
  tail -24 "$run/logs/build-ubmem-$flavor.log"
  if test "$rc" -eq 0; then break; fi
done
