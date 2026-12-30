set -u
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
cd "$repo" || exit 1
echo "SDK=$ASCEND_HOME_PATH"
timeout --kill-after=10s 480s bash build.sh --pkg --build_host_only > "$run/logs/build-asccomm-host-only.log" 2>&1
rc=$?
echo "ASCCOMM_HOST_ONLY_BUILD_RC=$rc"
printf '%s\n' "$rc" > "$run/logs/asccomm-host-only.status"
tail -35 "$run/logs/build-asccomm-host-only.log"
if (( rc != 0 )); then exit "$rc"; fi
find build_out -maxdepth 4 -type f \( -name '*.run' -o -name 'libasccomm_ccu*.so' \) -print
