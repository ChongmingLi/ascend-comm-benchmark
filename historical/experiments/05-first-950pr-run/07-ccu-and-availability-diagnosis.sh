set -u
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
sdk=/opt/ascend-sdks/cann93/ascend-toolkit
source "$sdk/set_env.sh"
echo "CANN=$ASCEND_HOME_PATH"
ls -1 "$ASCEND_HOME_PATH/lib64/"{libhccl*,libmc2_client*,libhcomm*} 2>/dev/null
find /data/shared/cann /usr/local/Ascend -maxdepth 6 -type f \( -name 'asccomm-config.cmake' -o -name 'topo.json' -o -name 'libasccomm_ccu*.so' \) 2>/dev/null | head -30
cd "$run/asc-comm" || exit 1
bash build.sh --help 2>&1 | head -85
find "$run" -maxdepth 3 -name status -print
tail -3 "$run/logs/build-status.txt"
grep -E '^20[0-9]{2}-' "$run/logs/ubmem-availability.txt" | tail -12
