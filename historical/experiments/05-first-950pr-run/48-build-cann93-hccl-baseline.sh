set -u
run=/tmp/fusion-bench-950pr.eVGO1n
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
src="$ASCEND_HOME_PATH/tools/hccl_test"
dest="$run/hccl-test-cann93"
mkdir "$dest" || exit
cp -a "$src/." "$dest/"
echo "Building installed SDK test sources into $dest with $ASCEND_HOME_PATH"
export PATH="/usr/local/mpich/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/mpich/lib:${LD_LIBRARY_PATH:-}"
make -C "$dest" -j 6 MPI_HOME=/usr/local/mpich ASCEND_DIR="$ASCEND_HOME_PATH" > "$run/logs/hccl-93-build.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$run/logs/hccl-93-build.status"
tail -16 "$run/logs/hccl-93-build.log"
if test -x "$dest/bin/all_gather_test"; then
  ldd "$dest/bin/all_gather_test" | grep -E 'libmpi|libhccl|not found'
fi
exit "$rc"
