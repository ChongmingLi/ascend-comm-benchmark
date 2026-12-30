set -u
export LC_ALL=C
export PATH=/usr/local/mpich/bin:$PATH
run=$(mktemp -d /tmp/fusion-bench-950pr.XXXXXX)
echo "RUN_ROOT=$run"
mkdir "$run/logs"
cd /home/benchmark/shmem/examples/benchmark || exit
sdk=/opt/ascend-sdks/9.2.1/ascend-toolkit
source "$sdk/set_env.sh"
echo "SDK_ROOT=$ASCEND_HOME_PATH"
command -v bisheng || true
sha256sum "$sdk/latest/lib64/libhcomm.so"
for backend in mte udma; do
  log="$run/logs/build-$backend.log"
  printf 'bash build.sh --soc-type Ascend950 --case p2p --engine %s --build-dir %s/build-%s\n' "$backend" "$run" "$backend"
  bash build.sh --soc-type Ascend950 --case p2p --engine "$backend" --build-dir "$run/build-$backend" >"$log" 2>&1
  rc=$?
  printf '%s %s\n' "$backend" "$rc" | tee -a "$run/logs/build-status.txt"
  tail -18 "$log"
done
