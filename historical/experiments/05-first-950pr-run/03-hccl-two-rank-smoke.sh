set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/mpich/bin:$PATH
mkdir "$run/hccl-smoke"
cd "$run/hccl-smoke" || exit
echo "SDK_ROOT=$ASCEND_HOME_PATH"
find /mnt/hccl -maxdepth 2 -type f -name 'topo*.json' -print 2>/dev/null || true
ls "$repo/bin"
echo "CANN libraries in two-rank executable:"
ldd "$repo/bin/all_gather_test" | grep -Ei 'ascend|hcom|hccl|not found' || true
timeout 45s bash "$repo/run_benchmark_aicpu.sh" --mode all --skip-build --check --ops allgather -d fp16 -n 2 -p 2 -b 4K -e 4K -f 2 --sync mpi --mpich-dir /usr/local/mpich --dry-run >"$run/logs/hccl-smoke-dry.txt" 2>&1
rc=$?
echo "dry_run_rc=$rc"
tail -35 "$run/logs/hccl-smoke-dry.txt"
if (( rc != 0 )); then exit "$rc"; fi
choose_pair() {
  python3 - "$run/logs/hccl-smoke-availability.txt" <<'PY'
import datetime, itertools, re, subprocess, sys, time
pref = [(2, 3), (0, 1), (1, 3), (0, 3), (1, 2), (0, 2)]
with open(sys.argv[1], "a", buffering=1) as log:
    for _ in range(24):
        samples = []
        for index in range(3):
            out = subprocess.check_output(["npu-smi", "info"], text=True)
            usage = {}
            active = None
            for line in out.splitlines():
                info = re.match(r"\|\s*([0-3])\s*\|\s*Ascend950PR\s*\|\s*OK\s*\|", line)
                if info:
                    active = int(info.group(1))
                    continue
                usage_line = re.match(r"\|\s*\|\s*[A-Fa-f0-9:.]+\s*\|\s*(\d+)\s*\|", line)
                if active is not None and usage_line:
                    usage[active] = int(usage_line.group(1))
                    active = None
            samples.append(usage)
            log.write(f"{datetime.datetime.now().isoformat()} {usage}\n{out}\n")
            if index != 2:
                time.sleep(1)
        for pair in pref:
            if all(all(sample.get(device, 101) <= 5 for device in pair) for sample in samples):
                print(",".join(map(str, pair)))
                sys.exit(0)
        time.sleep(8)
sys.exit(3)
PY
}
devices=$(choose_pair)
rc=$?
echo "PAIR_CHECK_RC=$rc"
if (( rc != 0 )); then exit "$rc"; fi
export ASCEND_RT_VISIBLE_DEVICES="$devices"
printf '%s\n' "$devices" > "$run/active-pair.txt"
date -Is
echo "SMOKE_DEVICES=$devices"
npu-smi info > "$run/logs/hccl-smoke-before.txt"
set -x
timeout --kill-after=15s 240s bash "$repo/run_benchmark_aicpu.sh" --mode all --skip-build --check --ops allgather -d fp16 -n 2 -p 2 -b 4K -e 4K -f 2 --sync mpi --mpich-dir /usr/local/mpich
rc=$?
set +x
echo "smoke_rc=$rc" | tee "$run/logs/hccl-smoke-status.txt"
npu-smi info > "$run/logs/hccl-smoke-after.txt"
exit "$rc"
