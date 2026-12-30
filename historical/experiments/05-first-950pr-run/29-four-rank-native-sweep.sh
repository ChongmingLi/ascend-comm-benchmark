set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
choose_devices() {
  local count=$1 log=$2
  python3 - "$count" "$log" <<'PY'
import datetime, re, subprocess, sys, time
required = int(sys.argv[1])
pairs = [(2, 3), (0, 1), (1, 3), (0, 3), (1, 2), (0, 2)]
choices = pairs if required == 2 else [(0, 1, 2, 3)]
with open(sys.argv[2], "a", buffering=1) as log:
    for attempt in range(45 if required == 4 else 14):
        samples = []
        for index in range(3):
            out = subprocess.check_output(["npu-smi", "info"], text=True)
            usage = {}
            active = None
            for line in out.splitlines():
                fields = [value.strip() for value in line.split("|")]
                if len(fields) != 6:
                    continue
                if fields[1] in ("0", "1", "2", "3") and fields[2] == "Ascend950PR":
                    active = int(fields[1]) if fields[3] == "OK" else None
                elif active is not None and not fields[1] and ":" in fields[3]:
                    tokens = fields[4].split()
                    if tokens and tokens[0].isdigit():
                        usage[active] = int(tokens[0])
                    active = None
            samples.append(usage)
            log.write(f"{datetime.datetime.now().isoformat()} {usage}\n{out}\n")
            if index != 2:
                time.sleep(1)
        for devices in choices:
            if all(all(sample.get(device, 101) <= 5 for device in devices) for sample in samples):
                print(",".join(map(str, devices)))
                sys.exit(0)
        time.sleep(8)
sys.exit(3)
PY
}
stage="$run/native-four-rank"
mkdir "$stage" && cd "$stage" || exit 1
status="$stage/status.tsv"
echo 'Waiting for the P2P smoke queue to release devices before the four-rank scan.'
for _ in $(seq 1 60); do
  if grep -Eq '^(done|availability)' "$run/logs/p2p-final-status.tsv" 2>/dev/null; then break; fi
  sleep 7
done
if ! grep -Eq '^(done|availability)' "$run/logs/p2p-final-status.tsv" 2>/dev/null; then
    printf 'p2p_queue\t3\n' | tee "$status"
    exit 3
fi
if ! test "$(grep -cE '^4096 +\|.*\| success$' "$run/hccl-two-rank-measured/stdout.log")" -eq 4; then
    printf 'two_rank_correctness\t4\n' | tee "$status"
    exit 4
fi
echo 'Four two-rank correctness receipts verified. Waiting for 0,1,2,3 to be available.'
if ! dev=$(choose_devices 4 "$stage/availability.txt"); then
    printf 'four_rank_availability\t3\n' | tee "$status"
    exit 3
fi
echo "FOUR_RANK_PHYSICAL_DEVICES=$dev"
printf '%s\n' "$dev" > devices.txt
export ASCEND_RT_VISIBLE_DEVICES="$dev" HCCL_TEST_PROFILING=0
date -Is > started.txt
npu-smi info > npu-before.txt
run_one() (
    mode=$1
    op=$2
    file=$3
    dir="$stage/$mode-$op"
    mkdir "$dir" && cd "$dir" || return 1
    if test "$mode" = mc2-ccu-direct; then
      source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
      binary="$run/build-mc2-ccu/bin/mc2_$file"
      engine_flags=(--block-dim 1 --gate 1 --device-timeout-ms 60000)
      sdk="$ASCEND_HOME_PATH"
    else
      source /usr/local/Ascend/ascend-toolkit/set_env.sh
      sdk="$ASCEND_HOME_PATH"
      if test "$mode" = hccl; then
        binary="$sdk/tools/hccl_test/bin/$file"
        engine_flags=(-a aicpu_ts)
      else
        export ASCEND_CUSTOM_OPP_PATH="$run/opp-aicpu/vendors/customize"
        export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
        export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
        binary="$repo/bin/$file"
        engine_flags=(-a aicpu_ts -s mpi -t 0)
      fi
    fi
    test -x "$binary" || return 4
    printf '%s\n' "$sdk" > sdk-root.txt
    export PATH=/usr/local/mpich/bin:$PATH
    ldd "$binary" > ldd.txt
    npu-smi info > npu-before.txt
    cmd=(/usr/local/mpich/bin/mpirun -n 4 "$binary" -p 4 -b 16 -e 256M -f 2 -d fp16 -w 10 -n 20 "${engine_flags[@]}")
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=12s 210s "${cmd[@]}" </dev/null >stdout.log 2>&1
    rc=$?
    npu-smi info > npu-after.txt
    printf '%s\n' "$rc" > status
    successes=$(grep -cE '\| success *$' stdout.log || true)
    printf 'NATIVE_4R %s %s exit=%s checked_rows=%s\n' "$mode" "$op" "$rc" "$successes"
    tail -6 stdout.log
    (( rc == 0 )) && test "$successes" -ge 25
)
for op in allgather allreduce; do
  if test "$op" = allgather; then file=all_gather_test; else file=all_reduce_test; fi
  for mode in hccl aicpu-ts mc2-ccu-direct; do
    run_one "$mode" "$op" "$file"
    printf '%s\t%s\n' "$mode-$op" "$?" | tee -a "$status"
  done
done
npu-smi info > npu-after.txt
date -Is > finished.txt
