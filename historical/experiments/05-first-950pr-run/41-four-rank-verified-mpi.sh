set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
choose_devices() {
  local count=$1 log=$2
  python3 - "$count" "$log" <<'PY'
import datetime, collections, subprocess, sys, time
expected = tuple(range(int(sys.argv[1])))
recent = collections.deque(maxlen=3)
with open(sys.argv[2], "a", buffering=1) as log:
    for _ in range(150):
        out = subprocess.check_output(["npu-smi", "info"], text=True)
        usage = {}
        active = None
        for line in out.splitlines():
            row = [value.strip() for value in line.split("|")]
            if len(row) != 6:
                continue
            if row[1] in ("0", "1", "2", "3") and row[2] == "Ascend950PR":
                active = int(row[1]) if row[3] == "OK" else None
            elif active is not None and not row[1] and ":" in row[3]:
                tokens = row[4].split()
                if tokens and tokens[0].isdigit():
                    usage[active] = int(tokens[0])
                active = None
        recent.append(usage)
        log.write(f"{datetime.datetime.now().isoformat()} {usage}\n{out}\n")
        if len(recent) == 3 and all(all(sample.get(device, 101) <= 5 for device in expected) for sample in recent):
            print(",".join(map(str, expected)))
            sys.exit(0)
        time.sleep(1)
sys.exit(3)
PY
}
stage="$run/native-four-rank-verified"
mkdir "$stage" && cd "$stage" || exit 1
status="$stage/status.tsv"
echo 'Waiting for the first four-card gate and the sequential dual-card follow-up.'
for _ in $(seq 1 60); do
  if test -f "$run/native-four-rank/finished.txt"; then
    echo 'The first four-card scan already ran. Skipping the retry.'
    exit 0
  fi
  if grep -q '^four_rank_availability' "$run/native-four-rank/status.tsv" 2>/dev/null &&
     grep -Eq '^(shmem_native_udma|two_rank_availability)' "$run/targeted-p2p-followup/status.tsv" 2>/dev/null; then
    break
  fi
  sleep 7
done
if ! grep -q '^four_rank_availability' "$run/native-four-rank/status.tsv" 2>/dev/null ||
   ! grep -Eq '^(shmem_native_udma|two_rank_availability)' "$run/targeted-p2p-followup/status.tsv" 2>/dev/null; then
    printf 'retry_queue\t3\n' | tee "$status"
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
    export LD_LIBRARY_PATH="/usr/local/mpich/lib:${LD_LIBRARY_PATH:-}"
    ldd "$binary" > ldd.txt
    if ! grep -Eq 'libmpi[^ ]* => /usr/local/mpich/lib/' ldd.txt; then
      echo "MPI runtime does not resolve to /usr/local/mpich/lib"
      return 5
    fi
    npu-smi info > npu-before.txt
    cmd=(/usr/local/mpich/bin/mpirun -n 4 "$repo/scripts/run_mpi_rank_isolated.sh" "$dir" 4 1 -- "$binary" -p 4 -b 16 -e 256M -f 2 -d fp16 -w 10 -n 20 "${engine_flags[@]}")
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=12s 210s "${cmd[@]}" </dev/null >stdout.log 2>&1
    rc=$?
    npu-smi info > npu-after.txt
    printf '%s\n' "$rc" > status
    successes=$(grep -cE '\| success *$' stdout.log || true)
    printf 'NATIVE_4R %s %s exit=%s checked_rows=%s\n' "$mode" "$op" "$rc" "$successes"
    tail -6 stdout.log
    manifest_count=$(find rank_manifests -maxdepth 1 -name 'rank_*.env' -type f 2>/dev/null | wc -l)
    if ! test "$manifest_count" -eq 4; then echo "Unexpected rank manifests: $manifest_count"; return 6; fi
    if test "$mode" != hccl && ! grep -Eq 'ranks=4[[:space:]]' stdout.log; then echo "The native executable did not report ranks=4"; return 7; fi
    (( rc == 0 )) && test "$successes" -eq 25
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
