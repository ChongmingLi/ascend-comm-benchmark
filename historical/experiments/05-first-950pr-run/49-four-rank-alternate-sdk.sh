set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
existing="$run/native-four-rank-verified"
repo=/home/benchmark/hccl_api_test
stage="$run/hccl-cann93-followup"
mkdir "$stage" && cd "$stage" || exit 1
echo 'Waiting for the current four-rank cases to release the devices.'
for _ in $(seq 1 90); do
  if test -f "$existing/finished.txt" ||
      grep -Eq '^(four_rank_availability|retry_queue|two_rank_correctness|p2p_queue)' "$existing/status.tsv" 2>/dev/null; then break; fi
  sleep 5
done
if ! test -f "$existing/finished.txt" &&
   ! grep -Eq '^(four_rank_availability|retry_queue|two_rank_correctness|p2p_queue)' "$existing/status.tsv" 2>/dev/null; then
    printf 'existing_scan_pending\t3\n' > status.tsv
    exit 3
fi
if test "$(grep -cE '^hccl-(allgather|allreduce)[[:space:]]+0$' "$existing/status.tsv")" -eq 2; then
    printf 'original_baseline_pass\t0\n' > status.tsv
    exit 0
fi
source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
export PATH="/usr/local/mpich/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/mpich/lib:${LD_LIBRARY_PATH:-}"
export HCCL_TEST_PROFILING=0 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
printf '%s\n' "$ASCEND_HOME_PATH" > sdk-root.txt
python3 - <<'PY'
import collections, datetime, subprocess, sys, time
recent=collections.deque(maxlen=3)
with open("availability.txt", "a", buffering=1) as log:
    for _ in range(75):
        snapshot=subprocess.check_output(["npu-smi","info"],text=True)
        stats={}
        card=None
        for line in snapshot.splitlines():
            fields=[value.strip() for value in line.split("|")]
            if len(fields)!=6:
                continue
            if fields[1] in ("0","1","2","3") and fields[2]=="Ascend950PR":
                card=int(fields[1]) if fields[3]=="OK" else None
            elif card is not None and not fields[1] and ":" in fields[3]:
                value=fields[4].split()
                if value and value[0].isdigit():
                    stats[card]=int(value[0])
                card=None
        recent.append(stats)
        log.write(f"{datetime.datetime.now().isoformat()} {stats}\n{snapshot}\n")
        if len(recent)==3 and all(all(values.get(card,101)<=5 for card in range(4)) for values in recent):
            sys.exit(0)
        time.sleep(1)
sys.exit(3)
PY
availability=$?
if (( availability != 0 )); then printf 'availability\t%s\n' "$availability" > status.tsv; exit "$availability"; fi
run_op() (
    op=$1 begin=$2 end=$3 dir="$stage/$4" seconds=$5
    mkdir "$dir" && cd "$dir" || return 1
    case "$op" in allgather) executable=all_gather_test;; allreduce) executable=all_reduce_test;; esac
    bin="$run/hccl-test-cann93/bin/$executable"
    cmd=(/usr/local/mpich/bin/mpirun -n 4 "$repo/scripts/run_mpi_rank_isolated.sh" "$dir" 4 1 -- "$bin" -p 4 -b "$begin" -e "$end" -f 2 -d fp16 -a aicpu_ts -w 10 -n 20)
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    ldd "$bin" > ldd.txt
    npu-smi info > npu-before.txt
    timeout --kill-after=12s "$seconds" "${cmd[@]}" </dev/null > stdout.log 2>&1
    code=$?
    printf '%s\n' "$code" > status
    npu-smi info > npu-after.txt
    echo "$op $begin..$end rc=$code"
    tail -10 stdout.log
    test "$code" -eq 0 && grep -Eq '\| success *$' stdout.log &&
      test "$(find rank_manifests -maxdepth 1 -name 'rank_*.env' -type f | wc -l)" -eq 4
)
for op in allgather allreduce; do
    run_op "$op" 4K 4K "smoke-$op" 100s
    rc=$?
    printf 'smoke-%s\t%s\n' "$op" "$rc" | tee -a status.tsv
    if (( rc == 0 )); then
        run_op "$op" 16 256M "hccl-$op" 210s
        printf 'scan-%s\t%s\n' "$op" "$?" | tee -a status.tsv
    fi
done
