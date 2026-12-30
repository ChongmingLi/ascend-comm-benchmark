#!/usr/bin/env bash
# Run the missing four-rank FP16 native cases using the backends from the first run.
set -uo pipefail

mode=${1:-}
if [[ "$mode" == --plan ]]; then
    printf '%s\n' \
        'bandwidth: 2 engines x 2 ops, 16 B..256 MiB, factor 2, warmup 10, samples 20' \
        'first: 2 engines x 2 ops x 2 sizes x 2 states x FIRST_REPEATS (default 5)' \
        'first state: new MPI job at fixed size, warmup 0, samples 1' \
        'hot state: new MPI job at the same size, warmup 10, samples 20' \
        'physical devices: 0,1,2,3; dtype: fp16; profiling disabled'
    exit 0
fi
if [[ "$mode" != bandwidth && "$mode" != first ]] || [[ "${2:-}" != /* ]]; then
    echo 'Usage: run-gap-bench.sh --plan | {bandwidth|first} NEW_ABSOLUTE_RESULT_DIR' >&2
    exit 2
fi

result_root=$2
previous_run=${PREVIOUS_RUN:-/tmp/fusion-bench-950pr.eVGO1n}
repo=${HCCL_API_TEST_REPO:-/home/benchmark/hccl_api_test}
mpi=${MPI_ROOT:-/usr/local/mpich}
aicpu_env=${AICPU_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
ccu_env=${CCU_CANN_ENV:-/opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh}
aicpu_vendor=${AICPU_CUSTOM_VENDOR:-$previous_run/opp-aicpu/vendors/customize}
ccu_bin=${CCU_BIN_DIR:-$previous_run/build-mc2-ccu/bin}
repeats=${FIRST_REPEATS:-5}

if ! [[ "$repeats" =~ ^[1-9][0-9]*$ ]]; then
    echo 'FIRST_REPEATS must be a positive integer.' >&2
    exit 2
fi
if ! [[ -x "$mpi/bin/mpirun" && -x "$repo/scripts/run_mpi_rank_isolated.sh" &&
        -r "$aicpu_env" && -r "$ccu_env" &&
        -r "$aicpu_vendor/hccl_api_test_package.info" && -d "$ccu_bin" ]]; then
    echo 'Prepared MPI, CANN, AICPU vendor or CCU binaries are missing. Check the input paths.' >&2
    exit 3
fi
mkdir -- "$result_root" || exit 3
git -C "$repo" rev-parse HEAD > "$result_root/hccl-api-test.commit" || exit 3
date -Is > "$result_root/started.txt"
npu-smi info -t topo > "$result_root/topology.txt" || exit 3
printf 'engine\top\tmode\tbytes_begin\tbytes_end\trun\texit\n' > "$result_root/cases.tsv"

if [[ "${SKIP_AVAILABILITY_GATE:-0}" != "1" ]] && ! python3 - "$result_root/availability.txt" <<'PY'
import collections
import datetime
import subprocess
import sys
import time

recent = collections.deque(maxlen=3)
with open(sys.argv[1], "w", buffering=1) as log:
    for _ in range(90):
        snapshot = subprocess.check_output(["npu-smi", "info"], text=True)
        usage = {}
        active = None
        for line in snapshot.splitlines():
            row = [field.strip() for field in line.split("|")]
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
        log.write(f"{datetime.datetime.now().isoformat()} {usage}\n{snapshot}\n")
        if len(recent) == 3 and all(
            all(snapshot.get(device, 101) <= 5 for device in range(4))
            for snapshot in recent
        ):
            sys.exit(0)
        time.sleep(1)
sys.exit(3)
PY
then
    echo 'Four-card availability window was not obtained.' | tee "$result_root/status.txt"
    exit 3
fi

run_case() (
    local engine=$1 op=$2 phase=$3 begin=$4 end=$5 warmup=$6 iters=$7 rep=$8
    local out="$result_root/$engine-$op-$phase-$begin-r$rep"
    mkdir -- "$out" && cd "$out" || return 4
    local binary_name
    case "$op" in
        allgather) binary_name=all_gather_test ;;
        allreduce) binary_name=all_reduce_test ;;
        *) binary_name="${op}_test" ;;
    esac
    local binary
    local -a engine_flags cmd
    if [[ "$engine" == aicpu-ts ]]; then
        source "$aicpu_env" || return 4
        export ASCEND_CUSTOM_OPP_PATH="$aicpu_vendor"
        export CUSTOM_OP_DIR="$aicpu_vendor/op_api"
        export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
        binary="$repo/bin/$binary_name"
        engine_flags=(-a aicpu_ts -s mpi -t 0)
    else
        source "$ccu_env" || return 4
        unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR
        binary="$ccu_bin/mc2_$binary_name"
        engine_flags=(--block-dim 1 --gate 1 --device-timeout-ms 60000)
    fi
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    export HCCL_TEST_PROFILING=0
    export PATH="$mpi/bin:$PATH"
    export LD_LIBRARY_PATH="$mpi/lib:${LD_LIBRARY_PATH:-}"
    printf '%s\n' "$ASCEND_HOME_PATH" > sdk-root.txt
    npu-smi info > npu-before.txt
    [[ -x "$binary" ]] || return 4
    sha256sum "$binary" > binary.sha256
    ldd "$binary" > ldd.txt
    if ! grep -F "$mpi/lib/libmpi" ldd.txt || grep -q 'not found' ldd.txt; then
        echo 'Unexpected MPI runtime or missing shared library.' >&2
        return 5
    fi
    cmd=("$mpi/bin/mpirun" -n 4 "$repo/scripts/run_mpi_rank_isolated.sh" "$out" 4 0 -- "$binary"
        -p 4 -b "$begin" -e "$end" -f 2 -d fp16 -w "$warmup" -n "$iters" "${engine_flags[@]}")
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=15s 210s "${cmd[@]}" </dev/null > stdout.log 2>&1
    local native_rc=$?
    printf '%s\n' "$native_rc" > native-exit.txt
    npu-smi info > npu-after.txt
    (( native_rc == 0 )) || return "$native_rc"

    local expected=1
    [[ "$phase" == bandwidth ]] && expected=25
    for rank in 0 1 2 3; do
        grep -Fxq "global_rank=$rank" "rank_manifests/rank_$rank.env" || return 6
    done
    grep -Eq 'ranks=4[[:space:]]' stdout.log || return 6
    [[ $(grep -cE '\| success *$' stdout.log) == "$expected" ]] || return 7
)

failures=0
case_and_record() {
    local rc=0
    run_case "$@" || rc=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$8" "$rc" |
        tee -a "$result_root/cases.tsv"
    (( rc == 0 )) || (( failures += 1 ))
}

if [[ "$mode" == bandwidth ]]; then
    for op in ${GAP_OPS:-alltoall alltoallv}; do
        for engine in aicpu-ts ccu-direct; do
            case_and_record "$engine" "$op" bandwidth 16 256M 10 20 1
        done
    done
else
    for ((rep = 1; rep <= repeats; ++rep)); do
        for op in all_gather all_reduce; do
            for bytes in 4K 1M; do
                for phase in first hot; do
                    warmup=0; iters=1
                    if [[ "$phase" == hot ]]; then warmup=10; iters=20; fi
                    case_and_record aicpu-ts "$op" "$phase" "$bytes" "$bytes" "$warmup" "$iters" "$rep"
                    case_and_record ccu-direct "$op" "$phase" "$bytes" "$bytes" "$warmup" "$iters" "$rep"
                done
            done
        done
    done
fi
date -Is > "$result_root/finished.txt"
printf 'failed_cases=%s\n' "$failures" | tee "$result_root/status.txt"
(( failures == 0 ))

