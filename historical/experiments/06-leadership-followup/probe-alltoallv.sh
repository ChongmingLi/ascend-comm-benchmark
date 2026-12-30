#!/usr/bin/env bash
# Diagnose the AllToAllV device failures seen in the four-rank bandwidth gap run.
# Runs single-point cases (AICPU AllToAllV, AICPU AllToAllV write, CCU AllToAllV)
# at a few sizes inside one four-card idle window.
set -uo pipefail
export LC_ALL=C
result_root=${1:-}
run=${PREVIOUS_RUN:-}
wait_seconds=${MAX_WAIT_SECONDS:-1800}
repo=${HCCL_API_TEST_REPO:-/home/benchmark/hccl_api_test}
mpi=${MPI_ROOT:-/usr/local/mpich}
aicpu_env=${AICPU_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
ccu_env=${CCU_CANN_ENV:-/opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh}
aicpu_vendor=${AICPU_CUSTOM_VENDOR:-$run/opp-aicpu/vendors/customize}
ccu_bin=${CCU_BIN_DIR:-$run/build-mc2-ccu/bin}
if [[ -z "$result_root" || "$result_root" != /* || -z "$run" ]]; then
    echo 'Usage: PREVIOUS_RUN=<run dir> probe-alltoallv.sh NEW_ABSOLUTE_RESULT_DIR' >&2
    exit 2
fi
mkdir -p "$run/logs" || exit 2
gate_log="$run/logs/probe-gate-$(date +%Y%m%dT%H%M%S).txt"
if [[ "${SKIP_AVAILABILITY_GATE:-0}" != "1" ]] && ! python3 - "$wait_seconds" "$gate_log" <<'PY'
import collections, datetime, subprocess, sys, time
deadline = time.time() + int(sys.argv[1])
recent = collections.deque(maxlen=3)
with open(sys.argv[2], "w", buffering=1) as log:
    while time.time() < deadline:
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
        log.write(f"{datetime.datetime.now().isoformat()} {usage}\n")
        if len(recent) == 3 and all(
            all(sample.get(device, 101) <= 5 for device in range(4)) for sample in recent
        ):
            sys.exit(0)
        time.sleep(1)
sys.exit(3)
PY
then
    echo 'No four-card idle window within the wait budget.'
    exit 3
fi
mkdir -- "$result_root" || exit 3
date -Is > "$result_root/started.txt"
npu-smi info -t topo > "$result_root/topology.txt" || exit 3
printf 'engine\top\tbytes\twarmup\titers\texit\tsuccess_rows\n' > "$result_root/cases.tsv"

run_case() (
    local engine=$1 op=$2 bytes=$3 warmup=$4 iters=$5
    local out="$result_root/$engine-$op-$bytes"
    mkdir -- "$out" && cd "$out" || return 4
    local binary
    local -a engine_flags cmd
    if [[ "$engine" == aicpu-ts ]]; then
        source "$aicpu_env" || return 4
        export ASCEND_CUSTOM_OPP_PATH="$aicpu_vendor"
        export CUSTOM_OP_DIR="$aicpu_vendor/op_api"
        export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
        binary="$repo/bin/${op}_test"
        engine_flags=(-a aicpu_ts -s mpi -t 0)
    else
        source "$ccu_env" || return 4
        unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR
        binary="$ccu_bin/mc2_${op}_test"
        engine_flags=(--block-dim 1 --gate 1 --device-timeout-ms 30000)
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
        -p 4 -b "$bytes" -e "$bytes" -f 2 -d fp16 -w "$warmup" -n "$iters" "${engine_flags[@]}")
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=15s 150s "${cmd[@]}" </dev/null > stdout.log 2>&1
    local native_rc=$?
    printf '%s\n' "$native_rc" > native-exit.txt
    npu-smi info > npu-after.txt
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$engine" "$op" "$bytes" "$warmup" "$iters" "$native_rc" \
        "$(grep -cE '\| success *$' stdout.log || true)" >> "$result_root/cases.tsv"
    (( native_rc == 0 ))
)

for spec in "aicpu-ts alltoallv 16" "aicpu-ts alltoallv 4K" "aicpu-ts alltoallv 1M" \
            "aicpu-ts alltoallv_write 4K" "ccu-direct alltoallv 16" "ccu-direct alltoallv 4K" \
            "ccu-direct alltoallv 1M"; do
    set -- $spec
    run_case "$1" "$2" "$3" 2 5 || true
done
date -Is > "$result_root/finished.txt"
cat "$result_root/cases.tsv"