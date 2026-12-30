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
    for attempt in range(14):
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
write_status() { printf '%s\t%s\n' "$1" "$2" | tee -a "$run/logs/smoke-v3-status.tsv"; }
run_ubmem() (
    source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
    bin="$run/build-ubmem-cann93/ubmem_perf"
    dev=$(choose_devices 2 "$run/logs/ubmem-v3-availability.txt") || return $?
    export ASCEND_RT_VISIBLE_DEVICES="$dev"
    printf '%s\n' "$dev" > "$run/logs/ubmem-v3-devices.txt"
    echo "UBMEM_CARD_PAIR=$dev"
    for exp in 6 12 20; do
      case_dir="$run/ubmem-v3-s$((1<<exp))"
      mkdir "$case_dir" && cd "$case_dir" || return 1
      addr=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
      npu-smi info > npu-before.txt
      printf '%q ' "$bin" "tcp://127.0.0.1:$addr" -t write,read --block_dim 1 --exponent "$exp" --metric lat,bw --rounds 10 > command.txt
      printf '\n' >> command.txt
      timeout --kill-after=12s 90s "$bin" "tcp://127.0.0.1:$addr" -t write,read --block_dim 1 --exponent "$exp" --metric lat,bw --rounds 10 > stdout.log 2>&1
      rc=$?
      printf '%s\n' "$rc" > status
      npu-smi info > npu-after.txt
      tail -12 stdout.log
      write_status "ubmem-$exp" "$rc"
      if (( rc != 0 )) || ! grep -Eq 'RESULT.*PASS' stdout.log; then return 2; fi
    done
)
run_hccl() (
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export PATH=/usr/local/mpich/bin:$PATH
    export ASCEND_CUSTOM_OPP_PATH="$run/opp-aicpu/vendors/customize"
    export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
    export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
    mkdir "$run/hccl-smoke-v3"
    cd "$run/hccl-smoke-v3" || return 1
    dev=$(choose_devices 2 "$run/logs/hccl-smoke-v3-availability.txt") || return $?
    export ASCEND_RT_VISIBLE_DEVICES="$dev"
    printf '%s\n' "$dev" > "$run/logs/hccl-smoke-v3-devices.txt"
    echo "HCCL_CARD_PAIR=$dev"
    npu-smi info > npu-before.txt
    cmd=(bash "$repo/run_benchmark_aicpu.sh" --mode all --skip-build --check --ops allgather,allreduce -d fp16 -n 2 -p 2 -b 4K -e 4K -f 2 --sync mpi --mpich-dir /usr/local/mpich)
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=15s 240s "${cmd[@]}" > stdout.log 2>&1
    rc=$?
    printf '%s\n' "$rc" > status
    npu-smi info > npu-after.txt
    tail -38 stdout.log
    return "$rc"
)
run_shmem() (
    source /opt/ascend-sdks/9.2.1/ascend-toolkit/set_env.sh
    unset ASCEND_RT_VISIBLE_DEVICES
    command -v ss || return 5
    backend=$1
    bin="$run/build-$backend/bin/shmem_benchmark"
    test -x "$bin" || return 4
    export LD_LIBRARY_PATH="$run/build-$backend/lib:${LD_LIBRARY_PATH:-}"
    dev=$(choose_devices 2 "$run/logs/shmem-$backend-availability.txt") || return $?
    IFS=, read -r d0 d1 <<< "$dev"
    echo "SHMEM_${backend}_DEVICE_PAIR=$dev"
    printf '%s\n' "$dev" > "$run/logs/shmem-$backend-devices.txt"
    for bytes in 64 4096; do
      case_dir="$run/shmem-$backend-s$bytes"
      cmd=(bash /home/benchmark/shmem/examples/benchmark/tests/suite/smoke_p2p_native.sh "$bin" "$d0" "$d1" "$case_dir" --backend "$backend" --size "$bytes")
      printf '%q ' "${cmd[@]}" > "$run/logs/shmem-$backend-s$bytes.cmd"
      printf '\n' >> "$run/logs/shmem-$backend-s$bytes.cmd"
      npu-smi info > "$run/logs/shmem-$backend-s$bytes-before.txt"
      timeout --kill-after=10s 190s "${cmd[@]}" > "$run/logs/shmem-$backend-s$bytes.out" 2>&1
      rc=$?
      npu-smi info > "$run/logs/shmem-$backend-s$bytes-after.txt"
      tail -12 "$run/logs/shmem-$backend-s$bytes.out"
      write_status "shmem-$backend-$bytes" "$rc"
      if (( rc != 0 )); then return "$rc"; fi
    done
)
run_ccu() (
    source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
    export PATH=/usr/local/mpich/bin:$PATH
    bin="$run/build-mc2-ccu/bin/mc2_all_reduce_test"
    test -x "$bin" || return 4
    cmd_dir="$run/ccu-smoke"
    mkdir "$cmd_dir" && cd "$cmd_dir" || return 1
    dev=$(choose_devices 2 "$run/logs/ccu-smoke-availability.txt") || return $?
    export ASCEND_RT_VISIBLE_DEVICES="$dev"
    export HCCL_TEST_PROFILING=1 HCCL_TEST_PROFILING_PATH="$cmd_dir/profile"
    echo "MC2_CCU_CARD_PAIR=$dev"
    printf '%s\n' "$dev" > "$run/logs/ccu-smoke-devices.txt"
    ldd "$bin" > ldd.txt
    npu-smi info > npu-before.txt
    cmd=(/usr/local/mpich/bin/mpirun -n 2 "$bin" -p 2 -b 4K -e 4K -f 2 -d fp16 -o sum -w 5 -n 10 --block-dim 1 --gate 1 --device-timeout-ms 30000)
    printf '%q ' "${cmd[@]}" > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=12s 90s "${cmd[@]}" >stdout.log 2>&1
    rc=$?
    npu-smi info > npu-after.txt
    printf '%s\n' "$rc" > status
    tail -24 stdout.log
    return "$rc"
)

run_hccl; write_status hccl-aicpu-2 "$?"
run_ubmem; write_status ubmem-overall "$?"
run_ccu; write_status mc2-ccu-2 "$?"
run_shmem mte; write_status shmem-mte-overall "$?"
run_shmem udma; write_status shmem-udma-overall "$?"
