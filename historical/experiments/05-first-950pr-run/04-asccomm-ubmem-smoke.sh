set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
choose_devices() {
  local count=$1 log=$2
  python3 - "$count" "$log" <<'PY'
import datetime, re, subprocess, sys, time
required = int(sys.argv[1])
pairs = [(2, 3), (0, 1), (1, 3), (0, 3), (1, 2), (0, 2)]
choices = pairs if required == 2 else [(0, 1, 2, 3)]
with open(sys.argv[2], "a", buffering=1) as log:
    for attempt in range(35):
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
        for devices in choices:
            if all(all(sample.get(device, 101) <= 5 for device in devices) for sample in samples):
                print(",".join(map(str, devices)))
                sys.exit(0)
        time.sleep(8)
sys.exit(3)
PY
}
(
  source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
  bin="$run/build-ubmem-cann93/ubmem_perf"
  ldd "$bin" > "$run/logs/ubmem-ldd.txt"
  devices=$(choose_devices 2 "$run/logs/ubmem-availability.txt") || exit $?
  export ASCEND_RT_VISIBLE_DEVICES="$devices"
  echo "UBMEM_PHYSICAL_DEVICES=$devices $ASCEND_HOME_PATH"
  printf '%s\n' "$devices" > "$run/logs/ubmem-devices.txt"
  for exp in 6 12 20; do
    case_dir="$run/ubmem-s$((1<<exp))"
    mkdir "$case_dir" && cd "$case_dir" || exit 1
    addr=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    npu-smi info > npu-before.txt
    printf '%q ' "$bin" "tcp://127.0.0.1:$addr" -t write,read --block_dim 1 --exponent "$exp" --metric lat,bw --rounds 10 > command.txt
    printf '\n' >> command.txt
    timeout --kill-after=12s 90s "$bin" "tcp://127.0.0.1:$addr" -t write,read --block_dim 1 --exponent "$exp" --metric lat,bw --rounds 10 > stdout.log 2>&1
    rc=$?
    npu-smi info > npu-after.txt
    printf '%s\n' "$rc" > status
    echo "UBMEM $exp RC=$rc"
    tail -14 stdout.log
    if (( rc != 0 )) || ! grep -Eq 'RESULT.*PASS' stdout.log; then exit 2; fi
  done
)
ubmem_rc=$?
echo "UBMEM_OVERALL_RC=$ubmem_rc" | tee "$run/logs/ubmem-status.txt"
exit "$ubmem_rc"
