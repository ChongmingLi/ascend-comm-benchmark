set -u
set -o pipefail
export LC_ALL=C
run=/tmp/fusion-bench-950pr.eVGO1n
stage="$run/targeted-p2p-followup"
mkdir "$stage" && cd "$stage" || exit 1
choose_devices() {
  local count=$1 log=$2
  python3 - "$count" "$log" <<'PY'
import datetime, re, subprocess, sys, time
required = int(sys.argv[1])
pairs = [(2, 3), (0, 1), (1, 3), (0, 3), (1, 2), (0, 2)]
choices = pairs if required == 2 else [(0, 1, 2, 3)]
with open(sys.argv[2], "a", buffering=1) as log:
    for attempt in range(12):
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
four_finished() {
  test -f "$run/native-four-rank/finished.txt" ||
    grep -Eq '^(four_rank_availability|p2p_queue|two_rank_correctness)' "$run/native-four-rank/status.tsv" 2>/dev/null
}
for _ in $(seq 1 130); do
  if four_finished; then break; fi
  sleep 9
done
four_finished || { printf 'four_queue_still_active\t3\n' > status.tsv; exit 3; }
dev=$(choose_devices 2 "$stage/availability.txt") || { printf 'two_rank_availability\t3\n' > status.tsv; exit 3; }
printf '%s\n' "$dev" > devices.txt
echo "FOLLOWUP_PAIR=$dev"
IFS=, read -r d0 d1 <<< "$dev"
ccu_p2p() (
  source /opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh
  export ASCEND_RT_VISIBLE_DEVICES="$dev"
  export LD_LIBRARY_PATH="$run/asc-comm/build/package/asc-comm/payload/lib64:${LD_LIBRARY_PATH:-}"
  bin="$run/build-ccu-write-matching/ccu_transfer"
  echo "$bin" > ccu-p2p.cmd
  ldd "$bin" > ccu-p2p-ldd.txt
  timeout --kill-after=10s 65s "$bin" </dev/null > ccu-p2p.log 2>&1
  rc=$?
  tail -18 ccu-p2p.log
  (( rc == 0 )) && grep -q 'PASS' ccu-p2p.log
)
shmem_native_udma() (
  source /opt/ascend-sdks/9.2.1/ascend-toolkit/set_env.sh
  export LD_LIBRARY_PATH="$run/build-udma/lib:${LD_LIBRARY_PATH:-}"
  unset ASCEND_RT_VISIBLE_DEVICES
  bin="$run/build-udma/bin/shmem_benchmark"
  cmd=(bash /home/benchmark/shmem/examples/benchmark/tests/suite/smoke_p2p_native.sh "$bin" "$d0" "$d1" "$stage/udma-native-4096" --backend udma --size 4096)
  printf '%q ' "${cmd[@]}" > udma-native.cmd
  printf '\n' >> udma-native.cmd
  timeout --kill-after=10s 125s "${cmd[@]}" </dev/null > udma-native.log 2>&1
  rc=$?
  tail -15 udma-native.log
  return "$rc"
)
for fn in ccu_p2p shmem_native_udma; do
  npu-smi info > "$fn-before.txt"
  "$fn"
  printf '%s\t%s\n' "$fn" "$?" | tee -a status.tsv
  npu-smi info > "$fn-after.txt"
done
