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
    for attempt in range(60 if required == 4 else 22):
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
record_status() { printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" | tee -a "$run/logs/collective-execution.tsv"; }
echo "Waiting for the sequential P2P and CCU smoke queue to release the devices."
for _ in $(seq 1 100); do
    if grep -q '^shmem-udma-overall' "$run/logs/smoke-v3-status.tsv" 2>/dev/null; then break; fi
    sleep 8
done
if ! grep -q '^shmem-udma-overall' "$run/logs/smoke-v3-status.tsv" 2>/dev/null; then
    record_status smoke-queue-wait 3
    exit 3
fi
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/mpich/bin:$PATH
export ASCEND_CUSTOM_OPP_PATH="$run/opp-aicpu/vendors/customize"
export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
collective() (
  ranks=$1 phase=$2 begin=$3 end=$4 max_time=$5
  dir="$run/$phase"
  mkdir "$dir" && cd "$dir" || return 1
  dev=$(choose_devices "$ranks" "$run/logs/$phase-availability.txt") || return $?
  export ASCEND_RT_VISIBLE_DEVICES="$dev"
  echo "COLLECTIVE $phase PHYSICAL_DEVICES=$dev"
  printf '%s\n' "$dev" > devices.txt
  npu-smi info > npu-before.txt
  cmd=(bash "$repo/run_benchmark_aicpu.sh" --mode all --skip-build --ops allgather,allreduce -d fp16 -n "$ranks" -p "$ranks" -b "$begin" -e "$end" -f 2 --sync mpi --mpich-dir /usr/local/mpich)
  printf '%q ' "${cmd[@]}" > command.txt
  printf '\n' >> command.txt
  timeout --kill-after=20s "$max_time" "${cmd[@]}" > stdout.log 2>&1
  rc=$?
  npu-smi info > npu-after.txt
  printf '%s\n' "$rc" > status
  tail -30 stdout.log
  if (( rc == 0 )) && ! find . -maxdepth 4 -path './benchmark_*/analysis/summary.csv' -size +0c | grep .; then
      echo "Missing native summary.csv even though launcher exited 0"
      return 4
  fi
  return "$rc"
)
collective 2 hccl-two-rank-measured 4K 4K 240s
smoke_rc=$?
record_status hccl-two-rank-measured "$smoke_rc"
if (( smoke_rc != 0 )); then exit "$smoke_rc"; fi
collective 4 hccl-four-rank-sweep 16 256M 1200s
sweep_rc=$?
record_status hccl-four-rank-sweep "$sweep_rc"
exit "$sweep_rc"
