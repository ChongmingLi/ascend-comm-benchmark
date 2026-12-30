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
    for attempt in range(11):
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
printf 'Waiting for native collective queue ownership to finish.\n'
for _ in $(seq 1 160); do
  if test -s "$run/logs/collective-execution.tsv"; then
    if grep -q 'hccl-four-rank-sweep' "$run/logs/collective-execution.tsv" ||
       awk -F '\t' '$2 == "hccl-two-rank-measured" && $3 != 0 {found=1} END{exit !found}' "$run/logs/collective-execution.tsv"; then
      break
    fi
  fi
  sleep 10
done
if ! grep -Eq 'hccl-four-rank-sweep|hccl-two-rank-measured.*[1-9][0-9]*$' "$run/logs/collective-execution.tsv" 2>/dev/null; then
  echo 'Collective queue still active; no simultaneous UDMA launch.'
  exit 3
fi
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd "$run/orchestrator" || exit 1
dev=$(choose_devices 2 "$run/logs/udma-bench-availability.txt") || exit $?
export ASCEND_RT_VISIBLE_DEVICES="$dev"
echo "UDMA_BENCH_PHYSICAL_DEVICES=$dev"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export BENCH_UDMA_PORT="$port"
export BENCH_UDMA_RUN_ROOT="$run"
mkdir "$run/udma-bench"
cd "$run/udma-bench" || exit 1
export PYTHONPATH="$run/orchestrator"
printf '%s\n' "$dev" > devices.txt
python3 - <<'PY'
import json, os, pathlib
project = "/home/benchmark/shmem"
config = {
    "run_id": "udma-two-rank-64b", "adapter": "udma_perftest",
    "adapter_options": {
        "project_root": project, "ipport": "tcp://127.0.0.1:" + os.environ["BENCH_UDMA_PORT"],
        "gnpus": 2, "first_npu": 0, "first_pe": 0, "prof_pe": 0, "loop_count": 10,
        "ub_size_kib": 16, "shared_jetty": 0, "timeout_s": 75,
    },
    "repos": {"shmem": project}, "measure": {"repeats": 1, "outer_warmup_rounds": 0},
    "sweep": {"min_bytes": 64, "max_bytes": 64, "factor": 2, "operator": "P2P", "ranks": 2},
    "cases": [{"path": "UDMA", "op": "put", "dtypes": ["float"], "ranks": [2],
               "qp_counts": [1], "modes": [{"metric": "bw", "batch": 1}]}],
}
pathlib.Path("config.json").write_text(json.dumps(config, indent=2) + "\n")
PY
npu-smi info > npu-before.txt
ldd /home/benchmark/shmem/build/bin/udma_perftest > ldd.txt
printf '%s\n' 'python3 -B -m bench run --config config.json --runs-root runs' > command.txt
timeout --kill-after=12s 100s python3 -B -m bench run --config config.json --runs-root runs > stdout.log 2>&1
rc=$?
npu-smi info > npu-after.txt
printf '%s\n' "$rc" > status
cat stdout.log
find . -name manifest.json -print
exit "$rc"
