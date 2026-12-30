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
    for attempt in range(18):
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
stage="$run/p2p-final"
mkdir "$stage" && cd "$stage" || exit 1
status="$run/logs/p2p-final-status.tsv"
dev=$(choose_devices 2 "$run/logs/p2p-final-availability.txt") || { printf 'availability\t%s\n' "$?" | tee "$status"; exit 3; }
IFS=, read -r d0 d1 <<< "$dev"
echo "P2P_CARD_PAIR=$dev"
printf '%s\n' "$dev" > devices.txt
npu-smi info > npu-before.txt
(
    source /opt/ascend-sdks/9.2.1/ascend-toolkit/set_env.sh
    unset ASCEND_RT_VISIBLE_DEVICES
    export LD_LIBRARY_PATH="$run/build-mte/lib:${LD_LIBRARY_PATH:-}"
    bin="$run/build-mte/bin/shmem_benchmark"
    cmd=(bash /home/benchmark/shmem/examples/benchmark/tests/suite/smoke_p2p_native.sh "$bin" "$d0" "$d1" "$stage/mte64" --backend mte --size 64)
    printf '%q ' "${cmd[@]}" > mte64.cmd
    printf '\n' >> mte64.cmd
    timeout --kill-after=10s 155s "${cmd[@]}" </dev/null >mte64.log 2>&1
)
mte=$?
printf 'mte64\t%s\n' "$mte" | tee -a "$status"
tail -10 mte64.log
(
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export ASCEND_RT_VISIBLE_DEVICES="$dev"
    export PYTHONPATH="$run/orchestrator"
    cd "$stage" || exit 1
    python3 -B - <<'PY'
import json, pathlib, socket
with socket.socket() as s:
    s.bind(("127.0.0.1",0))
    endpoint = "tcp://127.0.0.1:" + str(s.getsockname()[1])
project = "/home/benchmark/shmem"
cfg = {
    "run_id": "udma-two-rank-64b", "adapter": "udma_perftest",
    "adapter_options": {
        "project_root": project, "ipport": endpoint, "gnpus": 2, "first_npu": 0,
        "first_pe": 0, "prof_pe": 0, "loop_count": 10, "ub_size_kib": 16,
        "shared_jetty": 0, "timeout_s": 60,
    },
    "repos": {"shmem": project}, "measure": {"repeats": 1, "outer_warmup_rounds": 0},
    "sweep": {"min_bytes": 64, "max_bytes": 64, "factor": 2, "operator": "P2P", "ranks": 2},
    "cases": [{"path": "UDMA", "op": "put", "dtypes": ["float"], "ranks": [2],
               "qp_counts": [1], "modes": [{"metric": "bw", "batch": 1}]}],
}
pathlib.Path("udma-config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
    export LD_LIBRARY_PATH="/home/benchmark/shmem/build/lib:${LD_LIBRARY_PATH:-}"
    ldd /home/benchmark/shmem/build/bin/udma_perftest >udma-ldd.txt
    printf '%s\n' 'python3 -B -m bench run --config udma-config.json --runs-root bench-runs' >udma.cmd
    timeout --kill-after=12s 85s python3 -B -m bench run --config udma-config.json --runs-root bench-runs </dev/null >udma.log 2>&1
)
udma=$?
printf 'bench-udma64\t%s\n' "$udma" | tee -a "$status"
cat udma.log
npu-smi info > npu-after.txt
printf 'done\t%s\n' "$(date -Is)" | tee -a "$status"
