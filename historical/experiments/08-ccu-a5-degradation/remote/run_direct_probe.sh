#!/usr/bin/env bash
# Direct CCU probes above the harness size cap (p0 allows <= 512 MiB).
# usage: run_direct_probe.sh <ids_csv> <out_dir> <size...>
set -uo pipefail
ids=${1:?ids csv}; out=${2:?out dir}; shift 2
sizes=("$@")
[ ${#sizes[@]} -gt 0 ] || { echo "no sizes" >&2; exit 2; }
W=${WORK_DIR:-/home/benchmark/gap-bench/p0-calibration-20261229-v1}
mpi=${MPI_HOME:-/usr/local/mpich}
wait_s=${WAIT:-60}
ranks=$(awk -F, '{print NF}' <<<"$ids")
source "${CCU_CANN_ENV:-/opt/ascend-sdks/cann93/ascend-toolkit/set_env.sh}" || exit 3
unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR HCCL_TOPO_FILE_PATH HCCL_TEST_USE_DEVS
export HCCL_TEST_PROFILING=0
export PATH="$mpi/bin:$PATH"
export LD_LIBRARY_PATH="$mpi/lib:${LD_LIBRARY_PATH:-}"
bin="$W/ccu/bin/mc2_alltoall_test"
test -x "$bin" || { echo "missing $bin" >&2; exit 3; }
mkdir -p "$out" || exit 3
cat > "$out/gate.py" <<'PYEOF'
import json, subprocess, sys, time
out, ids, wait_s = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
need = 3
deadline = time.monotonic() + wait_s
recent = []
with open(out + "/availability.jsonl", "a") as log:
    while True:
        text = subprocess.run(["npu-smi", "info"], capture_output=True, text=True).stdout
        health, usage, active = {}, {}, None
        for line in text.splitlines():
            row = [f.strip() for f in line.split("|")]
            if len(row) != 6:
                continue
            if row[1].isdigit() and row[2] == "Ascend950PR":
                active = int(row[1])
                health[active] = row[3]
            elif active is not None and not row[1] and ":" in row[3]:
                tokens = row[4].split()
                if tokens and tokens[0].isdigit():
                    usage[active] = int(tokens[0])
                active = None
        snap = {i: [health.get(i, "NA"), usage.get(i, 101)] for i in ids}
        recent = (recent + [snap])[-need:]
        log.write(json.dumps({"t": time.time(), "cards": snap}) + "\n")
        open(out + "/npu-before.txt", "w").write(text)
        if len(recent) >= need and all(
                all(c[0] == "OK" and c[1] <= 5 for c in s.values()) for s in recent):
            print("gate ok", snap)
            sys.exit(0)
        if time.monotonic() >= deadline:
            print("gate unavailable", snap)
            sys.exit(3)
        time.sleep(1)
PYEOF
python3 "$out/gate.py" "$out" "$ids" "$wait_s" || { echo "no idle window for $ids"; exit 3; }
for s in "${sizes[@]}"; do
  d="$out/probe-ccu_direct-alltoall-d${ids//,/}-b${s}-w10-n20"
  mkdir -p "$d" || exit 4
  printf '%s\n' "$ASCEND_HOME_PATH" > "$d/sdk-root.txt"
  sha256sum "$bin" > "$d/binary.sha256"
  ldd "$bin" > "$d/ldd.txt" 2>&1
  npu-smi info > "$d/npu-before.txt"
  cmd=("$mpi/bin/mpirun" -n "$ranks" "$W/source/scripts/run_mpi_rank_isolated.sh" "$d" "$ranks" 0 -- \
      "$bin" -p "$ranks" -b "$s" -e "$s" -f 2 -d fp16 -w 10 -n 20 \
      --block-dim 1 --gate 1 --device-timeout-ms 60000)
  { printf 'ASCEND_RT_VISIBLE_DEVICES=%s ' "$ids"; printf '%q ' "${cmd[@]}"; printf '\n'; } > "$d/command.txt"
  ( cd "$d" && ASCEND_RT_VISIBLE_DEVICES="$ids" timeout --kill-after=15s 300s "${cmd[@]}" \
      </dev/null > stdout.log 2>&1 )
  rc=$?
  printf '%s\n' "$rc" > "$d/native-exit.txt"
  npu-smi info > "$d/npu-after.txt"
  echo "probe ids=$ids size=$s rc=$rc"
  if [ $rc -ne 0 ]; then
    if grep -qi "insufficient\|CheckOpResSufficient" "$d/stdout.log" 2>/dev/null; then
      echo "  -> resource check rejected this size; continuing"
      continue
    fi
    echo "  -> non-resource failure; stopping"
    break
  fi
done
echo "probe done $ids"