#!/usr/bin/env bash
# Manual aclnn runs for CCU_MS / CCU_SCHED / AICPU_TS. No topo file, no batch script.
# usage: run_aclnn_mode.sh <ccu_ms|ccu_sched|aicpu_ts> <ids_csv> <out_dir> <size...>
set -uo pipefail
mode=${1:?mode}; ids=${2:?ids csv}; out=${3:?out dir}; shift 3
sizes=("$@")
[ ${#sizes[@]} -gt 0 ] || { echo "no sizes" >&2; exit 2; }
op=${OP:-alltoall}
wait_s=${WAIT:-60}
repo=${HCCL_API_TEST_REPO:-/home/benchmark/hccl_api_test}
mpi=${MPI_HOME:-/usr/local/mpich}
cann=${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
aicpu_vendor=${AICPU_VENDOR:-/home/benchmark/gap-bench/run-20261228b/opp-aicpu/vendors/customize}
ranks=$(awk -F, '{print NF}' <<<"$ids")
case "$op" in
  alltoall) bin=alltoall_test ;;
  allgather) bin=all_gather_test ;;
  allreduce) bin=all_reduce_test ;;
  reducescatter) bin=reduce_scatter_test ;;
  alltoallv) bin=alltoallv_test ;;
  *) echo "unknown op $op" >&2; exit 2 ;;
esac
source "$cann" || exit 3
unset HCCL_TOPO_FILE_PATH HCCL_TEST_USE_DEVS
export HCCL_TEST_PROFILING=0
if [ "$mode" = aicpu_ts ]; then
  export ASCEND_CUSTOM_OPP_PATH="$aicpu_vendor"
  export CUSTOM_OP_DIR="$aicpu_vendor/op_api"
  export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
  test -r "$aicpu_vendor/hccl_api_test_package.info" || { echo "aicpu vendor missing" >&2; exit 3; }
  extra=(-s mpi -t 0)
else
  unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR
  extra=(-s device)
fi
export PATH="$mpi/bin:$PATH"
export LD_LIBRARY_PATH="$mpi/lib:${LD_LIBRARY_PATH:-}"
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
run_one() {
  local s=$1 d=$2
  mkdir -p "$d" || return 4
  printf '%s\n' "$ASCEND_HOME_PATH" > "$d/sdk-root.txt"
  sha256sum "$repo/bin/$bin" > "$d/binary.sha256"
  ldd "$repo/bin/$bin" > "$d/ldd.txt" 2>&1
  npu-smi info > "$d/npu-before.txt"
  local -a cmd=("$mpi/bin/mpirun" -n "$ranks" "$repo/scripts/run_mpi_rank_isolated.sh" "$d" "$ranks" 0 -- \
      "$repo/bin/$bin" -p "$ranks" -b "$s" -e "$s" -f 2 -d fp16 -w 10 -n 20 -a "$mode" "${extra[@]}")
  { printf 'ASCEND_RT_VISIBLE_DEVICES=%s ' "$ids"; printf '%q ' "${cmd[@]}"; printf '\n'; } > "$d/command.txt"
  ( cd "$d" && ASCEND_RT_VISIBLE_DEVICES="$ids" timeout --kill-after=15s 210s "${cmd[@]}" \
      </dev/null > stdout.log 2>&1 )
  local rc=$?
  printf '%s\n' "$rc" > "$d/native-exit.txt"
  npu-smi info > "$d/npu-after.txt"
  echo "$mode $op ids=$ids size=$s rc=$rc"
  return $rc
}
for s in "${sizes[@]}"; do
  d="$out/${mode}-${op}-d${ids//,/}-b${s}-w10-n20"
  run_one "$s" "$d"
  rc=$?
  if [ $rc -ne 0 ] && grep -qi "libcust_opapi\|cannot open shared object" "$d/stdout.log" 2>/dev/null; then
    echo "retry with default OPP vendor on LD_LIBRARY_PATH"
    export CUSTOM_OP_DIR="$ASCEND_HOME_PATH/opp/vendors/customize/op_api"
    export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:${LD_LIBRARY_PATH:-}"
    run_one "$s" "$d-retry"
    rc=$?
  fi
  [ $rc -eq 0 ] || break
done
echo "done $mode $op $ids"