#!/usr/bin/env bash
# UDMA perftest 远程扫描（Ascend 950PR，仅用 NPU 0-3）
# 依赖：先完成 shmem 构建（bash scripts/build.sh -examples -soc_type Ascend950）
# 用法：bash run_udma_sweep.sh [RUN_DIR]
set -Eeuo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/home/benchmark/shmem}
EXEC_BIN="${PROJECT_ROOT}/build/bin/udma_perftest"
RUN_DIR="${1:-${PROJECT_ROOT}/udma_sweep_$(date +%Y%m%d_%H%M%S)}"

# 环境（与 shmem run.sh 一致）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="${PROJECT_ROOT}/build/lib:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export SHMEM_CYCLE_PROF_PE=${SHMEM_CYCLE_PROF_PE:-0}

PES=4
GNPUS=4
FIRST_PE=0
FIRST_NPU=0
IPPORT="tcp://127.0.0.1:8768"
LOOP_COUNT=${LOOP_COUNT:-40}
UB_SIZE_KIB=${UB_SIZE_KIB:-16}
EXP_MIN=${EXP_MIN:-3}
EXP_MAX=${EXP_MAX:-28}

[ -x "$EXEC_BIN" ] || { echo "missing binary: $EXEC_BIN"; exit 1; }
mkdir -p "$RUN_DIR/output"
# perftest 的 CSV 写到相对 CWD 的 output/，必须切到 run 目录，避免污染仓库与家目录
cd "$RUN_DIR"
MANIFEST="$RUN_DIR/sweep_manifest.json"
echo "[]" > "$MANIFEST"

# 每行：op dtype metric batch qp_count
# 约束（run.sh:199-256）：lat 仅 put/put_value/put_reduce 且单 QP；
# put_signal/put_value/put_reduce 仅单 QP；多 QP 仅 put/bi_put/get/bi_get。
CASES=(
  "put float bw 0 1"
  "put float bw 1 1"
  "put float lat 100 1"
  "bi_put float bw 0 1"
  "get float bw 0 1"
  "bi_get float bw 0 1"
  "put_signal float bw 0 1"
  "put float bw 0 4"
  "bi_put float bw 0 4"
)

for entry in "${CASES[@]}"; do
  read -r OP DTYPE METRIC BATCH QP <<<"$entry"
  echo "=== $OP $DTYPE metric=$METRIC batch=$BATCH qp=$QP $(date -Is) ==="
  START_NS=$(date +%s%N)
  pids=()
  for (( idx=0; idx<GNPUS; idx++ )); do
    "$EXEC_BIN" --pes "$PES" --pe-id "$idx" --ipport "$IPPORT" --gnpus "$GNPUS" \
      --fpe "$FIRST_PE" --fnpu "$FIRST_NPU" -t "$OP" -d "$DTYPE" \
      --exponent-range "$EXP_MIN" "$EXP_MAX" --loop-count "$LOOP_COUNT" \
      --ub-size "$UB_SIZE_KIB" --metric "$METRIC" --batch "$BATCH" \
      --block-size "$QP" --shared-jetty 0 \
      > "$RUN_DIR/pe${idx}_${OP}_${DTYPE}_${METRIC}_b${BATCH}_qp${QP}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  END_NS=$(date +%s%N)
  WALL_US=$(( (END_NS - START_NS) / 1000 ))

  SUFFIX=""
  [ "$QP" -gt 1 ] && SUFFIX="_qp${QP}"
  CSV="udma_${METRIC}_${OP}_${DTYPE}${SUFFIX}_${SHMEM_CYCLE_PROF_PE}.csv"

  python3 - "$MANIFEST" "$CSV" "$OP" "$DTYPE" "$METRIC" "$BATCH" "$QP" \
    "$PES" "$GNPUS" "$LOOP_COUNT" "$UB_SIZE_KIB" "$WALL_US" "$failed" <<'PY'
import json, sys
path, csv_name, op, dtype, metric, batch, qp, pes, gnpus, loop, ub, wall, failed = sys.argv[1:14]
data = json.load(open(path))
data.append({
    "csv": csv_name, "op": op, "dtype": dtype, "metric": metric,
    "batch": int(batch), "qp_count": int(qp), "ranks": int(pes),
    "gnpus": int(gnpus), "loop_count": int(loop), "ub_size_kib": int(ub),
    "wall_us": int(wall), "failed": int(failed),
})
json.dump(data, open(path, "w"), indent=2)
PY
  echo "    wall=${WALL_US}us failed=${failed} csv=${CSV}"
done

echo "=== DONE $(date -Is) ==="
ls -1 "$RUN_DIR/output" | head -40