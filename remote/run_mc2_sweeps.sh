#!/usr/bin/env bash
# 远程 MC2 上板扫描（Ascend 950PR，4 卡 = NPU 0-3；UB 跨卡仅 0-3 可用）
# 用法：bash run_mc2_sweeps.sh [aicpu|ccu|all]
set -Eeuo pipefail

H=/home/benchmark/hccl_api_test
cd "$H"

# 与历史 run 保持一致的 CANN 环境（容器默认 9.2.0）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 只使用 0-3 卡（用户约束：跨卡 UB 通信仅 0-3 支持）
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

WHICH="${1:-all}"

COMMON=(
  --ops allgather,reducescatter,allreduce,alltoall,alltoallv
  -d fp16
  -n 4 -p 4
  -b 16 -e 256M -f 2
  --sync mpi
  --mpich-dir /usr/local/mpich
  # 争用环境下关闭"异常重跑"（阈值调到极大），避免无意义重跑把时长放大；
  # 噪声改由 npu-smi 快照记录，结论中标注。
  --api-skew-threshold-us 100000
  --hccl-skew-threshold-us 100000
)

run_aicpu() {
  echo "=== AICPU (aicpu_ts) $(date -Is) ==="
  bash run_benchmark_aicpu.sh --mode all "${COMMON[@]}" 2>&1 | tee sweep_aicpu.log
}

run_ccu() {
  echo "=== CCU (ccu_sched) $(date -Is) ==="
  bash run_benchmark_ccu.sh --mode all "${COMMON[@]}" 2>&1 | tee sweep_ccu.log
}

case "$WHICH" in
  aicpu) run_aicpu ;;
  ccu)   run_ccu ;;
  all)   run_aicpu; run_ccu ;;
  *) echo "usage: $0 [aicpu|ccu|all]"; exit 2 ;;
esac

echo "=== DONE $(date -Is) ==="
ls -1dt benchmark_20* 2>/dev/null | head -5