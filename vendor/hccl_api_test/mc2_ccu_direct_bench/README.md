# MC2 CCU 直发 Benchmark（mc2_ccu_direct_bench）

测量 `Mc2AcquireCcResCtx` + `Mc2CcKernelLaunch(nullptr, ...)` 直发路径在
CCU 引擎下的通信耗时与带宽。它不经过 aclnn 自定义算子，也不经过图下发，
可作为 `custom_op_ccu` aclnn 路径的同引擎 direct 对照组。

完整口径、前置条件、审计要求和已知限制见
[MC2 CCU 直发路径性能测试方案](../docs/zh/mc2_ccu_direct_benchmark.md)。

## 目录结构

```text
mc2_ccu_direct_bench/
├── CMakeLists.txt
├── build.sh
├── device/
│   ├── mc2_all_gather.asc
│   ├── mc2_all_reduce.asc
│   ├── mc2_reduce_scatter.asc
│   ├── mc2_all_to_all.asc
│   └── mc2_all_to_all_v.asc
├── common/mc2_ccu_direct_bench_common.h
├── src/mc2_ccu_direct_bench.cc
└── opbase/
    ├── mc2_allgather_test.cc
    ├── mc2_allreduce_test.cc
    ├── mc2_reducescatter_test.cc
    ├── mc2_alltoall_test.cc
    └── mc2_alltoallv_test.cc
```

## 执行流程

每个数据量：

1. 分配并填充输入/输出 Device buffer。
2. `Mc2GetCcArgs` → `Mc2SetCcCommEngine(CCU_SCHED=6)` → `SrcDataType` /
   `DstDataType` →（归约算子）`ReduceType` → `AlgConfig`（默认
   `sole[mesh]`）→ `CheckOpResSufficient` → `Mc2AcquireCcResCtx`，每档一次，
   所有 rank 同时调用 → `Mc2FreeCcArgs`。
3. warmup 与 measured 轮：每轮调用 `Mc2CcKernelLaunch(nullptr, ctx, size)`，
   再在 client stream 上下发 AIV client kernel（`InitSocState` →
   `InitV2(ctx)` → `Op<true>` → `Wait` → `SyncAll<true>` → `Finalize` →
   `PipeBarrier`）。
4. 默认用一个 ACL Notify gate client stream：所有 rank 提交后由 control
   stream 统一放行，避免 Host 下发空档进入 Event 区间。
5. 逐字节校验输出，释放本档 buffer，进入下一档。

`OpResCtx` 由通信域持有，调用方不释放。

## 编译

```shell
source ${ASCEND_CANN_PACKAGE_PATH}/set_env.sh
bash build.sh --mpi-home /usr/local/mpi/mpich
```

要求 CANN 包公开 `adv_api/hccl/hccl_mc2.h`，且 `libmc2_client.so` 导出
`Mc2AcquireCcResCtx`、`Mc2CcKernelLaunch`、`Mc2GetCcArgs` 与
`CheckOpResSufficient`。当前仓库常见的 CANN 9.2.0 公开包缺少 direct 符号，
会在 build 阶段直接失败，不会回退 legacy API。

## 运行

```shell
export HCCL_TEST_PROFILING=1
export HCCL_TEST_PROFILING_PATH=/home/profiling_mc2_ccu

mpirun -n 8 ./build/bin/mc2_all_gather_test \
  -p 8 -b 8K -e 64M -f 2 -d fp16 -w 10 -n 20
```

`--help` 列出全部参数。`--alg` 可覆盖默认算法；`--gate 0` 可退回
MPI_Barrier 对齐。批跑与归档使用仓库根目录的
[`run_benchmark_mc2_ccu_direct.sh`](../run_benchmark_mc2_ccu_direct.sh)。

## 约束

- 二进制名中的算子 token（`all_gather`/`all_reduce`/`reduce_scatter`/
  `alltoall`/`alltoallv`）是解析器反推算子的依据，不要重命名。
- AllToAllV 只实现等量 split，client kernel 栈数组限制 rank ≤ 32。
- 只支持 `CCU_SCHED`。默认算法 `sole[mesh]` 来自 asc-comm 的
  `ccu_builtin` 样例；如目标包要求其他写法，用 `--alg` 显式传入。
- 与 `custom_op_ccu` 对比时必须保持 CANN、拓扑、卡数、数据量、dtype、
  warmup/measured 轮数和算法配置一致。
