# 09｜通算融合通信标定扩展方案

**阶段：方案设计，尚未实施或新增上板数据。** 目标见 [项目约束](../00-core-goal.md)，版本见 [三仓基线](../01-repo-baseline.md)。下文标【事实】的是可定位的实现或归档观测，标【推理】的是解释或假设。所有实验配置、公式、判定和代码改动均为【设计】，采样点不代表硬件阈值。

**本机范围**　按用户给出的远程条件，只允许物理卡 0、1、2、3。历史[拓扑快照，第 1–8 行](../experiments/06-leadership-followup/raw/20261229-950pr-gap/bw-20261229T0201/topology.txt)中这四卡两两为 UB。这里 UB 指互联类型，后文的本地 UB 指核内 Unified Buffer。两者分字段记录。

| 顺序 | 要回答的问题 | 最小实验 | 给算子设计者的结果 |
| --- | --- | --- | --- |
| P0 | CCU 大包下降在哪些配置能复现？ | 先复测四卡 AllToAll，再对照双卡、固定分片与不同卡对 | 下降区间、置信区间、慢 rank、未复现条件 |
| P1a | 通信落到 GM 还是直接进 UB、从哪里发，影响多少？ | 双卡同一 MTE 路径，Get、Put 分开做配对实验 | 每种终点的完成曲线及接入同一消费者的净收益 |
| P1b | 分块和流水能否覆盖同步与启动成本？ | AIN AllGather→MatMul，再做 MatMul→CCU AllReduce | 首块、稳态出块间隔、排空、整算子与最佳串行基线 |
| P2 | Triton 算子让出 AIV 资源后是否仍有收益？ | 同算子纯算、预留、空同步、纯通、串行、融合 | 资源代价、通信暴露时间、实际加速和适用 shape |

## 1. 先复核 CCU 大包现象

【事实】下列三次均为四卡 FP16 MC² CCU Direct AllToAll，设备 Event，预热 10、测量 20，block_dim=1、gate=1。三份二进制 SHA-256 相同，前缀为 `a4073e3667c4`。各行引用原始输出第 4、50–55 行，三档均为 success。表内为原生 algBW，单位 GB/s。

| 归档与二进制 | 64 MiB | 128 MiB | 256 MiB | 128 MiB 的 p95（µs） |
| --- | ---: | ---: | ---: | ---: |
| [12-28 a1](../experiments/06-leadership-followup/raw/20261228-950pr-gap/bw-20261228-a1/ccu-direct-alltoall-bandwidth-16-r1/stdout.log) · [SHA](../experiments/06-leadership-followup/raw/20261228-950pr-gap/bw-20261228-a1/ccu-direct-alltoall-bandwidth-16-r1/binary.sha256) | 146.58912 | 140.52742 | 126.91097 | 1870.17 |
| [12-28 b](../experiments/06-leadership-followup/raw/20261228-950pr-gap/bandwidth-20261228b/ccu-direct-alltoall-bandwidth-16-r1/stdout.log) · [SHA](../experiments/06-leadership-followup/raw/20261228-950pr-gap/bandwidth-20261228b/ccu-direct-alltoall-bandwidth-16-r1/binary.sha256) | 161.82275 | 77.53479 | 80.58065 | 3706.93 |
| [12-29](../experiments/06-leadership-followup/raw/20261229-950pr-gap/bw-20261229T0201/ccu-direct-alltoall-bandwidth-16-r1/stdout.log) · [SHA](../experiments/06-leadership-followup/raw/20261229-950pr-gap/bw-20261229T0201/ccu-direct-alltoall-bandwidth-16-r1/binary.sha256) | 174.16384 | 177.45167 | 179.11863 | 757.48 |

【推理】12-28 b 从 64 到 128 MiB 降约 52.1%，12-29 同段升约 1.9%。前者两档未剔除样本。a1 的 128 MiB 有 1 次剔除，原始均值 1771.12 µs，内点均值 955.10 µs。现有证据支持“有过下降且跨时段不稳定”，不能推出“128 MiB 是固定边界”或“由扩卡引起”。12-29 的[设备快照，第 10–11 行](../experiments/06-leadership-followup/raw/20261229-950pr-gap/bw-20261229T0201/ccu-direct-alltoall-bandwidth-16-r1/npu-before.txt)也显示卡 1 Alarm、利用率 100%，一张快照无法解释差异。

### 1.1 本轮必须分开的统计量

【事实】CCU 把 rank 0 本地 Event 存入时延数组，max 和 min 用于极差。原生均值、分位取该数组，algBW 分母用内点均值。见 `hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:1038-1051`、`hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:915-947`。AICPU 也保存 rank 0，本轮带宽日志为 `wait_based=false`，其他模式需检查 Wait 分支。见 `hccl_api_test/src/hccl_api_test.cc:1513-1530`、`hccl_api_test/src/hccl_api_test.cc:1621-1647`、[AICPU 原件](../experiments/06-leadership-followup/raw/20261229-950pr-gap/bw-ag-ar-20261229T0405/aicpu-ts-allgather-bandwidth-16-r1/stdout.log)。

【设计】保留历史列 `native_root_event`、`native_algBW`、极差、内点策略及排除数。新建独立计时构建，在设备 Event 之外暂存各 rank 每轮耗时，整档结束后再写文件，按任务、轮号合并。每轮先取 `T[i]=max_r t[r,i]`、最慢 rank 及极差，再统计分位。不得由 rank 0 和平均极差反推最慢 rank，也不能先求各卡中位数再取最大。该值表示最慢本地耗时，跨设备起始时间未校准，另记发射偏斜。原版与采样版各留二进制哈希，并在同卡同量对照 rank 0 分布，避免把采样开销混进历史差异。

### 1.2 卡数与传输量

【事实】CCU 档位先按所选算子对齐端点，再按 dtype、rank 和分片粒度计算实际形状。AllToAll 的大分片对齐单位含每 peer 128 **元素**，原生表第一列打印 requested_bytes。见 `hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:29-31`、`hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:375-389`、`hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:406-459`、`hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:943-947`。AICPU 另核对 `hccl_api_test/src/hccl_api_test.cc:584-600`。AllToAllV 只纳入等分，见 `hccl_api_test/custom_op_aicpu/README.md:13`、`hccl_api_test/mc2_ccu_direct_bench/device/mc2_all_to_all_v.asc:24-39`。

【设计】R 表示参与卡数，B 为本次实际每 rank 的逻辑字节，s 为等分块大小。所有表同时给出请求、输入、输出、每 peer、远端有效量。禁止把逻辑字节解释成实测链路流量。

| 算子 | 固定 B 的含义 | 第二组对照 | 每 rank 的远端逻辑量 |
| --- | --- | --- | --- |
| AllToAll / 等分 V | 发送总量，含 self | 固定 s，B=R×s | 发、收各 (R−1)×s，分开报 |
| AllGather | 聚合输出 | 固定本地输入 s，B=R×s | 接收 (R−1)×s |
| AllReduce | 输入与输出各 B | 固定各 rank 张量 B，另可固定全组输入 R×B | 实际传输依赖算法，不套用 B/R |

例如 AllToAll 固定 128 MiB 时，双卡每份 64 MiB、远端发 64 MiB，四卡每份 32 MiB、远端发 96 MiB。固定每份 32 MiB 则要比双卡 64 MiB 与四卡 128 MiB。若要排除远端总量差异，再对照双卡 192 MiB 和四卡 128 MiB，两者远端均发 96 MiB。该对照按远端有效量计算吞吐。

### 1.3 首轮排程与判定

【设计】[P0 逐点清单](09-ccu-alltoall-plan.csv) 为待执行参数表，非现有 runner 配置。设备列按物理卡顺序排列，分隔符为 `|`。两个 fixed 列是配对键，空值表示不参与该种配对。每行是独立任务模板，按 independent_jobs 展开。

1. **重放与验收。** 先用原二进制按[归档命令](../experiments/06-leadership-followup/raw/20261229-950pr-gap/bw-20261229T0201/ccu-direct-alltoall-bandwidth-16-r1/command.txt)重放一次四卡全曲线，单列连续扫点结果。新采样版先做双卡 0、2 和四卡 0–3 的 4 KiB 校验，再做 64、128 MiB 同配置对照。以上为预检，在清单外。
2. **主实验。** 每轮四卡和双卡 0、2 均测 64、80、96、112、128、192、256 MiB，双卡加 32 MiB。以 16、32、64 MiB 每 peer 复用其中六格。共 15 格 × 6 轮独立任务组，每格一次新 MPI 任务，固定单点起止相等，10 次预热、20 次正式，计划 90 个任务。每组内随机化数据量次序并留种子，双、四卡顺序交替。按不同时间窗口分散六组，同组内串行运行，保持背景状态可比。单点和连续扫点分组。
3. **卡对诊断。** 其余五个无序卡对各测 64、128、256 MiB 一轮，共 15 个探索任务。若异常集中于某卡对，用相同轮数重做主实验的配对点，互换逻辑 rank 0 与对端。仅在后端三卡建域、形状对齐与正确性均通过时，补 0、2、3 三卡固定分片诊断，未通过记不支持或失败。四卡未就绪时保留缺测，不用其他卡替代。
4. **扩展。** 同配置先补 CCU AllGather、AllReduce、等分 AllToAllV 的 64、128、256 MiB，对疑点再加密。AICPU_TS 同样点作环境对照，保留不同 SDK 和调用链标签。若 256 MiB 未见持续下降，检查实际 buffer、workspace、计数类型、算法和剩余内存后，逐点试 384、512 MiB。失败停在对应档，记录失败阶段，不能把申请或校验失败记成低带宽。另按[既有首发协议](../experiments/06-leadership-followup/run-gap-bench.sh)在双、四卡复测 4 KiB、1 MiB，补 128 MiB 异常档。每状态 5 个新任务，首发 0+1、热态 10+20。两组中位数差只说明首次完整操作增量。

**启动分段。** 【事实】CCU 的资源申请在预热前，测量时按 gate、起始 Event、LaunchOnce、结束 Event、释放 gate、同步流的顺序执行。见 `hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:972-994`、`hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:1000-1026`。【设计】另开诊断任务，用 Host 单调时钟分别包围建域、资源获取、单次提交 API 和同步返回。设备侧另量客户端入口到首次通信调用、调用到返回句柄、Wait 入口到返回、收尾。保留同配置无插桩对照和空计时开销。无法插桩的路径只报告可见窗口。Host 提交和设备执行可并行，不能相减估算纯启动。对 AIV 算子再区分常驻 kernel 内下一块和新 kernel 首块。

**主判据。** 单任务给出未剔除的 `BW=B/(1000×mean(T_us))` 和 p50、p95、最大值，另报原生带宽及有效远端吞吐。预先指定四卡 128/64 MiB 为主比较，256/64 为持续性验证。每组计算带宽比，用六组配对比值的中位数和按组重采样的 95% bootstrap 区间，列全六个比值及失败数。区间上界小于 1 且独立窗口方向一致，标为该条件下复现。区间跨 1 或方向分裂则标不确定。小样本区间只作筛查，发现的相邻档拐点另开窗口确认，给出区间。禁止从同一轮选最高点作事后基准，或把 20 次循环当 20 个独立任务。

**归因顺序。** 先看同卡随量，再看同量扩卡、等分片扩卡和等远端量。若仅原生带宽下降，核对 rank 0、内点与尾部。若主带宽也下降，比较慢卡身份、全卡同步变慢、设备快照、顺序、算法和运行库。只在复现点单独采 profiling，并配一个正常点。相关性作为【推理】，只有单变量复测才推进归因。四卡固定成员使扩卡与加入特定设备天然关联，不能声称已完全隔离卡数效应。

## 2. 源端和目标端标定

【事实】现有 AIV UB_MEM 读写均经过 GM→UB→GM。双 32 KiB UB 暂存，单轮字节为每 block 大小乘 block 数。见 `asc-comm/examples/aicore/asccomm/11_asccomm_ubmem_perf/README.md:39-67`、`asc-comm/examples/aicore/asccomm/11_asccomm_ubmem_perf/ubmem_perf_kernel.cpp:70-105`。[已有双卡数据](08-tilescale-megamoe-benchmark-review.md)只能作为对应窗口的锚点。SHMEM MTE 提供同名不同地址空间的异步接口，见 `shmem/include/device/gm2gm/engine/shmem_device_mte.h:30-45`、`shmem/include/device/gm2gm/engine/shmem_device_mte.h:96-110`、`shmem/include/device/ub2gm/engine/shmem_device_mte.h:20-32`、`shmem/include/device/ub2gm/engine/shmem_device_mte.h:76-87`。

【设计】固定主动卡 A 和被动卡 B，先 0、2，再对调。单向、单核、同 dtype、同 SDK、同访问序列。先扫每核 64 B、512 B、4 KiB、16 KiB、32 KiB，再将 1 MiB 作为分块流测试，记录每块大小、块数、尾块。只在同方向内比较。F 表示同一段本地向量消费，输出相同，准备、校验另计。

| 配对 | 起点 → 终点 | 原语窗口结束 | 同一业务边界的对照 |
| --- | --- | --- | --- |
| G1 Get | B.GM → A.GM，经 A.UB 暂存 | A.GM 可读 | 再载入 A.UB，执行 F，落同一结果 |
| G2 Get | B.GM → A.UB | A 的向量消费者可读 | 直接执行 F，落同一结果 |
| P1 Put | A.GM → B.GM，经 A.UB 暂存 | A 侧规定的完成等待返回 | 从同一生产者得到 UB 结果，先写 A.GM 再发 |
| P2 Put | A.UB → B.GM | 与 P1 相同 | 从同一生产者的 UB 结果直接发 |
| L 本地对照 | A.GM → A.UB、A.UB → A.GM、A.GM → A.GM | 对应本地完成 | 同步空循环、相同 F 和相同布局各自计时 |

- **完成与验证。** 每格分别记录提交、等待完成、下游消费。Get 显式满足搬运到消费者的流水依赖，Put 加接收侧顺序校验与回执，发起端同一时钟测“发起到回执”，另列回执开销。不得将该往返值当单向时延。按 rank、轮次、tile 生成可区分数据，UB 结果在计时后写回校验。流式多块在独立校验轮逐块检查，防止只验证最后一块。SHMEM 实现有 UB 越界直接返回和 quiet 清流水、刷缓存逻辑，见 `shmem/src/device/ub2gm/mte/shmem_device_mte.hpp:117-130`、`shmem/src/device/ub2gm/mte/shmem_device_mte.hpp:203-216`、`shmem/src/device/gm2gm/engine/shmem_device_mte.hpp:402-409`。启动前核算活跃槽、对齐填充及临时区总和，超限跳过。写清等待原语和可见性验证。
- **控制变量。** 先固定单缓冲和逐块完成，随后同样分块做双缓冲。记录地址复用与滑动地址两组、实际有效字节、核数、每核和总量。扩核时分开固定总量与固定每核量。直接比较 `T(G1+消费)−T(G2+消费)` 和 `T(P1全程)−T(P2全程)`。差值是整个实现节省的时间，包含暂存与同步差异。原语测试的 UB 预填和最终校验在窗外，业务对照的必要搬运在窗内。
- **可复用范围。** 【事实】SIMT 已有双卡 UB 端点 perftest，含 VSSync、全核同步，默认 int32、单次至 64 KiB。可单独跑通校验与滑窗，不与 SIMD MTE 混算。见 `shmem/examples/shmem_perftest/simt_rma_ub2gm_perftest/README.md:20-56`。UDMA Get 的 UB 参数为辅助缓冲，源、目标为 GM，见 `shmem/include/device/gm2gm/engine/shmem_device_udma.h:109-123`。先做 GM→GM，其他端点未经实现验证记为未覆盖。UDMA 单 QP 另扫 bw 的 batch 1、4、0，分别是逐次 quiet、聚合提交后 quiet、末尾排空。lat 只计提交。见 `shmem/examples/shmem_perftest/udma_perftest/README.md:104-134`。batch 同时改变提交方式和等待位置，独立研究等待频率需增加相同普通 NBI 的分组等待对照。

## 3. 流水排布要区分分块、等待和实际重叠

### 3.1 先通信后计算，直接复用 AIN AllGather→MatMul

【事实】入口为 `asc-comm/examples/aicore/ain/02_all_gather_matmul/README.md:125-164`。可直接选 matmul、comm、serial、fused，另有 hccl 串行参照。融合时 AIC 先算本地分片，AIV 发起远端 Get 并等待，本卡同步后通知 AIC，两个 ready/free 槽限制预取。矩阵在 GM，UB 用于描述符。见 `asc-comm/examples/aicore/ain/02_all_gather_matmul/kernel.h:48-105`。PERF 逐轮取最慢 rank，serial 包含 kernel 间隙。TRACE 单独运行，仅反映配对核诊断。950PR 要检查 CANN、AIN、Blaze 和头文件依赖，见 `asc-comm/examples/aicore/ain/02_all_gather_matmul/README.md:13-22`、`asc-comm/examples/aicore/ain/02_all_gather_matmul/README.md:86-95`。

【设计】首组按样例每 rank FP16，M=1024、K=4096、N=1024。2、4 卡分别固定形状，在每组内扫 tile_m=256、512、1024，每次每 peer 传 2、4、8 MiB，合计每 peer 8 MiB。预热 10、测量 100 次，先跑四模式。另固定 M、K 改 N=256、1024、4096，改变计算量而不改 A 的通信量。用 M=1024、K=32 或 256、tile_m=256 补 16 或 128 KiB 每 peer 小块。样例约束和原始基准见 `asc-comm/examples/aicore/ain/02_all_gather_matmul/tiling.h:51-78`、`asc-comm/examples/aicore/ain/02_all_gather_matmul/README.md:285-305`。跨卡数时输出为 [R×M,N]，另做固定 R×M 的配对才比较同一输出工作量。

| 流水方案 | 依赖与用途 | 复用状态 |
| --- | --- | --- |
| 整体串行 | 全部通信完成再算，计入真实 kernel 间隙 | 原生 serial |
| 分块串行 | 同一融合实现，每块通信→消费→释放，再启动下一块，禁用本地先算重叠 | 需新增，控制分块与启动次数 |
| 本地先算、远端逐块等 | 本地计算与首批 Get 同时启动，远端不跨块预取 | 需新增，用于分离本地分片贡献 |
| 双槽预取 | 当轮消费与下一轮 Get 重叠，复用前等 free | 原生 fused |
| 同分块提交排布 | 当前轮先发所有 peer 再逐个等，对照每发一个即等 | 前者原生，后者需新增，须保证每个 peer 单一提交者 |

所有对照保持计算 tile、核预算、数值结果和有效字节一致。槽位只改同步深度，不减少完整接收 GM。预取诊断另取 M=4096、tile_m=256 做多轮稳态，追加不整除的 M=1025 检查尾块。一个 tile 时不能估算跨块重叠。

### 3.2 先计算后通信，MatMul→CCU AllReduce

【事实】官方样例用 AIC、CCU 双流，按 K 切 rank，FP16 输入、FP32 归约输出，ping/pong 缓冲有正向 ready 和反向 free。见 `asc-comm/examples/ccu/ccu_direct/14_matmul_allreduce/README.md:40-52`、`asc-comm/examples/ccu/ccu_direct/14_matmul_allreduce/README.md:63-87`、`asc-comm/examples/ccu/ccu_direct/14_matmul_allreduce/main.asc:228-232`。这条自定义归约与第 1 节 MC² Direct 客户端分别标记实现。

【设计】先复用 M=4096、N=8192，K=8192 / 16384，在每个 R 内固定输出 128 MiB，改变计算强度。补纯算、匹配 FP32 数据及算法的纯通、整张量串行、同分块单槽串行、原双槽五组。确保生产者在写回后发 ready，通信停止读取后才可复用，结果可供下游使用另设完成点。单槽版同步调整等待和最后一轮释放条件，不能仅改缓冲数。双流共用起点，结束流等待两端完成后打结束 Event，不能将两个流时长相加。保持完整 golden 校验。原 FP16 纯通曲线不能代替这里的 FP32 基线。

### 3.3 指标与选型

【设计】主结果取无 trace 的整算子时间。诊断轮同一核本地计时，或经验证的同设备公共时间轴上记录计算开始、提交、完成、ready、消费、free、末块完成。区分首个**远端**块可消费时间和首个有效结果时间，另报稳态相邻结果间隔中位数、末次提交到最终完成、等 ready 和等 free 的时间。无内部打点记缺失。不同设备绝对 cycle 不相减，存在重叠的分段不相加。

- 同一分块的流水净收益为 `T_分块串行−T_融合`。引入分块的代价为 `T_分块串行−T_整体串行`。实际选型看 `1−T_融合/T_最佳有效串行`，串行候选在探索组选择、独立窗口复核。
- 对短请求按首块和整算子双目标筛选，对连续计算看稳态间隔与整算子 p95。若只改善首块或只改善尾部，分别保留，不强行指定唯一最优块。串行到融合的差值也含 kernel 数和调度变化，仅有对应阶段证据时才解释为重叠。
- 将 P0 的正常和下降点分别带到同一算子语义的融合对照。AllToAll 可用固定 peer 等分的生产→交换→消费流水，不能用另一个 AllReduce 算子的结果解释 AllToAll 掉速。

## 4. Triton 算子中的 AIV 成本

【未找到】按当前三仓基线及 `bench/bench` 源码检索 Triton，没有定位到用户所指的可运行算子。复查命令在工作区父目录执行 `rg -in triton asc-comm hccl_api_test shmem codeAgent/bench/bench -g '*.py' -g '*.cc' -g '*.cpp' -g '*.asc' -g '*.h'`。先用第 3 节验证测法，标记为 AIN 代理实验，不能出具 Triton 实测结论。

【事实】AIN 的 cores 使融合 AIC、AIV 按 1:1 配对，peer 分配为跨步分配，未分到 peer 的核也可能参与同步。见 `asc-comm/examples/aicore/ain/02_all_gather_matmul/tiling.h:29-35`、`asc-comm/examples/aicore/ain/02_all_gather_matmul/README.md:62-78`。MC² CCU Direct AllToAll 的客户端也运行在 AIV 上并调用 Wait，见 `hccl_api_test/mc2_ccu_direct_bench/device/mc2_all_to_all.asc:8-26`。因此要分开记录发起核、传输后端和通信占用的资源。

【设计】接入时锁定算子代码版本、输入回放、dtype、布局、分片、grid、编译参数、选中的调优配置、通信原语和下游依赖，保存生成代码或编译报告。分别记录首次编译/调优、已编译首次算子、热态。根据实际实现区分同 kernel、独立通信 kernel 串行、独立流并发。只跑后端支持的形态。

| 组 | 同一计算和输出如何实现 | 诊断目的 |
| --- | --- | --- |
| C0 | 原算子纯算，远端输入提前准备，全可用计算资源 | 原始计算时间 |
| C1(k) | 同一纯算，预留与融合一致的 k 个通信 AIV 或等效资源，通信分支空闲 | C1−C0 为资源预留影响 |
| C2(k) | 同 C1，保留相同核间通知和槽位，输入预填，空通信仍按协议发 ready/free | C2−C1 为同步骨架增量，检查编译后未被消除 |
| M(k) | 同字节、分片、核数和完成条件的纯通 | 记录提交、等待、吞吐与发起核占用 |
| S(k) | 同算子真实通信与计算串行，另保留最佳合法串行 | 整算子参照 |
| F(k) | 对应分块的真实融合或合法并发 | F−C2 为剩余增量，S−F 为实际净节省 |

若可独立指定通信核，先试 k=1、2、4 中合法值，固定 AIC 数、计算分块和总核预算，另记实际提交核数、参与同步核数、每核 peer 数、UB 占用和向量计算耗时。若资源只能成对变化，仅报告联合变化，不给出单独 AIV 成本。融合导致编译器改变指令或布局时另列构建，不把差值解释成纯网络耗时。各差值保留负值。只有同形状、相同语义、全量校验通过、配对复测有收益且尾部满足业务要求时，才形成该算子的推荐区间。

## 5. 在现有 benchmark 上实施

【设计】保留三仓只读。复用现有 Python 编排，新增实验适配器及独立构建目录，按下表顺序改造。每条记录保留路径、提交、构建参数、二进制哈希、设备映射、SDK、算法、计时范围、时钟、正确性和原件位置。

| 改造位置与现状【事实】 | 拟新增的能力与验收 |
| --- | --- |
| `bench/bench/cases.py:43-81` 在遍历实际 op、ranks 前统一生成大小列表，`bench/bench/sweep.py:29-58` 提供对齐与倍增 | 将展开移入实际算子和卡数组合，支持明确点集、每 peer 反算和实际字节去重。支持设备有序列表。清单同一测点允许多个比较标签，只执行一次 |
| `Distribution/experiments/06-leadership-followup/run-gap-bench.sh:97-139` 固定四卡与成功行数。`hccl_api_test/scripts/run_mpi_rank_isolated.sh:73-81` 写逻辑槽与可见列表 | 派生设备列表、进程数、每节点卡数、原生参数和预期点集。物理 ID 只许 0–3 且不可重复，检查组内 UB 拓扑、映射、MPI 依赖、全部回执、原生 world size。双卡 0、2 映射到逻辑 0、1，禁止按逻辑 1 归到物理 1 |
| `bench/bench/ingest_hccl.py:1-18` 面向上游分析结果，`bench/bench/collect.py:19-55` 有样本与扩展字段 | 另加原生输出、按 rank 逐轮采样、算子 PERF 和诊断 trace 四种输入。聚合行禁止扩写成伪样本。保持旧记录可读，无法回填的字段记 unknown |
| `bench/bench/timing.py:12-29` 已区分提交、完成、进程等，`bench/bench/analyze.py:53-79`、`bench/bench/report.py:25-55`、`bench/bench/tables.py:73-89` 分组键不一致 | 增加接收可见、算子完成、首块等窗口。聚合、曲线、拐点和导表共用配置标识。测试相同字节但不同卡对、端点、流水、SDK、rank 统计和版本不会合并 |

**设备映射检查。** 【事实】两条原生程序会读取 `HCCL_TEST_USE_DEVS`，未配置时按 rank 对每节点设备数取模。见 `hccl_api_test/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc:1148-1163`、`hccl_api_test/src/hccl_api_test.cc:1797-1812`。【设计】复用原脚本的 `ASCEND_RT_VISIBLE_DEVICES` 选物理卡，清除继承的二次映射，核实可见数量及实际设备对应关系。分配不符合清单或卡间互联不满足时拒收该点。健康或占用异常时保留快照并等待空闲窗口，不能获得干净窗口则报告缺测，历史异常观测单列。

**记录分层。** 配置标识包含环境、物理卡顺序、算子、后端、dtype、shape、端点、方向、核分配、tile、槽数、batch、QP、同步策略、调用状态、计时边界、rank 统计和实验版本。点标识加实际字节。独立任务号、窗口、轮次、rank 和核号标识样本。沿具体横轴作图时只移除该轴和对应派生量，其他维度不混合。保留请求值及对齐前后映射。每组附申请内存、超时、退出码、校验及采集前后负载，异常窗口单独分层，失败保留分母。未启动、不可用、未支持、校验失败、超时与未复现分别记录。

**实施验收。** 先离线回放第 1 节三份输出，复现表格、剔除数和统计标签。再用合成测试验证 rank 0 并非最慢、缺 rank、轮号缺口、重复回执、跨设备误配、越界 UB、尾块和双流未排空能被识别。接着执行 P0，交付带宽与尾延迟对照表。P1 交付端点配对表及流水时间线。P2 交付带构建与输入证据的算子选型表。所有结论都列明测试上限、适用的软件栈、物理卡组及未覆盖区域。通用口径见 [统一测量规范](02-measurement-standard.md)，原生不同计时和轮数保持独立标签。
