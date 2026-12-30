# 05 · 实验矩阵

> 目的：把核心目标的四个问题（规模性能 / 启动开销 / 性能边界 / 融合收益）落成**可执行的实验清单**。
> 口径、统计、落盘字段一律遵循 [02-measurement-standard.md](02-measurement-standard.md)；能力与约束取自 [01-capability-matrix.md](01-capability-matrix.md)。
> 【规范】= 本项目规定；【事实】= 仓库现状（附证据）；【待验证】= 需上板确认。

## 1. 设计原则

1. **口径固定优先**：同一张图/表内不得混口径；每条结果落盘 `timing_scope`。
2. **可复算**：保留 raw samples + provenance + 内点/分位规则。
3. **对照优先于绝对值**：启动开销与融合收益用**开/关对照**，而非单点数值。
4. **边界与性能分离**：边界用例验证"能不能"，性能用例回答"多快"，两者不混。
5. **能力裁剪**：非法组合（如 UDMA 无 D2H）由 adapter `caps()` 自动剔除，并在报告标注为能力边界。

## 2. 规模档位

| 档位族 | 定义 | 依据 |
| --- | --- | --- |
| **主档位** | `2^k`，k = 3..28（8 B ~ 256 MB） | 【事实】AIV/UDMA perftest 的 `--exponent-range 3..28`；AICPU UDMA perftest 2²..2²⁸ |
| **必测对齐点** | 16 B（device 对齐轮）、512 B（SDMA 对齐 / `R×512`）、4 KiB（验收 Client 固定尺寸）、16 MiB（端点对齐分界）、256 MB（UDMA/AIV 单消息上限附近） | 【事实】见 01 各表与 `Distribution/hccl_api_test/perf-acceptance/01-perf-acceptance.md` |
| **规模门禁** | XS / S / M / L（L ≥ 256 MB），用于判断"是否覆盖到大规模" | 【事实】shmem 方法论 |
| **端点对齐** | `R` / `R×512`（16 MiB 分界），保证档位可被 ranks 整除 | 【事实】`generate_data_sizes` |

**规范**：主档位全扫（不抽样）；对齐点必须单独成点（不能被 2^k 覆盖时额外插入）；档位生成统一走 `generate_data_sizes`，禁止各脚本自算。

## 3. 维度矩阵

| 维度 | 取值 | 备注 |
| --- | --- | --- |
| **path** | AIV、AICPU_TS、CCU、UDMA、SDMA、MTE、RDMA、SIMT、MC²-aicpu、MC²-ccu | 每 path 一个 adapter + `caps()` |
| **op** | put / get / `write_nbi` / `read_nbi` / `write_with_notify_nbi` / put_signal / put_value / put_reduce / 原子 CAS·FAA / 集合通信 5 算子 | 按 path 能力裁剪 |
| **size** | §2 主档位 + 对齐点 | — |
| **dtype** | 7 种（MC²）+ 标量类型集（shmem `aclshmem_<T>_*`） | dtype 可抽样，但边界用例必须全量 |
| **ranks / topology** | 2 / 4 / 8；p2p / ring；同 die / 跨 die / 跨节点 | 【事实】现有 harness 多为单机；跨机为【待验证】 |
| **提交/加速模式** | 立即 commit；`commit=false` + 末尾 commit；`make_batch_handle` + `batch_commit`；urma_jetty `do_commit=false` + `ring_doorbell`；AICPU `batch_mode_start/end`（缓存 128）；`binary_cache_tag` 复用；`asccomm_binary_replay_v1` 命中/未命中；聚合 / 多 SGE / 多 QP | 全部作为**显式参数**，用于开/关对照 |
| **完成语义** | `drain` / `quiet` 开或关；notify vs 轮询 | 决定 `T_submit` vs `T_complete` |
| **融合形态** | `comm_only`；`full_op`；多 stage 双缓冲（如 `WORKSPACE_STAGES` / `UB_STAGES`） | 用于重叠率 |

## 4. 四类实验

### E1 规模性能曲线（对应目标 (1)）

| 项 | 规定 |
| --- | --- |
| 组合 | path × op × size（全档）× dtype（抽样） × ranks（2/8） |
| 口径 | `T_complete` 为主；`T_submit` 与 `T_e2e` 作为补充曲线 |
| 指标 | latency（min/median/p95/p99）、algbw、busbw（查唯一 bus_factor 表）、utilization（查 peak 表）、ops/s |
| 次数 | warmup 10 + measure 40（默认）；小包（≤ 4 KiB）额外增加重复轮 |
| 产出 | 规模曲线图（lat 与 bw 双轴）+ 拐点/饱和点表 |

### E2 启动开销（对应目标 (2)）

| 子实验 | 设计 | 关键对照 |
| --- | --- | --- |
| **E2a 固定开销基线** | 固定小包（16 B 与 4 KiB 两档），分段采集 `init` / `launch` / `handshake` / `notify` / `quiet` | 参考 AICPU Client 五段 + Server 三段、CCU 五段 |
| **E2b 提交模式开/关** | 同一 case 分别跑：立即 commit vs `commit=false`+末尾 commit；单任务 vs `batch_commit`；`do_commit=false`+`ring_doorbell` | 直接量化"每任务 1 次门铃+拷贝"摊薄为"每批 1 次"的收益 |
| **E2c 缓存/重放开/关** | `binary_cache_tag` 有/无；`asccomm_binary_replay_v1` 命中 vs 未命中；AICPU 自动 vs `batch_mode_start/end` | 量化注册/描述符构建开销 |
| **E2d 队列与并发敏感性** | 扫描 `sqDepth` / `cqDepth`、QP 数、聚合预算、`RTSQ_BATCH_SIZE`（现 128） | AIV 延迟提交受 `sqDepth` 限制；SIMT 轮数 `(sqDepth-2)/BBPerRound` |
| **E2e 小包拐点** | 全档位扫描，同时记录 `T_submit` 与 `T_complete` 两条曲线 | 交点为候选拐点（【待验证】仓库未给拐点） |

### E3 性能边界（对应目标 (3)）

把 01 的硬约束逐条转成用例，记录「边界值通过 / 越界报错码」：

| 约束族 | 用例来源 |
| --- | --- |
| 单消息长度上限 | UB_CTP ≤ 256 MB / CX7 ≤ 1 GB / 1825 < 2 GB；UDMA 256 MiB / 2 B；CCU mem2mem < 256 MB |
| 多 SGE 段数与槽位 | put `[1,13]`、带通知 `[1,11]`、读 `[1,6]`；槽位 `1+⌈(n-1)/4⌉` / `2+⌈(n-3)/4⌉` |
| 队列与聚合 | QP 56 / 72；SQ 32768 BB；聚合 1023 与 `64+128n`；UB 128 / 256 B |
| 对齐 | MTE 32 B；SDMA 512 B；`R×512` 端点对齐 |
| 资源与容量 | CCU Buffer 4096 B；`local_reduce` 2~8 片；PE 16384；local_mem 40 GB；UB 192 KB / 单次 190 KB |
| 类型与协议 | dtype 矩阵；协议支持矩阵；错误码表 |
| 平台 | 各 path 的平台支持矩阵（如 dispatch/combine doubleplane 不支持 Ascend 950） |

### E4 通算融合收益（对应目标 (4)）

| 项 | 设计 |
| --- | --- |
| 双 frame | 同一 case 跑 `full_op` 与 `comm_only` 两个 prof frame → `overlap_ratio = 1 - T_comm_visible / T_comm_only` |
| 多 stage 扫描 | 扫描 `WORKSPACE_STAGES` / `UB_STAGES`（参考 `transpose_alltoall` 现值 4 / 2）与分流阈值（参考 `dispatch_doubleplane` 的 2 MB / 256-issue） |
| 形态对照 | 单缓冲 vs 双缓冲；批量提交 vs 逐笔提交；聚合 vs 非聚合 |
| 产出 | 各融合形态的重叠率表 + 规模曲线（重叠率随 size 变化） |

证据：`Distribution/asc-comm/paths-api/04-fusion-patterns.md`、`Distribution/shmem/code-and-examples/05-fusion-patterns.md`。

## 5. 判定规则

| 判定 | 规则 | 依据 |
| --- | --- | --- |
| **拐点** | `latency` 与 `bandwidth` 两条曲线的交点（候选，需人工确认） | 【规范】 |
| **饱和点** | 带宽相对上一档增量 < X%（X 在实验中固定并记录，建议先取 5%） | 【规范】 |
| **达标** | 有 baseline：≥ 80% baseline；无 baseline：utilization ≥ 20% | 【事实】shmem 方法论 |
| **长尾** | 单点 > 1.5× 判为长尾，需归因 | 【事实】 |
| **异常重跑** | 参考 hccl 现有判据：`max > T && (max > 2×p95 || p95 > T)`（T = 200 us / 50 us 两档），每点最多 5 次重跑；CCU 探针最多 3 次补采（50% / 25% + ≥10 样本） | 【事实】`Distribution/hccl_api_test/bench-scripts-framework/02-run-benchmark-scripts.md` |
| **不可横比** | 口径不同、分子定义不同、cycle→us 来源不同 → 必须在表内标注，禁止直接比大小 | 【规范】 |

## 6. 每组实验的最小配置

```
repeats ≥ 3（跨轮），每轮 warmup 10 + measure 40
baseline 与被测：不同 shell / docker exec，间隔 ≥ 30 s
轮次间：不更换 payload
每 case：独立目录 + manifest + raw samples + provenance
correctness：必须先通过（否则性能数据无效）
```

## 7. 产出物

| 产出 | 内容 |
| --- | --- |
| 规模曲线图 | 每 path × op：latency 与 bandwidth 双轴，标注拐点/饱和点 |
| 启动开销分解图 | 分段堆叠（init / launch / handshake / notify / quiet），含开/关对照 |
| 边界用例矩阵 | 约束 → 用例 → 通过/报错码 |
| 融合重叠率表 | 形态 × size → overlap_ratio |
| 选型建议表 | size × 融合形态 × 拓扑 → 推荐 path + 依据（回答 00-core-goal Q5） |
| 7 段式报告 | 沿用 shmem 报告模板 |

## 8. 与三仓现有档位/参数的对齐（避免重复造轮子）

| 现有资产 | 现有默认 | 我们的处理 |
| --- | --- | --- |
| asc-comm `asccomm_api_bench` | 256K:256M、factor 2（11 点）、warmup 10 / iterations 20 | 保留为"大规模快速扫"档；主实验用 2^k 全档 |
| hccl 主 benchmark | `-b 16 -e 32M -f 2` → 22 档；warmup/measured 10/20（readonly） | 复用档位生成器；次数需在报告注明不可配 |
| hccl `perf_acceptance` | Client 固定 4 KiB；10 轮 ×(1+29+30) | 作为启动开销基线；**必须放开 Client 尺寸**才能测拐点 |
| shmem perftest | `--exponent-range 3..17` / `3..28`（各工具不同）、`--loop-count 1000` | 统一到 3..28 主档位 + 对齐点 |
| shmem 方法论 | warmup 10 + 统计 40 | 作为默认 |