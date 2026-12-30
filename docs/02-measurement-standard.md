# 02 · 统一测量规范（本项目 normative）

> 定位：把三仓各自的口径**收敛成一套可横比的规范**。仓库已有实现作为参考与复用来源，冲突处在 §10 冻结。
> 标注：【事实】= 仓库现状；【规范】= 本项目规定（属设计决策）；【设计建议（推理）】= 建议但未强制。

## 1. 原则

1. **每条结果必须能回答"计时窗口里包含了什么"**——口径不同不得横比（【事实】：三仓时延口径互不可比，见 `Distribution/asc-comm/bench-assets/02-timing-methodology.md`、`Distribution/shmem/code-and-examples/02-perftest-harness.md`）。
2. **口径优先于数值**：先冻结口径，再采集；报告必须落盘口径字段（§7）。
3. **正确性先行**：correctness 未通过时性能数据无效（【事实】，shmem 方法论硬规则）。
4. **原始样本必须保留**：任何聚合值都可复算（【规范】）。

## 2. 三层计时口径（【规范】）

| 口径 | 定义 | 典型对应 | 用途 |
| --- | --- | --- | --- |
| `T_submit` | 只含提交动作（组 WQE/SQE、写门铃、批量 flush），**不含完成等待** | AIV `lat`；shmem `lat` 的 plain/qp/defer/submit 四形态（quiet 在窗口外） | 启动/提交固定开销 |
| `T_complete` | 提交 + 完成确认（quiet / drain / 轮询 CQE） | AIV `bw`（含 drain）；AICPU `--drain` 打开 | 规模曲线、带宽 |
| `T_e2e` | Host 侧墙钟（含下发、MPI 协调、同步、Host 重置） | MC² host 模式 | 端到端体验、含编排开销 |

**强制规定**：
- 每个 case 必须标注所报口径；同一张图里**不得混口径**。
- MC² 的 **Event 计时**属 `T_complete` 类，但 **AICPU 默认 `comm_only` 会在 Commit 前人为空转 5,000,000 cycle**，此时 Event 时间**不可**当作纯通信时延（【事实】，见 `Distribution/asc-comm/bench-assets/01-bench-tool-asccomm_api_bench.md`）。
- 计时窗口必须用 **Notify gate + start/end Event** 包裹，gate wait 排在 start event **之前**，使 Host 下发 / MPI 协调 / 输入重置落在区间外（【事实】，见 `Distribution/hccl_api_test/bench-scripts-framework/04-timing-and-metrics.md`）。

## 3. 时钟与换算

| 项 | 规定 |
| --- | --- |
| Device 计数器 | 优先使用平台 SYS_CNT / `cntvct_el0`+`cntfrq_el0`；asc-comm 侧统一 **1 GHz（1000 cycles/us）**（【事实】） |
| 换算 | 时间 = cycles / freq；带宽 GB/s = bytes/us / 1000（【事实】，三套 asc-comm 资产已一致） |
| **强制落盘** | 每条记录写入 `clock_source` 与 `cycles_per_us`；**禁止跨 SoC 混用硬编码换算**（【规范】，因 shmem 存在 A2=50 / 950=1000 等硬编码，见 `Distribution/shmem/docs-methodology/02-perf-eval-methodology.md`） |
| Host 计时 | 统一使用单调时钟；不得用 `time.time()` 类可回拨时钟（【规范】） |

## 4. warmup / 迭代 / 隔离

| 项 | 规定 | 依据 |
| --- | --- | --- |
| 默认次数 | **warmup 10 + measure 40**（对齐 shmem 官方标准） | 【事实】`Distribution/shmem/docs-methodology/02-perf-eval-methodology.md` |
| 已知不可配项 | hccl 主 benchmark 的 warmup 10 / measured 20 为 `readonly`；perf_acceptance 固定 10 轮 ×（1 冷启动 + 29 warmup + 30 正式） | 【事实】`Distribution/hccl_api_test/bench-scripts-framework/04-timing-and-metrics.md`、`Distribution/hccl_api_test/perf-acceptance/01-perf-acceptance.md` |
| **规范** | 我们的 harness 必须把 `(repeats, warmup, samples)` 做成**可配置且强制落盘**；跨资产对比时固定同一组 | 【规范】 |
| 进程隔离 | 记录采用「每轮独立 MPI 进程」（验收侧）还是「单作业 batch」（直发 bench）；两者统计可比性需实测验证 | 【事实】+【待验证】`Distribution/hccl_api_test/perf-acceptance/99-gaps-and-questions.md` |
| 采集隔离 | baseline 与被测实现**不得同 shell / 同 docker exec**，两次采集间隔 **≥ 30 s**；轮次间**禁止更换 payload** | 【事实】`Distribution/shmem/docs-methodology/02-perf-eval-methodology.md` |
| 阶段隔离 | 三阶段采集（准备 / 采集 / 归档）+ **离线对比**，不在线混算 | 【事实】同上 |

## 5. 指标定义（【规范】，公式取自 shmem 唯一标准）

| 指标 | 定义 | 备注 |
| --- | --- | --- |
| `latency_us` | 单次操作时延；必须同时给 **min / median / p95 / p99** | 分位用 nearest-rank |
| `algbw_GBps` | 有效载荷字节 / 时间 | 分子定义必须写明（AllGather 取输出、其余取输入；AIV/UDMA 取单笔 `len`） |
| `busbw_GBps` | `algbw × bus_factor` | **bus_factor 必须查 shmem 唯一表**，禁止自行定义（【事实】） |
| `utilization` | `busbw / peak` | peak 用官方决策表（P2P **28 GB/s**、8PE 集合 **196 GB/s**） |
| `ops_per_s` | 操作数 / 时间 | 吞吐；shmem/asc-comm 现均缺失（【未找到】） |
| `startup_*` | 启动开销分段：`init` / `launch` / `handshake` / `notify` / `quiet` | 三仓均无独立指标（【未找到】），需自建 |
| `overlap_ratio` | `1 - T_comm_visible / T_comm_only`（双 frame：`full_op` vs `comm_only`） | 融合收益 |
| 达标线 | 有 baseline：≥ **80%** baseline；无 baseline：utilization ≥ **20%** | 【事实】官方口径 |

**启动开销分段**对应关系（【事实】来源）：
- AICPU Server：`init` / `msg_parse` / `sq_expand`；Client 五段 `Init/Prepare/Commit/Wait/Finalize`（`Distribution/hccl_api_test/perf-acceptance/01-perf-acceptance.md`）。
- CCU Server：`head` / `loadFuncParam` / `loadCke` / `writeCke` / `loadXn`（msprof us，扣除实际探针窗口）（同上）。
- AIV：提交链路的 pipe 同步、UB→GM 拷贝、门铃、drain（`Distribution/asc-comm/paths-api/02-launch-and-overhead-mechanisms.md`）。

## 6. 统计与离群

| 项 | 规定 | 依据 |
| --- | --- | --- |
| 内点过滤 | 复用 `median_5x_min5_v1`（样本 ≥5 且中位数 >0 时剔除 > 5×median）；C++/Python 双实现已对齐 | 【事实】`Distribution/asc-comm/bench-assets/05-reuse-plan.md`、`Distribution/hccl_api_test/perf-acceptance/05-reuse-plan.md` |
| 验收侧另一口径 | top3 > 3×其余 27 次均值 → 过滤；Server p99 由每批 top3 按原始调用数 nearest-rank 估算（**可能低估**） | 【事实】`Distribution/hccl_api_test/perf-acceptance/01-perf-acceptance.md` |
| **规范** | 同一项目内**只用一套**内点口径；两套并存时必须标注 | 【规范】 |
| 分位 | nearest-rank（`ceil(p·n)-1` / `count-(99·count+99)//100+1`） | 【事实】 |
| 多 PE | 带宽取**各 PE 平均**，延迟取**最大** | 【事实】shmem 方法论 |
| 长尾 | 单点 > **1.5×** 判为长尾，需归因 | 【事实】shmem 方法论 |
| 原始样本 | 必须落盘（JSONL/CSV），聚合值可复算 | 【规范】 |

## 7. 强制落盘字段（【规范】）

```
case_id, repo_commit, device_model/SoC, cann_version, driver_version,
path(通信方式), engine, op, dtype, size_bytes, shape/alignment,
ranks, topology, qp/batch/commit 模式, drain/quiet 开关,
timing_scope(T_submit|T_complete|T_e2e), clock_source, cycles_per_us,
repeats, warmup, samples, inner_stats_rule, percentile_rule,
raw_samples[], latency{min,median,p95,p99}, algbw, busbw, bus_factor, peak, utilization,
startup_segments{init,launch,handshake,notify,quiet},
overlap_ratio, correctness_status, evidence_uri, notes
```

## 8. 禁止事项（反模式）

| # | 禁止 | 原因（【事实】） |
| --- | --- | --- |
| 1 | 用 Event 时间当"纯通信时延"（尤其 AICPU `comm_only`） | Commit 前人为 5e6 cycle 空转 |
| 2 | 跨口径/跨引擎直接比"通信带宽" | 分子定义不同：profiling 通信段 / rank0 `hccl.Wait` / 单笔 `len` |
| 3 | 缓存命中抬高带宽 | 需逻辑环 / 滑动窗口 / 预取扰动 / dcci 等 |
| 4 | 小包场景用含 `pipe_barrier` 的逐点打点 | 打点开销污染结果；应整窗打点 + 除以 loop_count + 必要时减基线 |
| 5 | 依赖 prof 缓冲上限（64 block）做多核统计 | 会丢数据，需自建统计缓冲 |
| 6 | 轮次间更换 payload / 同 shell 连续跑 baseline 与被测 | 破坏隔离 |
| 7 | 把"源码支持"当作"实机验证" | 报告必须标注设备回执来源 |
| 8 | 自行定义 bus_factor / peak | 必须查唯一表 |

## 9. 与三仓现有口径的映射

| 资产 | 现有口径 | 映射到本规范 |
| --- | --- | --- |
| asc-comm AIV 示例 | `lat` = 仅提交；`bw` = 含 commit + drain；cycles→us @1GHz | `T_submit` / `T_complete` |
| asc-comm AICPU perftest | `cntvct_el0`/`cntfrq_el0` + `WaitForLocalRtsq`，`--drain` 开关 | `T_submit`（drain 关）/ `T_complete`（drain 开） |
| asc-comm `asccomm_api_bench` | Event 计时 + warmup 10 / iterations 20 + `median_5x_min5_v1` + `bandwidth = data_bytes/mean_us×1e-3` | `T_complete` + algbw |
| hccl 主 benchmark | Notify gate + Event；`-s device` 加 16 B 对齐轮；warmup 10 / measured 20（readonly） | `T_complete`（device 模式更纯净） |
| hccl perf_acceptance | Client 五段 + Server 三段；固定 4 KiB；10 轮 ×(1+29+30) | 启动开销分段 + 固定开销基线 |
| shmem perftest | `--metric lat`（plain/qp/defer/submit，quiet 在窗口外）/ `bw` | `T_submit` / `T_complete` |
| shmem `examples/benchmark` | `p2p_runner`：预热 → 起跑同步 → 正式轮 → 结果发布 | 计时边界模板 |
| shmem 方法论 | 双指标（kernel / e2e）、bus_factor 唯一表、peak 决策表、7 段式报告 | 指标与报告规范底座 |

## 10. 冲突与待冻结项

| # | 冲突 | 现状 | 处理 |
| --- | --- | --- | --- |
| 1 | msprof「推荐但暂不支持」 | shmem 方法论内部表述冲突 | 【待冻结】采集方案以实机可用为准，并在报告注明 |
| 2 | 模板用 chrono 计时 vs 标准要求 event 计时 | shmem 模板与标准口径不一致 | 【规范】以标准（event/device 打点）为准 |
| 3 | 版本号不一致 | shmem `VERSION` 1.10.0 vs README v1.9.0 | 【规范】以仓库基线 commit 为准（见 `Distribution/01-repo-baseline.md`） |
| 4 | 内点口径两套 | `median_5x_min5_v1` vs 验收侧 top3/3× 过滤 | 【规范】统一为 `median_5x_min5_v1`；验收侧口径仅作对照 |
| 5 | cycle→us 硬编码 | shmem 多处硬编码 | 【规范】统一从平台读取频率并落盘 |