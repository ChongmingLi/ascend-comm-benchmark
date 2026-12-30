# 04 · benchmark 架构设计

> 本文件是**设计建议（推理）**：基于三仓已有资产（见 [03-reusable-assets.md](03-reusable-assets.md)）提出的组装方案，不是仓库结论。
> 设计原则：**不 fork 源仓库**（固定 commit 引用，避免口径漂移），只做"适配 + 编排 + 统一指标 + 证据链"。

## 1. 设计目标与约束

| 目标 | 约束 |
| --- | --- |
| 一套 harness 覆盖 AIV / AICPU_TS / CCU / UDMA / SDMA / MTE / RDMA / SIMT / MC² | 各方式 API 语义差异大 → 必须有适配层隔离差异 |
| 同时回答"规模性能 / 启动开销 / 边界 / 融合收益" | 计时口径必须分层（见 02 §2） |
| 结论可复算、可回溯 | 原始样本 + provenance + 证据审计 |
| 新增通信方式成本低 | 扩展点只落在 adapter 与打点 |

## 2. 分层架构

```
┌─────────────────────────────────────────────────────────────┐
│ L6 门禁层：correctness 先行 / 证据审计 / 不完整 case 不进汇总     │
├─────────────────────────────────────────────────────────────┤
│ L5 分析层：内点统计·分位·busbw/utilization·拐点与饱和点·重叠率·报告 │
├─────────────────────────────────────────────────────────────┤
│ L4 采集与证据层：records.jsonl(schema) · raw samples · manifest │
│                  · rank JSONL · 失败现场导出 · provenance        │
├─────────────────────────────────────────────────────────────┤
│ L3 计时与打点层：T_submit / T_complete / T_e2e · Notify gate   │
│                  · Event · device frame 打点 · 启动开销分段      │
├─────────────────────────────────────────────────────────────┤
│ L2 适配层：每种通信方式一个 adapter（统一 op/内存/同步/打点接口）   │
├─────────────────────────────────────────────────────────────┤
│ L1 编排层：case 矩阵展开 · 档位生成 · 进程模型 · 多机分组          │
├─────────────────────────────────────────────────────────────┤
│ L0 环境与基线层：provenance · 隔离策略 · 基线选择与对比流程         │
└─────────────────────────────────────────────────────────────┘
```

## 3. 各层职责与关键决策

### L0 环境与基线层
- **provenance**：三仓 commit（见 `Distribution/01-repo-baseline.md`）、SoC/设备型号、CANN/driver 版本、clock 频率与来源。
- **隔离**：baseline 与被测**不同 shell / 不同 docker exec**，间隔 ≥30 s；轮次间不换 payload（【事实】，shmem 方法论）。
- **基线**：沿用 `baseline-selection.md` 的硬规则与记录字段；无 baseline 时走 `metric_only` + utilization 达标线。

### L1 编排层
- **case 矩阵**：由配置展开为 `path × op × size × dtype × ranks × topology × mode`。
- **档位生成**：复用唯一权威 `generate_data_sizes`（端点对齐 `R` / `R×512`，16 MiB 分界），保证"跑的档位 = 解析的档位 = CSV 的档位"。
- **进程模型**：可配「每轮独立 MPI 进程」（隔离强、统计可比性待验证）或「单作业 batch」（快、但需记录）；两者都要落盘。
- **多机**：按 host 分组、跨机 `-ipport` 指向 PE0（shmem benchmark 现仅单机，需扩展）。

### L2 适配层（**核心扩展点**）
统一接口（【设计建议（推理）】，参考 shmem `adapter_udma.h` 的 defer/submit/relay/QP 选择）：

```
init(cfg) -> handle
alloc(size, mem_type) -> buf
submit(op, src, dst, len, opts{commit_mode, batch, qp, notify}) -> token
wait(token) / quiet()
sync(kind)                     # barrier / notify / signal
probe(points)                  # device 打点（整窗）
caps() -> {max_len, align, max_sge, qp_range, dtypes, ...}   # 能力矩阵
```

- `caps()` 直接来自各方式的硬约束表（见 01），供编排层自动裁剪非法 case、并生成边界用例。
- 适配层**不得**改变被测路径的语义；所有"加速手段"（批量、延迟 commit、binary cache、replay）必须是**显式参数**，以便做开/关对照。

### L3 计时与打点层
- 三口径计时（`T_submit` / `T_complete` / `T_e2e`）必须可切换且落盘。
- 计时边界模板：Notify gate + start/end Event（gate wait 在 start 之前）；device 模式加 16 B 对齐轮。
- 打点：整窗打点 + 除以 loop_count + 必要时减基线；避免逐点 `pipe_barrier`（会污染小包）。
- 启动开销分段：`init` / `launch` / `handshake` / `notify` / `quiet`（参考 AICPU Client 五段与 Server 三段、CCU 五段）。

### L4 采集与证据层
- 每 case 独立目录 + manifest + 每 rank JSONL + 原始样本；**不完整 case 不进汇总**。
- 失败现场自动导出（`msnpureport -f`，120 s 上限、独立进程组、状态落 `export.json`【运行期产物】）。
- 记录 schema 至少包含 02 §7 的全部字段。

### L5 分析层
- 内点统计 `median_5x_min5_v1` + nearest-rank 分位；多 PE 带宽取平均、延迟取最大；长尾 1.5× 判据。
- 指标：latency（min/median/p95/p99）、algbw、busbw（查唯一 bus_factor 表）、utilization（查 peak 决策表）、ops/s、启动开销分段、重叠率。
- **拐点/饱和点检测**：以 `latency` 与 `bandwidth` 两条曲线交点为候选拐点；饱和点取带宽增量 < X% 的首个档位（X 需在实验中固定并记录）。
- 输出：统一 CSV + JSON + 7 段式报告（沿用 shmem 模板）。

### L6 门禁层
- correctness 未通过 → 性能数据无效（硬规则）。
- 证据审计：manifest/rank 数/样本数一致性；缺项即拒收。
- 报告字段校验：口径、频率、warmup/measure、bus_factor/peak 来源必须存在。

## 4. 数据流

```
配置(实验矩阵) 
   → L1 展开为 case 列表（按 caps() 裁剪）
   → L1 拉起进程/作业（每轮独立或 batch）
   → L2 adapter 执行（submit/quiet/sync）
   → L3 采集三口径计时 + device 打点 + 启动分段
   → L4 落 records.jsonl + raw samples + manifest + 证据
   → L6 审计（correctness / 完整性）
   → L5 统计与指标 → CSV/JSON/图表/报告
   → 结论回写 Distribution/experiments/ 与能力矩阵
```

## 5. 目录布局建议

```
bench/
├── configs/                # 实验矩阵（YAML/JSON）：规模档位、方式、拓扑、模式
├── adapters/               # aiv/ aicpu_ts/ ccu/ udma/ sdma/ mte/ rdma/ simt/ mc2/
├── harness/                # 编排、进程模型、sweep、计时、gate、profiling
├── kernels/                # 被测融合算子（复用 custom_op / transpose_alltoall 模板）
├── collect/                # records schema、manifest、evidence、失败导出
├── analyze/                # 统计、指标、拐点、重叠率、报告渲染
├── capability/             # 机器可读能力矩阵（由 01 的约束表转写）
└── runs/<ts>_<case>/       # 原始产物（records.jsonl / raw samples / report）
```

## 6. 扩展点

| 新增什么 | 需要改哪里 | 不需要改 |
| --- | --- | --- |
| 新通信方式 | 新增 adapter（+ `caps()` + 打点） | 编排、采集、分析、报告 |
| 新指标 | 在 metric registry 注册公式与依赖字段 | 适配层、采集 schema（只需加字段） |
| 新融合形态 | 新增 kernel 模板 + 双 frame 开关 | 计时、采集、分析 |
| 新规模策略 | 档位生成器配置 | 其余全部 |

## 7. 与源仓库的关系

- **不修改、不 fork** 三仓；通过固定 commit 引用（见 `Distribution/01-repo-baseline.md`）。
- 允许**复制**单个小模块（如 `inlier_statistics`、档位生成器）到 `bench/`，但必须保留原始路径与 commit 注释，便于回溯。
- 上游更新后，需重新核对口径是否漂移（尤其 cycle→us、bus_factor/peak 表、warmup/统计次数）。

## 8. 里程碑（建议）

| 阶段 | 目标 | 判定 |
| --- | --- | --- |
| **P0 最小可跑** | 1 条路径（建议 UDMA 或 MC²）跑通规模曲线 + 三口径 + 落盘 | 能产出可复算的 CSV/报告 |
| **P1 全方式** | 接入 AIV / AICPU_TS / CCU / UDMA / SDMA / RDMA；统一 CSV；补 busbw 与启动开销分段 | 同一张表可横比（口径已归一） |
| **P2 融合** | 双 frame（`full_op` / `comm_only`）与重叠率 | 能给出各融合形态的隐藏比例 |
| **P3 边界** | 约束表 → 机器可读能力矩阵 + 边界用例；跨机编排 | 边界用例全覆盖且有报错码记录 |
| **P4 结论** | 性能边界与选型规则 | 回答 00-core-goal §3 的 Q1–Q5 |