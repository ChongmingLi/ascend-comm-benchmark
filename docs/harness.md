# bench —— 通算融合通信性能 benchmark harness（P0）

当前多卡入口见 [P0 原生采样与 P1 端点、流水实验](../CALIBRATION.md)。使用 `python -m bench p0` 展开或复核原生任务。原 UDMA、mock 及历史 profiling 入口继续保留。

- 核心目标：`docs/00-core-goal.md`（长期不变）
- 测量规范：`docs/02-measurement-standard.md`
- 实验矩阵：`docs/05-experiment-matrix.md`

## 1. 现状（务必先读）

| 项 | 状态 |
| --- | --- |
| 编排 / 适配 / 采集 / 审计 / 分析 / 报告 全链路 | **已跑通**（mock 适配器，79 项单测通过） |
| UDMA 真实适配器（驱动 shmem `udma_perftest`） | 命令构造与 CSV/stdout 解析已按源码实现，**【待上板验证】**（本机无 Ascend 950 + CANN 9.1.0） |
| 三层计时口径 | `submit` / `complete_async` / `complete_sync` / `complete_batched` / `e2e_process` 全部落盘 |
| 启动开销分段（init/launch/handshake/notify/quiet） | **P0 未实现**；提供 `bench/startup.py` 两点外推做一阶估计 |
| 通算融合重叠率 | **P0 未实现**（需双 frame：`full_op` vs `comm_only`） |
| MC² CCU Direct、AICPU_TS | 独立原生构建，逐轮 rank Event，按设备和任务归档 |
| SHMEM MTE、AIV UB_MEM | 双卡端点与串行/双缓冲对照。见 [实验说明](../CALIBRATION.md) |

## 2. 分层与目录

```
bench/
├── bench/
│   ├── provenance.py     L0 环境与基线（主机/解释器/仓库 commit）
│   ├── sweep.py          L1 规模档位（align_endpoint / generate_data_sizes 规则）
│   ├── cases.py          L1 配置加载与 case 展开
│   ├── runner.py         L1 执行、轮次、隔离
│   ├── adapters/         L2 适配层（base / udma_perftest / mock）
│   ├── timing.py         L3 计时口径定义与可比性判定
│   ├── collect.py        L4 记录 schema、JSONL、manifest
│   ├── stats.py          L5 内点统计 median_5x_min5_v1 + nearest-rank 分位
│   ├── metrics.py        L5 algbw / busbw / utilization / ops（bus_factor 与 peak 唯一表）
│   ├── analyze.py        L5 聚合、拐点与饱和点
│   ├── report.py         L5 CSV + JSON + 7 段式 Markdown
│   ├── startup.py        L5 启动开销两点外推（E2a 辅助）
│   ├── audit.py          L6 门禁（完整性 / 口径一致 / correctness）
│   └── cli.py            命令行
├── configs/              p0_mock.json（本地）/ p0_udma.json（上板）
├── tests/                79 项单测（标准库 unittest）
└── runs/                 每次 run 的产物
```

## 3. 快速开始

```powershell
# 本地链路验证（无需硬件）
python -m unittest discover -s tests -t .
python -m bench plan  --config configs\p0_mock.json
python -m bench run   --config configs\p0_mock.json --runs-root runs
python -m bench audit --run-dir runs\<run_id>

# 上板（Ascend 950 + CANN >= 9.1.0，需先构建 shmem examples）
python -m bench run --config configs\p0_udma.json --runs-root runs
```

`runs/<run_id>_<时间戳>/` 产物：`manifest.json`（环境/策略/计划/状态）、`records.jsonl`（逐条原始记录）、
`audit.json`（门禁结果）、`report.csv`、`summary.json`、`report.md`、`cases/<case_id>/`（上游 CSV 与每 PE 日志）。

## 4. 口径映射（UDMA perftest → 本项目）

| 上游 | 本项目 `timing_scope` | 说明 |
| --- | --- | --- |
| `--metric lat`（`PlainLat/QpLat/DeferLat/SubmitLat`） | `submit` | 接口下发时延，quiet 在窗口外（`README.md:115-119`） |
| `--metric bw --batch 0` | `complete_async` | `loop_count` 次提交 + 末尾一次 quiet（`README.md:96,126-128`） |
| `--metric bw --batch 1` | `complete_sync` | 每次提交后立即 quiet（`README.md:129`） |
| `--metric bw --batch N>1` | `complete_batched` | 按批 defer/submit + 每批 quiet |
| 适配器侧整进程墙钟 | `e2e_process` | 含 init/建链/warmup/全部数据点，**不可与 per-op 横比** |

其他口径要点：
- `size_bytes` = **单 QP** 每次传输字节数（`-e` 语义）；`payload_bytes = DataSize × Blocks`。
- per-op 时延取上游 `CoreMaxTime/us`（= `window_us / loop_count`）。
- 上游 inner warmup **固定 100 次**、不可配置（`shmem/examples/utils/perftest_common_types.h:15`）；
  本项目用 `inner_loop_count`（`--loop-count`）与外层 `repeats` / `outer_warmup_rounds` 控制采样。
- 设备时钟频率由上游换算，本层未采集（记录中 `clock_frequency_known=false`）——正式实验需补 `cycles_per_us`（02 §3）。

## 5. 事实来源（实现依据，均为【事实】）

| 规则 | 来源 |
| --- | --- |
| 档位生成 / 端点对齐 | `hccl_api_test/scripts/analyze_hccl_api_profiling.py:143-144,205,932-963` |
| 内点统计 `median_5x_min5_v1` | `hccl_api_test/scripts/inlier_statistics.py:16-80`；`hccl_api_test/common/inlier_statistics.h:33-62` |
| nearest-rank 分位 | `hccl_api_test/perf_acceptance/aicpu/scripts/analyze.py:20-22` |
| bus_factor 唯一表 / peak 决策表 / 指标公式 | `shmem/.agents/skills/shmem-ops-performance-eval/references/timing-and-metrics-standard.md:171-232` |
| warmup 10 + 统计 40、多 PE 口径 | 同上 `profiling-tools.md:74-81` |
| UDMA perftest 参数与默认值 | `shmem/examples/shmem_perftest/udma_perftest/README.md:64-84` |
| bw/lat 窗口与带宽公式 | 同上 `README.md:92-102,124-136` |
| 每 NPU 一个进程、命令行形态 | 同上 `run.sh:18-20,275-292` |
| CSV 表头 / 文件名 / 仅 prof PE 写 | 同上 `main.cpp:638-670`；`examples/utils/utils.h:173-222` |
| 模式级约束（lat 仅 put/put_value/put_reduce、单 QP 等） | 同上 `run.sh:171-256` |
| 能力边界（256 MiB、QP ≤56、仅 950、无 D2H） | 同上 `README.md:33,88,197,240`；`run.sh:244-256` |

## 6. 记录 schema（`records.jsonl`）

每条记录必含：`run_id, case_id, path, engine, op, dtype, size_bytes, ranks, topology, qp_count,
timing_scope, latency_unit, latency_us, payload_bytes, variant, correctness, clock_source,
stats_policy, percentile_policy, round_index, evidence_uri`；
另含 `inner_warmup_iters / inner_loop_count / cycles_per_us / samples_us / notes / extra`。
环境与 provenance 在 `manifest.json`，通过 `run_id` 关联。
**原始样本 = 每一轮的记录本身**（`samples_us` 预留给单轮多样本的适配器）。

## 7. 配置（JSON，标准库解析）

```jsonc
{
  "run_id": "p0-udma",
  "adapter": "udma_perftest",           // 或 "mock"
  "adapter_options": { "project_root": "...", "gnpus": 2, "loop_count": 40, "...": "..." },
  "measure": { "repeats": 3, "outer_warmup_rounds": 1 },
  "isolation": { "inter_case_sleep_s": 2 },
  "sweep": { "min_bytes": 8, "max_bytes": 268435456, "factor": 2, "operator": "P2P", "ranks": 2 },
  "cases": [{ "path": "UDMA", "op": "put", "dtypes": ["float"], "ranks": [2],
              "qp_counts": [1], "modes": [{"metric": "bw", "batch": 0}] }]
}
```

## 8. 已知限制与下一步

1. **真实路径未上板**：需在 Ascend 950 + CANN ≥ 9.1.0 上跑 `configs/p0_udma.json` 并核对 CSV 解析。
2. `put_value` 的 size 固定为 `sizeof(T)`（忽略 `-e`），需在配置里显式给出对应 size。
3. 启动开销分段、融合重叠率、其他通信方式 adapter 属 P1/P2。
4. 报告中的拐点/饱和点是启发式定义（`bench/analyze.py`），需人工确认。
5. 本工程**不修改** `asc-comm` / `hccl_api_test` / `shmem` 源仓库；只读取并驱动其可执行文件。
