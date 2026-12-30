# Ascend 通算融合通信标定

面向 Ascend 950PR/A5，对比 CCU Direct、AICPU_TS、标准 HCCL、AIV 和 UDMA 在不同卡数、传输量、搬运端点和流水排布下的启动时延与带宽。默认八卡计划包含 895 个任务，以任务状态、逐 rank 样本和设备快照为复核依据。

## 在已装 CANN 的 A5 上执行

在源码仓根目录准备上传包。打包只读取本检出目录，所需的固定源码和离线依赖随仓提供。

```bash
python3 standalone/pack.py out/a5-calibration-v1.tar.gz
```

把 `out/a5-calibration-v1.tar.gz` 上传到服务器并执行。结果目录由脚本创建。

```bash
tar -xzf a5-calibration-v1.tar.gz
nohup bash ./a5-calibration/run.sh ./a5-calibration-results </dev/null >./a5-calibration.launch.log 2>&1 &
tail -f ./a5-calibration.launch.log
```

入口自动检查 UB 拓扑及设备负载，构建各后端，执行并归档结果。单项失败或超时会记录状态，其他可运行的任务继续。结束后从 `a5-calibration-results/` 取 `results.tar.gz`、校验文件，或直接查看 `status.csv` 和 `raw/`。环境要求、参数和指标口径见 [无人值守运行说明](standalone/README.md)。真实 Triton 算子内的 AIV 开销需要另行提供目标算子和输入。

## 代码与实验入口

| 路径 | 用途 |
| --- | --- |
| [`standalone/`](standalone/) | 离线打包、A5 无人值守入口、后端构建、矩阵和失败隔离 |
| [`bench/`](bench/) | 配置展开、原生结果校验、逐 rank 采样复核、UDMA 与 profiling 摄取、统计及报告 |
| [`remote/`](remote/) | 单项构建和运行、旧服务器的 P0/P1 调度、逐 rank 采样补丁 |
| [`plans/`](plans/) | 逐实验的算子、卡数、传输字节、热身、采样次数和重复数 |
| [`vendor/`](vendor/) | 固定版本的上游源码子集、构建依赖和来源记录 |
| [`historical/`](historical/) | 早期复测与诊断脚本、报告图表生成源码 |
| [`tests/`](tests/) | 本地验证及最小化的原生解析样本 |

单项实验入口见 [标定手册](CALIBRATION.md)。统计和指标实现见 [harness 说明](docs/harness.md)和[测量规范](docs/02-measurement-standard.md)。

## 本地检查

```bash
python3 -m unittest discover -s tests
python3 -m bench plan --config configs/p0_mock.json
```

可在解压后追加 `--plan-only` 核对完整任务清单，或在 A5 上用 `--profile smoke` 做快速验证。
