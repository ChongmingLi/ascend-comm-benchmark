# A5 通算融合通信标定 · 无人值守执行包

此包以 hccl_api_test 的原生集合通信测试为主体，附带已锁定版本的 AscComm 双缓冲样例、SHMEM 端点与 UDMA 源码。包内含 MPICH 4.1.3 源码与 SHMEM 所需 JSON 头文件。执行时无需 Git 仓、网络或 sudo，Python 入口只用标准库，CANN 工具链沿用服务器预装环境。

## 服务器上运行

在 Linux Ascend 950PR/A5 主机上传并解压压缩包，然后运行一次。

```bash
tar -xzf a5-calibration-v1.tar.gz
bash a5-calibration/run.sh /data/bench/a5-run-001
```

结果目录须为新目录，默认会在旁边建立同名的 `.build`，用于私有构建。原始日志与归档留在指定的结果目录。若终端会断开，可用以下方式启动。父目录须已存在且可写。

```bash
nohup bash a5-calibration/run.sh /data/bench/a5-run-001 </dev/null > /data/bench/a5-run-001.launch.log 2>&1 &
```

默认使用物理卡 0–7。每个卡组先核对组内双向 UB 可达，再检查连续三次健康且利用率 ≤5%。队列串行，不主动使用 Alarm 卡。忙碌卡组暂时跳过，其他就绪卡组继续。所有任务和构建均有超时；若最后只余不可用卡组，默认等待 300 秒后输出缺测。若想给整次运行设最长时间，可传 `--budget-hours 12`。临近时间上限会生成带未启动项目的状态表。

### CANN 与基础环境

- 基础环境需要 Linux、Python ≥3.10、Bash、C/C++ 编译器、make、CMake ≥3.19、tar、ldd、timeout、ss，以及与 A5 匹配的驱动和 CANN 开发工具链。这里的“离线”指源码和第三方依赖随包分发，系统基础工具与 CANN 由服务器预装。
- 默认查找已加载的 CANN 和常见安装路径。非标准路径用 `--cann-env /path/to/set_env.sh`。如果机器已预装多套可用 SDK，可用环境变量 `CCU_CANN_ENV`、`AICPU_CANN_ENV`、`ACLNN_CCU_CANN_ENV`、`SHMEM_CANN_ENV` 分别指定。只有一套 SDK 时所有后端尝试这一套，缺少某后端的头文件、符号或硬件能力时，该后端会留下构建或执行失败记录。
- 如果已有兼容的 MPICH，可指定 `MPI_HOME=/path/to/mpich`。否则自动寻找常见 MPICH 前缀，找不到时在 `.build/mpi` 离线编译。AICPU 和 CCU ACLNN 的 OPP 分别安装到私有前缀，同名算子通过独立子进程加载。
- 工作目录请使用无空格的 ASCII 路径，便于原生 Makefile 和 OPP 安装脚本处理。输出路径的父目录含空格时，可用 `--work-dir /data/bench/a5-build-001` 单独指定新工作目录。
- 先核对服务器兼容性时可加 `--profile smoke`。只想生成任务清单时可加 `--plan-only`，此模式无需 NPU。要选部分设备可用 `--devices '0|2|3|5'`，顺序决定 rank 映射，支持 2–8 个物理 ID。

## 默认覆盖

| 实验 | 自动执行内容 |
| --- | --- |
| 四卡基线 | CCU Direct 和 AICPU_TS 的 4 个算子，16 B–256 MiB 共 200 点。每点独立 MPI 作业，保留逐 rank 数据。历史基线把同曲线 25 档放在同一 MPI 任务，复现时应记录这个进程边界差异 |
| 首发与热态 | 四卡 AllGather / AllReduce 的 4 KiB、1 MiB，两个后端，各做首发与热态 5 次。另有双卡 CCU 和 AICPU 的 54 个热态小消息任务 |
| 卡数 × 传输量 | 复用 105 点原计划。扩展 2/4/8 rank 的固定每 rank、固定每 peer 规模，另加 8 卡 4 算子对照 |
| CCU 大包专项 | ACLNN ccu_sched 的 64/128/256 MiB 六组不同顺序配对，Direct 算子对照、384/512/768 MiB 资源探测和 ccu_ms 小包能力验证 |
| GM / UB 端点 | SHMEM MTE 四种方向、五档、两轮 |
| 搬运流水 | AIV UB_MEM 单槽串行与双槽，32 KiB–1 MiB、读写双向分别测试、两轮反序，另测早期 64 B、4 KiB、1 MiB 档位的双槽路径 |
| UDMA | 双 PE 单向 Put 的原生校验及完成/提交对照；四卡 UDMA perftest 扫描每 QP 8 B–256 MiB，覆盖 Put、Get、双向、信号、批次和 1/4 QP |
| 标准 HCCL | 双卡 AllGather / AllReduce 的 4 KiB 锚点、四卡五算子全扫描，并补齐 AICPU 的 ReduceScatter 逐 rank 对照。使用 SDK 随附的 hccl_test，存在源码时尝试自动构建 |

默认范围复跑已有标定和计划中可执行的扩卡补测。真实 Triton 算子内的 AIV 成本仍需目标算子和输入。历史降级门槛与人为争用脚本见源码仓的 `historical/`。自动入口只采各后端已有的时延窗口，要求健康低占用。

## 结果目录

- `plan.json` 记录完整任务清单。运行中查看 `progress.json`，结束后看 `status.csv`。每个计划任务都有一行，状态可为 pass、failed、timeout、unavailable、unsupported、build_failed 或 not_started。`post_window` 保留测后状态，`active_or_unhealthy` 的样本需结合原始快照解读。前后快照无法识别全部时段的争用。
- `builds.json` 和 `logs/` 记录每个后端的构建结果。单个目标失败后，其他算子、后端和实验仍可执行。
- `raw/` 每个任务一个目录，保存真实命令、退出码、快照、原生日志、逐 rank CSV 或 PE 校验回执。由于启动竞争而未达到门槛的首次尝试保留为 `.attempt1`，队列会在其余就绪任务后再尝试一次。
- `results.csv` 汇总通过校验的结果。ACLNN CCU 的原生 rank 0 Wait 指标和新增的逐轮最慢 rank Event 分别保留，勿混为同一列。流水和 UDMA perftest 的逐档值见对应原生 CSV。
- `finished.json` 为结束标记。直接取整个目录，或只下载 `results.tar.gz` 与 `results.tar.gz.sha256`。归档包含原件、清单、汇总和构建日志。编译中间产物留在旁边的工作目录。
- 入口退出码 0 表示流程结束且至少有一个任务通过，完整性以 `status.csv` 为准。无任何任务通过或发生全局错误时退出码为 1，仍输出可复核的记录。

## 维护

源码来自 `revisions.json` 所列的三个固定提交。源码仓的 `vendor/` 保存构建所需的固定源码子集，集合通信源码在打包时注入逐 rank 采样。MPICH 来自 [MPICH 4.1.3 官方源码分发目录](https://www.mpich.org/static/downloads/4.1.3/)。包中的 `SHA256SUMS` 可验证各文件完整性。

在源码仓根目录运行 `python standalone/pack.py out/a5-calibration-v1.tar.gz` 生成上传包。更新源码或脚本后用新的文件名重新打包。
