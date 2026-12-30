# HCCL API Test

[English](README_en.md) | 简体中文

## 首次运行：先测一个数据点

适用于单机 8 卡 A5/950。先安装配套的 `ascend-cann-toolkit`、`ascend-cann-950-ops`，
并 source 该安装环境的 `set_env.sh`；MPI 安装完成后，将其根目录设置一次：

```bash
cd /path/to/hccl_api_test
export MPI_HOME=/usr/local/mpich  # 替换为实际 MPI 安装目录
bash run_benchmark_aicpu.sh --mode api --ops allgather -d fp16 \
  -n 8 -p 8 -b 4K -e 4K
```

脚本自动编译并安装 AICPU 自定义算子、编译测试程序、执行正确性与性能测试、采集和解析
Profiling。最终 `benchmark_时间戳.csv` 和同名归档目录保存在执行命令时的当前目录。
普通运行会执行自定义算子的编译和安装，并正常构建测试程序。
重复运行时可显式添加 `--skip-build`，复用已安装的自动选算包和已有测试二进制；
`--rebuild` 可强制重建测试程序。

工具优先沿用已 source 的 `ASCEND_HOME_PATH`，其次使用 `ASCEND_CANN_PACKAGE_PATH`。
MPI 可通过 `MPI_HOME` 或 `MPI_PATH` 设置，命令行 `--mpich-dir` 可覆盖。
完整范围测试见 [Benchmark 指南](docs/zh/benchmark.md#快速使用)；
CCU 使用 `run_benchmark_ccu.sh`，还需要拓扑文件和 `msprof`，见 [CCU 使用说明](docs/zh/ccu_algorithm_support.md)。

CCU 的 `--comm-only` 在完整插针覆盖率达到 50% 时正常展示；25%～50% 且至少有 10 个
完整样本时提示低覆盖，不补采。其他点最多单点复跑 3 次，保留完整样本数最多的整组 API
结果。仍不足时，最终 CSV 的五段列留空，有效常规性能保留，不单独判败。
`--no-retry` 可禁用补采。各数据点和探针补采均保留预热轮数，不额外等待固定 10 秒，
详见 [CCU 插针范围批跑](docs/zh/benchmark.md#ccu-插针范围批跑)。

指定算法时，使用配套运行库支持的外部配置，并用单引号保护方括号：

```bash
# AICPU AllGather：8 卡、FP16、4 KiB，运行时构建并安装自定义算子
bash run_benchmark_aicpu.sh --mode api --ops allgather -d fp16 \
  -n 8 -p 8 -b 4K -e 4K --alg 'sole[mesh]'

# AICPU AllReduce：选择 one-shot；two-shot 用 'sole[mesh.two_shot]'
bash run_benchmark_aicpu.sh --mode api --ops allreduce -d fp16 \
  -n 8 -p 8 -b 4K -e 4K --alg 'sole[mesh.one_shot]'
```

配置是否适用于当前算子、引擎、数据类型和拓扑由配套运行库决定；运行成功也可能发生选算回退。
不要把 AllGather 的 `sole[mesh]` 直接当作 AICPU AllReduce 配置。
使用 `--alg` 后，性能 CSV 旁会生成 `benchmark_时间戳.algorithm_verification.json/.csv`，
分别记录请求配置、日志中的实际执行器及确认状态。`UNCONFIRMED` 表示证据不足，不能将本次性能归为指定算法已命中。
`--alg` 运行时构建并安装对应算子包，与 `--skip-build` 互斥；详见[算法选择](docs/zh/benchmark.md#构建复用与算法选择)。

### AICPU 仅测通信诊断模式

`bash run_benchmark_aicpu.sh --mode api --comm-only`（或 `--mode all`）会重新构建
API 算子，以 `Prepare<false> → 等待500万SystemCycle → Commit → Wait → Finalize`
为任务展开预留时间。默认关闭，HCCL行为不变；可与单算子 `--alg` 组合。
该模式的打屏 Device 耗时包含人为延迟，不能作为通信性能结果。
解析结果的 API 展开和 Kernel 耗时为 `NA`，通信耗时/带宽仍来自原始 Profiling。
固定延迟不是展开完成回执，必须上板验证，不能宣称已完全对齐 HCCL。
安装包与归档记录模式，`--skip-build` 仅允许复用匹配包；普通与仅测通信结果不得混合。
详见[Benchmark指南](docs/zh/benchmark.md#仅测通信诊断模式comm-only)。

**🔥Latest News**

v0.5.0～v0.8.0 于 2026/10/13 集中发布；下列日期为对应代码截至日期。
完整变更范围、提交基线与验证边界见[发行说明](docs/zh/releases.md)。

- [2026/10/27] **通信 API 接口与 Server 开销测试（perf-acceptance）**
  - 新增 `perf_acceptance/aicpu/suite.py`，测量 Client 接口调用及 Server 初始化、消息接收解析、任务展开与提交开销，不以算法实际通信完成时间作为被测指标。
  - 支持五类原语、AIC/AIV 发起、Server 数据量扫描与热态 cache miss/hit 对照，自动导出 CSV 和 Excel；配置、执行及统计口径见[执行指导](perf_acceptance/aicpu/docs/SUITE.md)。

- [2026/10/15] **v0.9.0 — 计量迭代 device 双流 gate 同步**
  - 测试二进制新增 `-s/--sync <device|mpi>`（默认 `mpi` 与历史行为逐字一致）；`device` 模式由控制流同算子 tiny 对齐轮放行 gate，消除 Host 提交离散与 H2D 断流进入计时区间的风险。对齐轮走算子自身构建路径，不写死算子。
  - `run_benchmark_ccu.sh`/`run_benchmark_aicpu.sh` 新增 `--sync`（仅传 API 路径），模式写入 `case_status.txt`；两个解析器按 `[对齐, 被测]` 位置配对剔除对齐 launcher/kernel 与算法日志记录，支持 `--sync <device|mpi|auto>`。打屏与 CSV 口径不变。

- [2026/10/13] **v0.8.0 — 跨机自动构建与部署**
  - AICPU 跨机 Benchmark 默认由启动节点编译一次，通过 SSH/rsync 分发自定义算子 `.run` 包及可执行文件，远端自动安装，无需逐机编译或强制 `--skip-build`。
  - 安装前加载远端 CANN 环境并显式指定安装根目录；增加环境/依赖指纹、SHA256 校验、部署锁、备份及逐节点日志。
  - 支持跨机重建时使用 `--alg`；`--skip-build` 保持仅复用语义。31 项本地模拟测试通过，真实多节点安装和 NPU 验证待完成。

- [2026/10/09] **v0.7.0 — AICPU Benchmark dtype 与归约参数扩展**
  - `run_benchmark_aicpu.sh --dtypes` 新增 `int64`、`uint64`、`fp64`，HCCL 路径也允许选择 `bf16`。
  - 新增 `--op sum|prod|max|min`，用于 AllReduce/ReduceScatter，并分别转换为 API 的 `-o` 和 HCCL Test 的 `-r`。
  - 同步调整 BF16 参数转换、汇总完整性与偏差检查；具体算子/dtype/归约组合仍以目标 CANN、算子包及算法支持为准。

- [2026/09/28] **v0.6.0 — MC2 AICPU 直调与 cycle 延迟诊断**
  - 新增独立的 `mc2_aicpu_direct_bench/` 和 `run_benchmark_mc2_aicpu_direct.sh`，通过 `Mc2AcquireCcResCtx`、`Mc2CcKernelLaunch` 测量单机 MC2 AICPU 直调路径。
  - 覆盖五类集合通信，复用原始 Profiling 分段解析并区分直调与 aclnn 路径；需匹配的 CANN 直调接口及 server。
  - `--comm-only` 的 Commit 前延迟由 500 万次 Nop 改为等待 5,000,000 个 SystemCycle；这是本地诊断延迟，不是跨 Rank barrier 或展开完成回执。

- [2026/10/15] **MC2 CCU direct 对照路径**
  - 新增 `mc2_ccu_direct_bench/` 与 `run_benchmark_mc2_ccu_direct.sh`，参考 asc-comm `ccu_builtin` 样例实现 `CCU_SCHED` 直发路径。
  - 支持 `CheckOpResSufficient`、显式 `sole[mesh]` 算法、单 client stream gate 和 `Mc2CcKernelLaunch(nullptr, ...)`。
  - CCU 解析器新增 `--api-launch-mode mc2_ccu_direct`，client kernel 按 warmup+measured 解析，算法/资源记录按每档一次匹配。

- [2026/09/23] **v0.5.0 — Profiling 可靠性与通信诊断**
  - 修复 MC2 OpInfo 导致的 HCCL/API 路径误判、跨分片 AICPU 记录拼接，以及非零可见设备编号与 MPI global Rank 的关联。
  - CCU 解析采用 LoopGroup 事件边界，合并同一 connection_id 的拆分 CCU_LAUNCH；修复多机 HCCL 算法采集范围和 CCU 日志线程过滤。
  - 新增 AICPU `--comm-only`、模式归档与通信差距分析脚本；CCU CSV 指标口径随 LoopGroup 解析调整，升级时需同步下游读表逻辑。
  - 显式保留 HCOMM/HCCL 链接依赖；重复调用间恢复输入，避免 in-place 归约累积污染结果。

- [2026/08/31] **v0.4.0**
  - 新增独立的 `run_benchmark_ccu.sh`，支持 `ccu_sched`/`ccu_ms` 模式下的 HCCL/API 性能采集、构建归档、异常检测与可选重跑。
  - 新增 `scripts/analyze_hccl_ccu_profiling.py`，支持导出并解析 CCU Profiling，统计通信耗时、带宽、启动偏差和 CCU 算法等结果。
  - CCU 自定义算子支持自动编译安装、`--alg` 强制算法和 `--skip-build` 产物复用，并新增 CCU 算法支持说明。
  - AICPU 与 CCU 继续使用独立 Benchmark 入口；两者复用同名算子和 `customize` vendor，切换模式时需安装对应自定义算子包，不应在同一 OPP 环境中并行执行。

- [2026/08/19] **v0.3.0**
  - `run_benchmark_aicpu.sh` 和 `collect_hccl_algorithms.py` 新增 `--hostfile`，并采用与 `hccl_test` 一致的 `-n <总Rank数> -p <每节点NPU数>`，支持两机 16 Rank 等多机场景。
  - 多机采集按节点隔离日志和原始 Profiling，并通过 MPI 全局 Rank 清单解析重复的本地 Device ID/PID。
  - Benchmark 支持通过SSH/rsync自动汇聚节点本地采集，Profiling解析器支持`--additional-root`直接合并多个离线归档。
  - 当时跨机 Benchmark 要求 `--skip-build`、禁用 `--alg`（当前已支持自动部署），并移除不再需要的 `--topo-file`/`HCCL_TOPO_FILE_PATH` 配置。

- [2026/08/18] **v0.2.0**
  - 新增 `scripts/collect_hccl_algorithms.py`，支持自动编译并运行 HCCL Test，采集各数据量实际使用的通信算法。
  - 支持通过 `--ops` 选择单个或多个算子，并通过 `-a aicpu_ts|ccu_sched` 分别采集 AICPU 或 CCU 调度路径。
  - 基于各 Rank 的最终 `GetAlgExec` Debug 日志进行一致性校验，并输出独立的算法汇总 CSV。

- [2026/08/08] **v0.1.0**
  - AICPU Benchmark 新增自定义算子的自动编译和安装。
  - Benchmark 脚本更名为 `run_benchmark_aicpu.sh`，新增 `--skip-build` 复用检查。
  - 新增 `--alg`，支持为单个 API 算子指定通信算法。

HCCL API Test 是面向昇腾 AI 处理器通信高阶 API 自定义算子的轻量性能与正确性测试工具。工具使用 MPI 拉起多进程，通过 aclnn V3 接口执行集合通信，自行生成输入和期望结果，并使用 Notify gate 与 ACL Event 统计不含 Host ACLNN 下发空档的严格 Device 时间。

本工具参考 HCCL Test 的类结构、命令行参数、数据量语义和 MPI 使用方式，但不依赖 `main.py`、PyTorch、`case_info/*.json`、输入输出文件或 `RANK_TABLE_FILE`。自定义算子工程默认构建目标为 `ascend950`（A5）；使用 `run_benchmark_ccu.sh --soc a6` 可切换到 `ascend960dt`（A6）。

详细安装、执行、参数和问题处理说明请参见[HCCL API Test 用户指南](docs/zh/README.md)。

## 通信 API 接口与 Server 开销测试

`perf-acceptance` 用于测量通信 API 的软件开销。A5/950 单机 AICPU_TS 的入口为 [`perf_acceptance/aicpu/suite.py`](perf_acceptance/aicpu/suite.py)；CCU_SCHED 的 Client、Host 和 Server 测试见 [CCU 开销测试说明](perf_acceptance/ccu/README.md)，需要包含配套 Query、Host 探针和 KFC 标记的安装包。

| 测试对象 | 指标与计时范围 |
|---|---|
| Client | `Init`、`Prepare`、`Commit`、`Wait`、`Finalize` 接口调用耗时；Wait 在 Query 确认通信完成后计时，Finalize 使用异步调用 |
| Server | `init`：Server 初始化；`msg_parse`：消息接收与解析；`sq_expand`：算法任务展开及提交，不等待算法实际通信完成 |

支持 AllGather、ReduceScatter、AllReduce、AlltoAll 和 AlltoAllV。Client 固定4KiB，支持AIC/AIV；Server支持数据量扫描和按原语指定算法。`init`、`msg_parse` 使用热态cache hit结果，`sq_expand` 分别统计热态miss/hit。清缓存、数据校验和实际通信完成等待位于对应计时区间之外。

已 source CANN 环境并设置 MPI 后可直接运行；构建和采样选项位于
`perf_acceptance/aicpu/suite_config.json`。可用 `--cann-env`、`--mpi-root` 显式切换环境：

```bash
cd perf_acceptance/aicpu
python3 -m pip install -r scripts/requirements.txt
python3 suite.py --dry-run
python3 suite.py --mode client,server --ops ag,rs,ar,a2a,a2av
```

默认Client由AIC发起、Server由AIV发起，8卡、4KiB、10轮。结果包含 `summary.csv`、`summary.json` 和 `aicpu_benchmark.xlsx`。Client分位数来自单次接口调用；Server分位数来自每卡每轮30次执行均值（默认80个值），不是单次执行尾延迟。测试报告测量结果，不自动判定性能门限是否通过。

环境要求和参数见[执行指导](perf_acceptance/aicpu/docs/SUITE.md)，计时边界和统计定义见[测试方法](perf_acceptance/aicpu/docs/METHODOLOGY.md)。

## 目录结构

```text
hccl_api_test/
├── perf_acceptance/                       # 通信 API 接口与 Server 开销测试
│   ├── aicpu/                             # AICPU测试入口、配置、实现和文档
│   └── ccu/                               # CCU接口、Host及Server开销测试
├── Makefile                               # 编译 5 个独立测试二进制
├── run_benchmark_aicpu.sh                 # AICPU Benchmark 批跑、构建、归档、解析和异常重跑
├── run_benchmark_mc2_aicpu_direct.sh                   # MC2 直发路径批跑、归档和解析（单机）
├── run_benchmark_mc2_ccu_direct.sh                    # MC2 CCU 直发路径批跑、归档和解析（单机）
├── hostfile                               # MPICH 多机 Hostfile 模板
├── common/
│   └── hccl_api_test_common.h             # 公共数据结构、基类和辅助函数声明
├── src/
│   └── hccl_api_test.cc                   # 参数、MPI/ACL/HCCL、校验、计时和 Profiling
├── scripts/
│   ├── analyze_hccl_api_profiling.py      # HCCL/API Profiling 分段与 API 算法解析
│   └── collect_hccl_algorithms.py         # 编译 hccl_test 并采集各数据量的 HCCL 算法
├── opbase_test/
│   ├── hccl_allgather_test.{h,cc}         # AllGather
│   ├── hccl_allreduce_test.{h,cc}         # AllReduce
│   ├── hccl_reducescatter_test.{h,cc}     # ReduceScatter
│   ├── hccl_alltoall_test.{h,cc}          # AllToAll
│   └── hccl_alltoallv_test.{h,cc}         # 等量 split 的 AllToAllV
├── custom_op_aicpu/                       # AICPU_TS、AIC0-only 自定义算子工程
├── custom_op_ccu/                         # CCU_MS/CCU_SCHED、AIC0-only 自定义算子工程
├── mc2_aicpu_direct_bench/                             # MC2 直发（Mc2AcquireCcResCtx/Mc2CcKernelLaunch）Benchmark 工程
├── mc2_ccu_direct_bench/                               # MC2 CCU 直发（CCU_SCHED）Benchmark 工程
└── docs/zh/                               # 中文用户指南
```

## 架构设计

### 类继承体系

HCCL API Test 延续 HCCL Test 的三层职责划分：

```text
HcclTest（公共基础层）
├── 参数对应的数据量遍历与对齐
├── CaseShape/CaseResources 生命周期
├── get_buff_size() 公共入口
└── 算子相关虚函数
    │
    └── HcclOpBaseTest（算子通用层）
        ├── 输入初始化与结果校验
        ├── executor/workspace 准备
        ├── warmup/benchmark 循环
        └── Device 计时与结果输出
            │
            ├── HcclOpBaseAllgatherTest
            ├── HcclOpBaseAllreduceTest
            ├── HcclOpBaseReducescatterTest
            ├── HcclOpBaseAlltoallTest
            └── HcclOpBaseAlltoallvTest
```

- `HcclTest` 管理当前数据量、dtype、shape 和资源，定义算子需要实现的数据量、内存布局和 aclnn 调用接口。
- `HcclOpBaseTest` 实现所有算子共用的输入准备、executor 初始化、预热、计时、校验和输出流程。
- 具体算子类只负责本算子的 shape、workspace 查询、aclnn 执行和期望结果生成。

### 工厂模式与多二进制架构

每个算子 `.cc` 都实现同名工厂函数 `init_opbase_ptr()` 和 `delete_opbase_ptr()`。公共入口只调用工厂函数，不包含按算子名分支；最终链接的算子文件决定创建哪个测试类。

Makefile 为每个算子生成独立二进制：

```text
bin/all_gather_test
bin/all_reduce_test
bin/reduce_scatter_test
bin/alltoall_test
bin/alltoallv_test
```

### 模块职责

| 模块 | 核心职责 |
|---|---|
| `src/hccl_api_test.cc` | 命令行解析、设备映射、MPI/ACL/HCCL 生命周期、Profiling、公共资源管理、校验和性能输出 |
| `common/hccl_api_test_common.h` | `Options`、`RuntimeContext`、`CaseShape`、`CaseResources`、`HcclTest` 和 `HcclOpBaseTest` 接口 |
| `opbase_test/` | 每个算子的 shape、send/recv 大小、GetWorkspaceSize、aclnn 调用和期望结果 |
| `custom_op_aicpu/` | 生成 AICPU KFC server task，通信引擎固定为 `AICPU_TS` |
| `custom_op_ccu/` | 生成 CCU 与唯一 AIC task 的 fusion task，支持 `CCU_MS` 和 `CCU_SCHED` |

### 整体执行流程

```mermaid
flowchart TD
    A["MPI_Init"] --> B["init_opbase_ptr 创建算子测试实例"]
    B --> C["解析并校验命令行参数"]
    C --> D["选择当前 rank 对应的 Device"]
    D --> E["aclInit / SetDevice / 创建 Stream、Notify 与 Event"]
    E --> F["按需启动 ACL Profiling"]
    F --> G["广播 HcclRootInfo 并创建 HCCL communicator"]
    G --> H["opbase_test_by_data_size 遍历数据量"]
    H --> I["销毁 communicator、Profiling、ACL 和 MPI 资源"]
```

### HCCL 通信域构建

rank 0 调用 `HcclGetRootInfo()`，再通过 `MPI_Bcast` 将 root info 同步给所有 rank。每个进程设置 `HcclCommConfig.hcclWorldRankID`，并按 `-a` 选择通信展开模式：

| `-a` 参数 | communicator 展开模式 | 配套自定义算子 |
|---|---|---|
| `aicpu_ts`（默认） | `AICPU_TS` | `custom_op_aicpu` |
| `ccu_ms` | `CCU_MS` | `custom_op_ccu` |
| `ccu_sched` | `CCU_SCHED` | `custom_op_ccu` |

`aicpu` 是 `aicpu_ts` 的兼容别名，`ccu` 是 `ccu_sched` 的兼容别名。创建 communicator 后，工具通过 `HcclGetCommName()` 获取 aclnn 自定义算子所需的通信域名称。

一条命令从初始化到退出只创建一个 communicator，所有数据量共同复用该通信域和 `comm_name`。每档数据量完成后，工具释放该档 Tensor、executor 和 ACLNN workspace，再通过 `MPI_Allreduce` 汇总各 rank 状态。数据量边界协调位于 ACL Event 计时区间之外，不进入 `mean_time`。

### 单次数据量测试流程

```mermaid
flowchart TD
    A["get_buff_size 计算元素数、shape 和 send/recv 大小"] --> B["创建输入/输出 Tensor"]
    B --> C["构造本地期望结果所需的数据"]
    C --> D["按 accelerator 准备 executor"]
    D --> E["CCU_SCHED 每档一个 repeatable executor；其他模式每轮一个 single-use executor"]
    E --> F["全 rank 确认一阶段准备成功"]
    F --> W["warmup：调用一次二阶段，不计时"]
    W --> D
    F --> G["measured：下发 Notify wait、start Event、二阶段和 end Event"]
    G --> H["MPI 确认全部 rank 已提交后由 control stream Record Notify 放行"]
    H --> I["有限超时同步主 Stream，保存 rank 0 耗时并聚合 rank max/min"]
    I --> K["结果校验与跨 rank 汇总"]
    K --> L["计算并输出 Device 耗时与带宽"]
    L --> M["销毁本数据量的 Tensor 和 workspace"]
```

`ccu_sched` 每档数据量调用一次 `aclnn*GetWorkspaceSize()`，将 executor 标记为 repeatable 后用于该档全部 warmup 和 measured iteration；进入下一档前销毁 executor，但继续复用 communicator 及其 EngineCtx 算法资源。其他模式保持每轮一次一阶段和一次二阶段的 single-use executor 语义。所有一阶段 Host 调用和 executor 准备同步都位于 ACL Event 计时区间之外。

### 数据校验

- AllReduce 和 ReduceScatter 的输入统一初始化为 `1`，期望结果按 `sum/prod/max/min` 计算。
- AllGather、AllToAll 和 AllToAllV 的每个 rank 使用 `(rank % 31) + 1` 初始化输入，期望结果按 source rank 顺序拼接。
- `hif8` 和 3 种 fp8 dtype 当前使用全 0 输入；其他 dtype 使用对应标量编码。
- `-c 1` 进行逐字节校验并只输出汇总；`-c 2` 额外打印前 16 个不一致字节；`-c 0` 跳过 Device-to-Host 拷贝和校验。
- 所有 rank 的校验状态通过 `MPI_Allreduce` 汇总，任一 rank 失败都会使当前用例失败。

固定输入和逐字节比较用于基础 smoke check，并不覆盖所有数值模式；等量 AllToAllV 也不验证任意 split Tensor 语义。完整边界参见[规格约束](docs/zh/restrictions.md)。

### 性能计量与 Profiling

- 默认计时为严格 `device` 模式；`-t 0` 仅作为兼容写法保留：每个正式迭代先在主 Stream 下发 Notify wait，再下发 start event、一个完整 custom op 和 end event。全部 rank 完成 Host 提交后，各自通过 control stream Record Notify 统一放行。Notify wait 位于 start event 之前，因此 Host ACLNN 下发、MPI 协调和 gate 等待均不进入 Event 区间；AICPU attached stream 和 CCU fusion task 都受同一 gate 控制。工具不提供其他计时模式。
- `-s/--sync <device|mpi>` 选择计量迭代的 rank 同步方式，默认 `mpi` 保持上述既有流程。`device` 与 `mpi` 的唯一差异是放行机制：`mpi` 在 allreduce 确认全 rank 提交后由 host 直接 Record Notify 放行；`device` 先在控制流执行同算子 tiny 对齐轮（独立资源集、repeatable executor，完成点即各 rank 对齐点）再 Record Notify 放行——gate 打开时三命令必已全部在队，背靠背执行、零 Host 介入，消除 H2D 下发断流与 Host 提交离散进入 Event 区间的风险。失败传播与每迭代 max/min 离散统计两模式完全一致。计时窗口与打屏口径不变；仅 API 路径二进制生效，HCCL 基线为外部标准工具不受影响。
- 每个正式迭代使用global rank 0的本地计时：有内核Wait报告时取Wait，无报告时取整算子Event。`mean_time(us)`保留原始均值，`内点均值(us)`剔除超过中位数5倍的样本后求均值；样本不足5个或中位数不大于0时不剔除。带宽使用内点均值，框架耗时使用同一组轮次的Event减Wait。nearest-rank `p50_time/p95_time`及`mean_rank_spread`保留原始样本的统计方式；spread是同轮各rank的持续时间离散度，不是绝对启动时间差。
- `--device-timeout-ms` 为 Device gate 与 Stream 同步提供正整数超时，默认 `60000`。任一 rank 在 measured gate、提交、放行或同步阶段失败时，已进入 gate 的 rank 会尽力再次放行，随后直接 `MPI_Abort`，不进入可能阻塞的 communicator/Stream 常规清理；不会静默回退到旧计时口径。
- `HCCL_TEST_PROFILING=1` 仅控制 `aclprofInit/CreateConfig/Start` 等性能数据采集流程；关闭 Profiling 后 Device 计时仍然生效。
- 当前源码固定使用 `ACL_PROF_TASK_TIME` 采集 Level-1 Task Time，与 `hccl_test` 保持一致。仓库解析器直接读取原始 `aicpu.data` 和 `stars_soc.data`，Level 0/1 均使用同一套原始任务边界，不需要先执行 `msprof --export`。
- `HCCL_TEST_PROFILING_PATH` 仅在开启 Profiling 时指定采集目录，默认值为 `/var/log/npu/profiling`。

API bench打屏使用Rank 0的`内点均值(us)`及对应的`alg_bandwidth(GB/s)`，原始均值仍保留供对照。AICPU分析报告的通信列继续使用profiling通信阶段的内点均值，CCU分析报告取bench的Wait内点均值；二者没有互换计时范围。原始数据及剔除数量见分析目录中的`inlier_statistics.json`。HCCL对照程序独立，其现有均值和带宽保持原值；横向比较时须保持profiling、日志配置及统计规则一致。

仓库提供 `scripts/analyze_hccl_api_profiling.py`：HCCL 通信耗时和带宽取自同目录的 `prof_hccl.txt`；HCCL 每轮首通信任务和 API `*Mc2AicpuKernel` 的开始时间经 Device-to-wall-clock 映射后用于启动偏差统计。单机保持原有全 Rank p95/max 口径；跨机时原列改为每轮最差节点内 Rank 偏差，并新增减去同次 MPI 批跑节点间有符号中位基线后的跨节点启动残差 p95/max。API 原始 Profiling 还用于拆分头开销、任务展开、通信和尾开销，并统计 `*Mc2AicpuKernel` 的平均时长。输入根目录同时包含运行日志时，脚本会解析各数据量实际使用的 API 算法；不再统计 HCCL 算法。解析结果用于性能归因，不替代打屏 benchmark，也不要求各分段简单求和后等于 `mean_time`。详细用法参见 [Profiling 分阶段耗时解析](docs/zh/profiling_analysis.md)。

### MC2 直发路径 Benchmark

`mc2_aicpu_direct_bench/` 是独立于 aclnn 自定义算子的第二条 API 采集路径，直接调用
CANN 包的 `Mc2AcquireCcResCtx` 申请通信资源、`Mc2CcKernelLaunch`
下发 AICPU KFC server（`Mc2ServerKernel`），Device 侧由 AIV 纯通信 client
kernel 完成 `InitSocState → InitV2 → Op<true> → Wait → SyncAll → Finalize → PipeBarrier`。
它用于测量该直发流程下的 `api头开销`、`api展开耗时`、`api通信耗时`、`api通信带宽`、
`api尾开销` 和 `api kernel耗时`。

```shell
source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
cd mc2_aicpu_direct_bench && bash build.sh --mpi-home /usr/local/mpi/mpich && cd ..

bash run_benchmark_mc2_aicpu_direct.sh -n 8 -p 8 -b 16 -e 32M -f 2 -d fp16 \
  --mpich-dir /usr/local/mpi/mpich
```

解析必须显式声明采集方式，否则 `api算法` 会因日志条数不符而留空：

```shell
python3 scripts/analyze_hccl_api_profiling.py <采集目录> \
  -p 8 -b 16 -e 32M -f 2 -w 10 -n 20 \
  --api-launch-mode mc2_aicpu_direct --output <输出目录>
```

直发路径每档数据量只调用一次 `Mc2AcquireCcResCtx`，因此每档只有一条
`[MC2_ALG_INFO]`；`--api-launch-mode mc2_aicpu_direct` 按该期望校验，`aclnn`
（默认）仍按每次调用一条校验。两条路径的发起核类型不同（AIC0-only vs AIV），
且直发路径的算法不随数据量变化，结果不得与 aclnn 基线混用。
前置条件、审计项和已知限制参见
[MC2 直发路径性能测试方案](docs/zh/mc2_aicpu_direct_benchmark.md)。

### HCCL Debug 算法采集

`scripts/collect_hccl_algorithms.py` 是独立于 Benchmark 和 Profiling
解析器的 HCCL 算法采集工具。它自动编译选中的 `hccl_test` 二进制，固定以
`-w 0 -n 1 -c 1` 和 Debug 日志级别执行，再从每个 Rank 中带 `dataSize` 的
最终算法选择日志校验并提取实际执行器名称。单机校验全部 Rank；跨机只校验
启动节点的本地 Rank，不要求汇聚远端日志。采集时关闭 Profiling，不需要
`msprof --export`，也不会给 Benchmark 汇总表恢复 `hccl算法` 列。

解析同时支持 `debug` plog 中的普通选择记录，以及 `run` plog 中带
`[HCCL_ALG]` 前缀的记录。进程归属以 plog 文件名中的 PID 为准，兼容工作线程
的 TID；`commName` 以 `_negotiation` 结尾的协商通信记录不参与算法校验。

不带参数时，工具使用 8 卡、FP16、16 Bytes～1 GiB、factor 2、
`aicpu_ts`，并依次执行五类算子：

```shell
python3 scripts/collect_hccl_algorithms.py
```

也可以只选择一个或多个算子，并覆盖与 `hccl_test` 同义的参数：

```shell
python3 scripts/collect_hccl_algorithms.py \
  --ops allgather,allreduce \
  -n 4 -p 4 -b 16 -e 64M -f 2 -d int8 -a aicpu_ts \
  --mpich-dir /usr/local/mpi/mpich
```

两机各 8 NPU 时，`-n 16` 表示总 Rank 数，`-p 8` 原样传给测试程序：

```shell
python3 scripts/collect_hccl_algorithms.py \
  -n 16 -p 8 --hostfile ./hostfile
```

跨机采集前同样需要关闭防火墙、配置SSH免密登录，并在所有节点设置正确的
`HCCL_SOCKET_IFNAME`；脚本和`hccl_test`二进制必须能从相同绝对路径访问。
跨机日志中的 `nRanks` 仍必须等于 `-n` 指定的通信域总 Rank 数，但算法记录数
只要求覆盖启动节点的 `0..p-1`；远端节点产生的日志不会参与算法解析。

`--ops` 支持 `allgather`、`reducescatter`、`allreduce`、`alltoall` 和
`alltoallv`，大小写不敏感，重复项只执行一次；`-b/-e` 支持 `K/M/G`
后缀。HCCL Test 路径优先读取
`HCCL_TEST_DIR`，否则使用 `${ASCEND_HOME_PATH}/tools/hccl_test`。
MPI 按 `--mpich-dir`、`MPI_HOME`、`MPI_PATH` 的顺序选择；均未指定时，优先使用
已安装的 `/usr/local/mpich`，其次 `/usr/local/mpi/mpich`，否则采用 `/usr/local/mpich`。
脚本会据此设置 `MPI_HOME`、`MPI_PATH`，
并将所选 MPI 的 `bin`、`lib` 分别前置到 `PATH`、`LD_LIBRARY_PATH`。

工具在调用目录生成 `hccl_algorithm_<timestamp>/` 采集归档和同名 CSV。
CSV 表头为：

```text
算子类型,数据类型,数据量,卡数,hccl算法
```

测试进程退出后，日志未完整时默认最多等待 10 秒并重试解析，不会重新运行
NPU 测试。可用 `--log-wait-seconds 30` 延长等待，设为 `0` 则只解析一次。
只有同一数据量的正式执行/校验调用以及解析范围内全部 Rank 的算法均一致时
才填写算法；等待超时后仍无法确认或算法不一致时，单元格留空，具体原因记录在
归档内的 `analysis.log`，脚本退出码为 `1`。

算法带宽计算方式为：

```text
alg_bandwidth(GB/s) = 本算子实际通信数据字节数 / mean(R0)(us) × 1e-3
```

## 支持的集合通信算子

设初始参数完成命令行字节对齐后、由步长规则推进得到的当前数据量为 `B`，dtype 字节数为 `S`，rank 数为 `R`，基础元素数 `N0 = ceil(B / S)`。

| 算子 | 二进制 | aclnn V3 接口 | `-o` | 单 rank 输入/输出元素数 | 带宽数据量 |
|---|---|---|---|---|---|
| AllGather | `all_gather_test` | `aclnnAllGatherCustomV3` | 不生效 | `ceil(N0/R)` / `ceil(N0/R) × R` | 输出字节数 |
| AllReduce | `all_reduce_test` | `aclnnAllReduceCustomV3` | 生效 | `N0` / `N0` | 输入字节数 |
| ReduceScatter | `reduce_scatter_test` | `aclnnReduceScatterCustomV3` | 生效 | `ceil(N0/R) × R` / `ceil(N0/R)` | 输入字节数 |
| AllToAll | `alltoall_test` | `aclnnAllToAllCustomV3` | 不生效 | 对齐后的 `N` / `N` | 输入字节数 |
| AllToAllV | `alltoallv_test` | `aclnnAllToAllVCustomV3` | 不生效 | 对齐后的 `N` / `N` | 输入字节数 |

AllToAll 和 AllToAllV 的 `N` 至少可被 `R` 整除；当 `N0 >= R × 128` 时进一步按 `R × 128` 个元素向上对齐。AllToAllV 当前只实现等量 split，Tensor shape 为 `[R, N/R]`。

## 支持的数据类型

| 参数值 | 元素大小 | 输入初始化与校验 |
|---|---:|---|
| `int8`、`uint8` | 1 Byte | 标量初始化，逐字节校验 |
| `int16`、`uint16`、`fp16` | 2 Bytes | 标量初始化，逐字节校验 |
| `int32`、`uint32`、`fp32` | 4 Bytes | 标量初始化，逐字节校验 |
| `int64`、`uint64`、`fp64` | 8 Bytes | 标量初始化，逐字节校验 |
| `bfp16`、`bf16` | 2 Bytes | 两个参数均映射为 BF16，逐字节校验 |
| `hif8`、`fp8e4m3`、`fp8e5m2`、`fp8e8m0` | 1 Byte | 当前使用全 0 输入，逐字节校验 |

具体算子和 dtype 是否可在目标环境执行，还受对应 CANN/HCCL 版本的接口能力约束。

## 加速器配置

两套自定义算子均固定 `blockDim=1`、`KERNEL_TYPE_AIC_ONLY` 和 `HcclServerConfig{CoreType::ON_AIC, 0}`，只使用 0 号 AIC 发起通信；每个 kernel 发起一个通信 turn。

AIC0-only 描述的是高阶通信调用的发起核；后端通信仍由所选 AICPU/CCU/HCCL 路径执行。

| 参数值 | 行为 |
|---|---|
| `aicpu_ts` | communicator 使用 `AICPU_TS`，MC2 tiling 使用 `COMM_ENGINE_AICPU_TS=2`，生成 AICPU KFC server task |
| `ccu_ms` | communicator 使用 `CCU_MS=5`，MC2 tiling 固定调用 `SetCommEngine(6U)`，生成 CCU + AIC fusion task |
| `ccu_sched` | communicator 使用 `CCU_SCHED=6`，MC2 tiling 固定调用 `SetCommEngine(6U)`，生成 CCU + AIC fusion task |
| `aicpu` / `ccu` | 分别归一化为 `aicpu_ts` / `ccu_sched` |

其中 communicator 展开模式、MC2 tiling 配置和 Device 侧 HCCL server type 是三层配置。CCU_MS 和 CCU_SCHED 共用固定为 `6U` 的 MC2 tiling；具体使用 memory-slice 还是 scheduler 资源由 communicator 的展开模式决定。

两套安装包使用相同的 `customize` vendor、算子名和 aclnn API。运行前只安装与 `-a` 匹配的一套；切换模式时需要重新安装另一套，不能同时保留两套同名实现。详细约束参见 [AICPU 自定义算子说明](custom_op_aicpu/README.md) 和 [CCU 自定义算子说明](custom_op_ccu/README.md)。

## 使用指导

### 依赖

- 支持目标算子的 CANN Toolkit/Compiler/OPP 环境。
- MPICH 或 Open MPI，用于启动多 rank 测试进程。
- 当前自定义算子预设的 `ASCEND_COMPUTE_UNIT` 默认 `ascend950`；A6 通过 `--soc a6` 使用 `ascend960dt`。

### 编译并安装自定义算子

选择一种模式执行；以下以 AICPU_TS 为例：

```shell
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann
cd custom_op_aicpu
source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
./build.sh
./build_out/custom_opp_*.run
cd ..
```

CCU_MS 或 CCU_SCHED 模式将目录替换为 `custom_op_ccu`。

必须在编译自定义算子前加载目标 CANN 环境。编译完成后直接运行生成的 `.run` 包，不要传入 `--install-path`。

本次精简改变了自定义算子的 aclnn `GetWorkspaceSize` 签名。升级后必须重新编译、安装自定义算子，再执行 `make clean` 后重新编译测试程序。

### 编译测试程序

已 source CANN 并设置 `MPI_HOME` 时，普通安装目录下直接运行：

```shell
make
```

`make` 默认跟随 `ASCEND_HOME_PATH`（其次 `ASCEND_CANN_PACKAGE_PATH`）和当前 OPP 路径；
显式 `ASCEND_DIR`、`MPI_HOME`、`CUSTOM_OP_DIR` 参数可覆盖默认值。完整规则见
[安装与编译](docs/zh/inst_and_compile.md#编译-hccl-api-test)。

如果当前 `asc-devkit`/CCU 包不包含 `include/hccl/hccl.h` 和 `libhccl.so`，保留
`ASCEND_DIR` 指向 devkit 环境，并将 `HCCL_DIR` 指向 ABI 配套、含 Host HCCL 的基础
CANN 包：

```shell
make ASCEND_DIR="${DEVKIT_CANN}" \
  HCCL_DIR="${MASTER_CANN}" \
  MPI_HOME=/usr/local/mpich \
  CUSTOM_OP_DIR="${DEVKIT_CANN}/opp/vendors/customize/op_api"
```

清理生成的测试二进制：

```shell
make clean
```

### 执行示例

```shell
# 单机 8 NPU，AICPU_TS AllReduce fp32 性能测试
mpirun -n 8 ./bin/all_reduce_test \
  -p 8 -b 8K -e 64M -f 2 -d fp32 -o sum -a aicpu_ts \
  -n 100 --device-timeout-ms 60000

# 单机 8 NPU，CCU_SCHED AllGather fp16 性能测试
mpirun -n 8 ./bin/all_gather_test \
  -p 8 -b 8K -e 64M -f 2 -d fp16 -a ccu_sched

# MPICH 双机 16 NPU
mpirun -f hostfile -n 16 ./bin/all_reduce_test \
  -p 8 -b 8K -e 64M -f 2 -d fp16 -o sum -a aicpu_ts
```

两台服务器、每台 8 张 NPU 的 CANN/MPI 环境准备、Hostfile、SSH、网卡、
自定义算子安装、二进制编译、单用例和 Benchmark 完整流程参见
[两机 16 Rank 跨机执行指南](docs/zh/multinode_execution.md)。

### 每日/每周 Benchmark

CCU的`run_benchmark_ccu.sh --comm-only --batch-mode 1`对同一算子和数据类型只启动一次MPI，每个数据点独立启停采集；构建、安装和通信域在尺寸间复用。预热轮数不变，不额外等待固定10秒，也不添加固定发射间隔。导出最多8路并发，最终结果仍统一写入CSV；详见[Benchmark说明](docs/zh/benchmark.md)。

`run_benchmark_aicpu.sh` 自动构建或复用 AICPU 测试产物，
批量执行五类算子，归档 Profiling 和日志，调用解析器生成汇总 CSV，并对
启动偏差异常的数据量最多额外重跑 5 次。默认执行 HCCL 和 API
两条独立流水线：

> 本节命令使用 `run_benchmark_aicpu.sh`（仅支持 `aicpu_ts`）。CCU
> （`ccu_sched`/`ccu_ms`）使用独立的 `run_benchmark_ccu.sh`，支持相同的
> 单机/多机流程，参见
> [CCU Benchmark 算法显示支持](docs/zh/ccu_algorithm_support.md)。
> 两个脚本的 `--alg` 均可传 `sole[mesh]` 这类外部算法配置；
> CCU 的 `--collect-alg` 默认关闭，开启后会在最终 CSV 中补充算法列。

```shell
# 每周完整基线：HCCL + API
bash run_benchmark_aicpu.sh

# 每日 API 基线
bash run_benchmark_aicpu.sh --mode api

# 只测试 API AllToAllV BF16
bash run_benchmark_aicpu.sh --mode api --ops alltoallv -d bf16

# 为 API AllGather 指定外部算法配置，编译安装指定算法的自定义算子
bash run_benchmark_aicpu.sh --mode api --ops allgather -d fp16 \
  -n 8 -p 8 -b 4K -e 4K --alg 'sole[mesh]'

# 复用已安装的自动选算 AICPU 包和已有测试二进制
bash run_benchmark_aicpu.sh --mode api --skip-build

# 小范围冒烟
bash run_benchmark_aicpu.sh --mode all \
  -n 2 -p 2 -b 16 -e 64 -f 2 \
  --mpich-dir /usr/local/mpi/mpich

# 两机各8 NPU；主机构建一次并自动部署，--skip-build可复用已有产物
bash run_benchmark_aicpu.sh --mode all --ops allgather -d int8,fp16 \
  -n 16 -p 8 --hostfile ./hostfile --ssh-user root \
  -b 16 -e 32M -f 2
```

执行前可在原命令后加 `--dry-run` 预览实际环境路径、数据量档位、测试点和批次数；
加 `--check` 可集中检查本机依赖，并按问题给出建议。两个入口均不创建运行归档，
不编译、不安装、不启动 MPI。`--check` 有失败时返回 2；跨机不会连接远端检查。
例如 `bash run_benchmark_aicpu.sh --mode api --ops allgather -d fp16 -b 16 -e 1G --check`。

脚本在调用者当前目录生成 `benchmark_YYYYMMDD_HHMMSS/` 归档目录和同名
最终 CSV。HCCL 与 API 的构建、采集、解析和重跑目录彼此隔离；`all`
模式下一侧失败时另一侧仍继续，最终 CSV 中失败侧字段留空。详细的前提条件、
参数、测试矩阵、目录结构、异常判定和退出码参见
[每日/每周 Benchmark 批量执行](docs/zh/benchmark.md)。

两个 Benchmark 入口还会生成归档内的 `report.zip`，将运行总览与它引用的日志、
审计、配置和最终 CSV 放在同一个目录。通过 VS Code 下载压缩包，在本地解压后用
浏览器打开 `report/index.html`，日志链接仍可使用，无需启动服务；也可下载完整
`report/` 目录，不能只下载 HTML。页面默认按路径、算子、dtype 和 Rank 数折叠为
分组摘要；展开后每组默认显示 10 个数据点，可分页或选择显示全部。搜索和状态
筛选作用于全部数据点，完整指标、日志及单点重跑命令在点详情中查看；重跑命令
需回到原远程测试环境执行。页面分别展示执行、性能和算法确认状态，区分批量模式无法
逐点确认、缺少算法日志及性能完整性待核对等原因。JSON 和 CSV 仍保留完整数据。详见
[运行结果总览](docs/zh/benchmark.md#运行结果总览)。

多机模式要求关闭节点防火墙，从启动节点到其他节点配置SSH免密登录，按
`节点IP:进程数`准备Hostfile，并在所有节点指定正确的`HCCL_SOCKET_IFNAME`。
所有节点还需以相同绝对路径部署仓库、提前安装一致的CANN和MPI。
**安装包及运行环境一致性由开发人员保证；脚本不强校验版本文件、环境指纹或跨节点依赖库哈希。**
默认只在主机构建，再通过SSH/rsync分发二进制及安装同一自定义算子包；不覆盖远端源码。
`--skip-build`只检查已有产物，不分发安装；`--alg`支持跨机重建，但不能与`--skip-build`组合。
安装会影响共享vendor目录，执行前应避免其他作业使用该包；备份及节点日志见`deploy/`记录。
详见[跨机执行指南](docs/zh/multinode_execution.md)。Hostfile
第一项必须是脚本启动节点；相同绝对路径不代表本地磁盘共享，脚本会通过
`--ssh-user`指定的账号和rsync自动汇聚远端`nodes/`、`rank_manifests/`，
并保留各节点原始数据。多机原启动偏差列按节点内 Rank 统计，不受跨Host固定墙钟差影响；新增的跨节点残差列会减去同次批跑的有符号中位基线。多机默认仍不执行启动偏差重跑；只有确认需要时才显式传入`--enable-multinode-skew-retry`。

如需采集 Profiling：

```shell
export HCCL_TEST_PROFILING=1
export HCCL_TEST_PROFILING_PATH=/home/profiling
```

解析默认/`-t 0` 模式采集的 Profiling：

```shell
python3 scripts/analyze_hccl_api_profiling.py \
  /home/profiling \
  -p 8 -b 8K -e 64M -f 2 -d int8 \
  -w 10 -n 20 -j 4 \
  --ops allgather,reducescatter,allreduce,alltoall,alltoallv \
  --output /home/profiling_analysis
```

同一次多机作业保存在多个节点本地归档时，可把启动节点目录作为主目录并重复
传入`--additional-root <其他节点目录>`；解析器按用例相对路径、node key、
PID和global rank构造不复制原始数据的逻辑视图，并严格要求Rank 0～N-1完整。

将原始 `PROF_*`、同次运行的 `logs/run/plog/plog-*.log` 和 HCCL 打屏
`prof_hccl.txt` 放在 `/home/profiling` 同一输入根目录下。`--ops` 必须与
`prof_hccl.txt` 的算子表格顺序一致，也可传入实际执行的算子子集。API
数据类型优先从 `[MC2_ALG_INFO].srcDataType` 获取；缺少对应日志时回退到
显式 `-d`，不依赖 `dstDataType`。输出目录不存在时自动创建；已有同名
CSV 会在表头一致时追加，完整流程和错误同时写入 `analysis.log`。

使用解析结果前必须确认 `parse_audit.csv` 全部为 `PASS`，并检查
`analysis.log` 中是否存在影响目标字段的错误。

完整环境配置、Open MPI 命令、参数、输出和问题处理请参见[HCCL API Test 用户指南](docs/zh/README.md)。
