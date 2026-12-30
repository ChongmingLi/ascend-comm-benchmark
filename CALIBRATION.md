# 多卡原生采样和双卡端点、流水验证

全新 A5 机器上的离线构建与全自动执行，见 [无人值守执行包](standalone/README.md)。上传压缩包并执行一次 `run.sh`。本页保留原服务器的单项构建、执行和复核入口。

现有 UDMA 和 profiling 导入器继续使用原入口。这里每个 MPI 任务只跑一个 FP16 档位，原生摘要、逐 rank 时延及任务状态分别保存。设计和参数来自 [09 方案](docs/09-calibration-design.md)。只允许物理卡 0–3。示例命令从 本仓根目录 目录执行。

## 本地复核

```powershell
python -m unittest discover -s tests
python -m bench p0 plan --plan plans/09-ccu-alltoall-plan.csv
python -m bench p0 plan --plan plans/09-ccu-alltoall-plan.csv --rep 1 --ids '0|2'
python -m bench.p0_review runs/<原始运行目录> runs/<输出表目录>
python remote/pack_calibration.py runs/calibration-src.tar.gz
```

打包使用本仓的固定上游源码和实验清单，输出文件必须不存在。打包器只加入脚本、采样头文件、CSV 和已固定版本的官方样例。把包解到远端全新工作目录。构建默认复用实验服务器的 CANN、MPICH 和独立 OPP，路径可用 HCCL_API_TEST_REPO、SHMEM_REPO、MPI_HOME、CCU_CANN_ENV、AICPU_CANN_ENV、AICPU_VENDOR、MTE_CANN_ENV 覆盖。shell 脚本从解包目录运行，输出相对该目录。不同构建/采集使用不同目录。

```bash
bash p0_build.sh > build.log 2>&1
bash p0_run.sh mc2_ccu_direct smoke --ids '0|2' --large --wait 60 --out check-ccu
bash p0_run.sh aicpu_ts smoke --ids '0|2' --wait 60 --out check-aicpu
bash p0_run.sh mc2_ccu_direct smoke --ids '0|1|2|3' --wait 60 --out check-four
bash p0_run.sh mc2_ccu_direct smoke --ids '0|2' --sizes 67108864 134217728 --wait 60 --out check-pair
bash p0_run.sh mc2_ccu_direct run --plan 09-ccu-alltoall-plan.csv --seed 950 --out alltoall
python3 p0_runner.py collect --out alltoall
```

- 构建脚本从 hccl_api_test 固定提交导出私有源码并核对注入位置。设备计时仍由原始 Event 完成。每个 rank 保留本地数组，测量后输出，文件写入失败或缺失会拒收。构建目录中的采样版仅供单档任务使用。
- `smoke` 默认在可用卡对中选一对，固定后不换卡。可明确给出 2–4 个物理 ID，逻辑 rank 从 0 开始。三卡采用 6 KiB，小包之外的 --large 增加 48、96、192 MiB，其他组用 4 KiB、64、128、256 MiB。正式 `run` 只按清单，支持 --ids、--rep 过滤。每个独立任务预检拓扑、健康度、MPI 依赖和物理映射。默认连续三次健康且利用率 ≤5% 后启动。--wait 是每组设备的等待秒数，至少完成一次完整采样窗口。BENCH_SCREENING=1 仅用于功能验证，缩为一次快照，正式 run 拒绝该设置。启动后的争用仍需看前后快照和长尾。
- [清单](plans/09-ccu-alltoall-plan.csv)支持 AllGather、AllReduce、AllToAll、等分 AllToAllV。backend 每次只选 mc2_ccu_direct 或 aicpu_ts。CCU 的 gate 和 block_dim 固定 1。AICPU 使用 MPI 同步，两个字段留空。字节列用实际整数，不能被 FP16 元素、分片和所需大包对齐整除的请求直接拒绝。AllGather 的分片是输入，AllReduce 的 peer 和远端发送量留空。fixed 两列只标识比较用的 MiB 键。重复任务拒绝覆盖。
- 运行过程中已通过的单档目录可独立复核。每个目录保存 job、命令、依赖、设备快照、rank_manifests、stdout、退出码、每个 rank 的 CSV、rounds、summary 和状态。未获窗口记 unavailable，启动错误或超时后停止该批并标记剩余任务 not_started。部分通过时 collect 仍生成已验收的 jobs.csv，返回非零。原生日志可单独用 `python -m bench p0 replay --log 文件路径` 回放，不能还原历史逐 rank 数据。
- 汇总先逐轮取最慢 rank 再算 nearest-rank 分位和未剔除均值，保留并列慢卡。algBW 为逻辑字节除以该均值再除以 1000，单位 GB/s。native_algBW 使用原生 rank 0 内点均值。四卡主实验按独立重复号配对，按构建和 SDK 分层。paired_ratios 只对同一批次下至少六个有效配对计算中位比值的 95% 重采样区间，不能把同一任务内的循环计作独立样本。20 次测量的 p99 等于最大值。

## 端点与流水

```bash
bash p1_run.sh build-mte
bash p1_run.sh build-pipeline
bash p1_run.sh mte --out endpoints --ids '0|2' --sizes 4096 64 512 16384 32768 --windows 1
bash p1_run.sh pipeline --out pipeline --ids '0|2' --repeats 2
```

补测时可用 `--paths 1 3 2 0` 将 UB 端点排到前面，编号 0–3 依次表示 Get GM→GM、Get GM→UB、Put GM→GM、Put UB→GM。流水脚本使用 `--double-first` 时从双槽开始，适合补齐反序组。未获取设备窗口时保留原目录，在新目录重试。

MTE 复用 SHMEM 原生双 PE 脚本，在输出目录生成每格独立脚本，固定 float、32 KiB UB、单核、连续单向操作。GET 比较 HBM→HBM 和 HBM→UB，PUT 比较 HBM→HBM 和 UB→HBM。HBM 表示 GM。先做两个独立校验 epoch，每窗一轮，随后预热 10、测量 40。--windows 4 或 8 另测完成等待频率。报告的是设备计数器窗口摊销，不含 UB 预填与回存。

流水对照复用 AscComm UB_MEM。serial 仍保留原有 UB 预算，每次仅用第一个槽，写回后才加载下一块。double 使用样例原始双槽预取。每轮交换两种顺序，单核、32 KiB tile，扫 32 KiB 到 1 MiB 的读写。两者都校验最终 GM 结果。用同卡同方向同规模的耗时比评价搬运流水。这个实验没有矩阵计算，不能据此报告通算融合或 Triton 加速比。

## 排队执行未完成批次

`remote/queue_pending.py` 只调用上面已有的入口，不改写任何已存在的输出目录。它把正式清单拆成"一组物理卡 × 一个独立重复号"的最小可选批次，先用一次 `npu-smi` 轮询判定哪些卡组满足门槛（连续三次健康且利用率 ≤5%），再对该卡组的批次调用 `p0_run.sh` 或 `p1_run.sh`。未获窗口的批次留在待办里继续轮询；批次目录已存在但未收齐时，在下一个尝试号目录重跑；出现原生失败或超时的批次不再重跑，留给人工复核。`BENCH_SCREENING` 始终不设置，因此每个任务仍是三次连续健康且利用率 ≤5% 的标定门槛。脚本本身不含任何计时或统计逻辑。

```bash
cd <已构建的远端工作目录>
QUEUE_HOURS=12 nohup setsid python3 queue_pending.py > queue-run1.log 2>&1 < /dev/null &
cat queue-run1.log
cat queue-status.json
```

必须在已有 `ccu/`、`source/`、`mte/`、`serial/`、`double/` 产物的目录里运行，打包器只带源码和脚本。批次目录命名为 `q-<批次名>-a<尝试号>`，进度写入 `queue-status.json` 的 `pending`、`review`、`done` 三个字段。默认每个批次最多两次尝试，可用 `QUEUE_ATTEMPTS` 调整；`QUEUE_GAP`、`QUEUE_HARNESS_WAIT` 分别控制轮询间隔和交给入口脚本的等待秒数。

## 门槛策略

窗口判定集中在 `bench/bench/p0_runner.py` 的 `gate()`，入口脚本、流水脚本和排队脚本共用同一份策略，`gate.json` 逐任务记录实际生效的策略。

| 变量 | 作用 | 默认 |
| --- | --- | --- |
| `BENCH_GATE=degraded` | 接受健康度非 OK 的卡 | 关闭 |
| `BENCH_GATE_MAX_USAGE` | 利用率上限，百分比 | 5 |
| `BENCH_GATE_CONSECUTIVE` | 连续满足的快照次数 | 3 |
| `BENCH_SCREENING=1` | 单次快照，仅限 `smoke` | 关闭 |

`scope` 取 `calibration`、`screening` 或 `degraded`。`paired_ratios` 只接受 `calibration`，因此降级窗口的数据不会进入预注册的四卡配对比较。每个任务仍保存 `npu-before.txt`、`npu-after.txt` 和 `availability.jsonl`，可按实际争用程度事后分层。`usage()` 保持只返回健康卡，供离线复核和既有测试使用；新增的 `cards()` 返回全部卡片的健康度与利用率。

【实测】2026-12-29 在物理卡 1、3（均为 Alarm）上以 `BENCH_GATE=degraded BENCH_GATE_MAX_USAGE=100` 运行 4 KiB AllToAll，两个 rank 在预热阶段报 `client stream synchronization failed, ret=507046` 并 `MPI_Abort`，退出码 1，见远端 `q-probe-alarm`。同配置在健康卡 0、2 上通过，rank 0 均值 13.73 µs，见远端 `q-probe-ok`。Alarm 卡当前无法执行 CCU 集合通信，属于设备故障而非占用争用。

## 补测清单与严格门槛重跑

`remote/queue_pending.py` 按优先级读取三份清单，先跑只依赖物理卡 0、2 的批次，再跑端点和流水，最后才是需要卡 1、3 的批次。默认使用标定门槛（连续三次健康且利用率 ≤5%），不设置 `BENCH_GATE`。

| 清单 | 阶段 | 内容 | 任务数 |
| --- | --- | --- | ---: |
| [09](plans/09-ccu-alltoall-plan.csv) | `main`、`pair_control` | 双卡 8 个规模 × 6 次重复，四卡 7 个规模 × 6 次重复，五个卡对 × 3 个规模 | 105 |
| [10](plans/10-ccu-startup-plan.csv) | `startup` | 双卡 4 KiB 到 16 MiB 共 13 个规模 × 3 次重复，补通信启动开销 | 39 |
| [11](plans/11-aicpu-startup-plan.csv) | `startup_aicpu` | 双卡 5 个规模 × 3 次重复，AICPU 路径的启动开销对照 | 15 |

10 和 11 是新增清单，`fixed_rank_mib` 与 `fixed_peer_mib` 留空，因为小规模的 MiB 值不是整数。11 的 `gate`、`block_dim` 留空，AICPU 不使用这两个参数。清单必须与脚本放在同一目录，队列启动时会检查文件是否存在。

新增环境变量：`QUEUE_PREFIX` 控制输出目录前缀（默认 `q`，严格门槛重跑用 `s`，以便与降级数据分开），`QUEUE_MTE_PASSES` 控制端点重复轮数（默认 2）。端点每轮写入独立目录，因此重复测量不会互相覆盖。
