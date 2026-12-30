# HCCL API Test CCU Custom Operators

本目录参考 `ascendc/ascendc_david` 裁剪为纯通信性能算子工程，只包含 `hccl_api_test` 使用的五个 aclnn V3 算子：AllGather、AllReduce、ReduceScatter、AllToAll 和 AllToAllV。

## 精简约束

- 每个 kernel 只对完整数据量发起一次 HCCL 高阶 API，不按 `tileM/tileK/tileNum/tail` 切分。
- Tensor shape 由 `hccl_api_test` 根据当前测试数据量和 rank 数直接生成；tiling 只保存本次通信所需的 `count/peerCount`、dtype 和 reduce 类型。
- host 侧统一设置 `blockDim=1`，kernel 编译为 `KERNEL_TYPE_AIC_ONLY`，HCCL server 固定为 `HcclServerConfig{CoreType::ON_AIC, 0}`。因此只启用 0 号 AIC 核，AIV 和其余 AIC 核都不参与。
- task generation 参考 `ascendc_david` 创建 CCU task，并与唯一的 AIC task 合并为 fusion task；不创建 AICPU KFC server task。
- `CCU_MS=5` 和 `CCU_SCHED=6` 是 communicator 的展开模式；MC2 tiling 固定调用 `SetCommEngine(6U)`，具体使用 memory-slice 还是 scheduler 资源由 communicator 模式决定。
- 原接口中的 `tileM/tile_k/strideCount/commTurn` 等属性为保持 aclnn V3 ABI 而保留，纯性能 kernel 不使用它们。
- AllToAllV 当前只支持等量 split。`input_splits/output_splits` 参数为保持已生成的 aclnn 接口而保留，kernel 按 `总元素数 / rank 数` 生成等量 count 和 displacement，不读取 split 张量内容。

## 手工编译和安装

在安装了 CANN 的测试环境执行：

```shell
cd hccl_api_test/custom_op_ccu
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann
source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
./build.sh
```

生成的安装包位于 `build_out/custom_opp_*.run`。编译完成后直接执行安装包：

```shell
./build_out/custom_opp_*.run
```

不要传入 `--install-path`；安装程序根据已加载的 CANN 环境完成安装。

该包仍使用 `customize` vendor，并与 `custom_op_aicpu` 复用同一组算子名。切换模式时需要安装对应目录生成的包，不应同时保留两套同名算子实现。

完成安装后再编译测试二进制：

```shell
cd ..
make ASCEND_DIR="${ASCEND_CANN_PACKAGE_PATH}" \
    MPI_HOME=/usr/local/mpich \
    CUSTOM_OP_DIR="${ASCEND_CANN_PACKAGE_PATH}/opp/vendors/customize/op_api"
```

`build.sh` 默认执行 `binary` 和 `package` 两个目标；可将其他 CMake 目标作为第一个参数传入。

为单个算子指定外部算法配置时，同时设置算子别名和配置；构建完成后安装新包：

```shell
HCCL_API_TEST_ALG_OP=allgather \
HCCL_API_TEST_ALG_CONFIG='sole[mesh]' \
./build.sh
./build_out/custom_opp_*.run
```

CCU AllReduce 同样可使用 `HCCL_API_TEST_ALG_OP=allreduce` 和 `'sole[mesh]'`。
配置由配套运行库按算子、引擎、dtype 和拓扑解析，可能回退到自动选算。
历史内部执行器名仍可透传，但新运行库不保证其强制选算语义。

日常测试可在已 source CANN、设置 `MPI_HOME` 且具备 `msprof` 的环境中，
从仓库根目录运行下例，脚本会自动构建安装自定义算子并采集解析：

```shell
bash run_benchmark_ccu.sh --mode api --ops allgather -d fp16 \
  -n 8 -p 8 -b 4K -e 4K --topo-file /path/to/topo.json --alg 'sole[mesh]'
```

运行示例：

```shell
mpirun -n 8 ./bin/all_gather_test -p 8 -b 8K -e 64M -f 2 -d fp16 -a ccu_ms
mpirun -n 8 ./bin/all_gather_test -p 8 -b 8K -e 64M -f 2 -d fp16 -a ccu_sched
```
