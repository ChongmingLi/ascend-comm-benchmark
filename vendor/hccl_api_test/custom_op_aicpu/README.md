# HCCL API Test AICPU Custom Operators

本目录是从 `ascendc/ascendc_david_aicpu` 裁剪出的纯通信性能算子工程，只包含 `hccl_api_test` 使用的五个 aclnn V3 算子：AllGather、AllReduce、ReduceScatter、AllToAll 和 AllToAllV。

## 精简约束

- 每个 kernel 只对完整数据量发起一次 HCCL 高阶 API，不按 `tileM/tileK/tileNum/tail` 切分。
- Tensor shape 由 `hccl_api_test` 根据当前测试数据量和 rank 数直接生成；tiling 只保存本次通信所需的 `count/peerCount`、dtype 和 reduce 类型。
- host 侧统一设置 `blockDim=1`，kernel 编译为 `KERNEL_TYPE_AIC_ONLY`，HCCL server 固定为 `HcclServerConfig{CoreType::ON_AIC, 0}`。因此只启用 0 号 AIC 核，AIV 和其余 AIC 核都不参与。
- task generation 只创建 AICPU KFC server task，不创建 CCU task 或 CCU fusion task。
- host communicator 和 MC2 tiling 的通信引擎固定为 `AICPU_TS`；kernel 中的 `HCCL_SERVER_TYPE_AICPU` 是 device 侧 KFC server 类型，不应替换为 `AICPU_TS`。
- 原接口中的 `tileM/tile_k/strideCount/commTurn` 等属性为保持 aclnn V3 ABI 而保留，纯性能 kernel 不使用它们。
- AllToAllV 当前只支持等量 split。`input_splits/output_splits` 参数为保持已生成的 aclnn 接口而保留，kernel 按 `总元素数 / rank 数` 生成等量 count 和 displacement，不读取 split 张量内容。

## 手工编译和安装

在安装了 CANN 的测试环境执行：

```shell
cd hccl_api_test/custom_op_aicpu
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann
source "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
./build.sh
```

生成的安装包位于 `build_out/custom_opp_*.run`。编译完成后直接执行安装包：

```shell
./build_out/custom_opp_*.run
```

不要传入 `--install-path`；安装程序根据已加载的 CANN 环境完成安装。

该包仍使用 `customize` vendor，并复用原来的算子名，因此它是 `ascendc_david_aicpu` 通用版本在性能测试环境中的替代品。它也与 `custom_op_ccu` 使用同一组算子名，切换模式时需要安装对应目录生成的包，不应同时保留两套同名算子实现。

完成安装后再编译测试二进制：

```shell
cd ..
make ASCEND_DIR="${ASCEND_CANN_PACKAGE_PATH}" \
    MPI_HOME=/usr/local/mpich \
    CUSTOM_OP_DIR="${ASCEND_CANN_PACKAGE_PATH}/opp/vendors/customize/op_api"
```

`build.sh` 默认执行 `binary` 和 `package` 两个目标；可将其他 CMake 目标作为第一个参数传入。

如需为单个算子指定算法，可在构建时同时设置算子别名和外部算法配置：

```shell
HCCL_API_TEST_ALG_OP=allgather \
HCCL_API_TEST_ALG_CONFIG='sole[mesh]' \
./build.sh
```

AICPU AllReduce 可使用 `HCCL_API_TEST_ALG_OP=allreduce`，配合
`HCCL_API_TEST_ALG_CONFIG='sole[mesh.one_shot]'` 或 `'sole[mesh.two_shot]'`。
`sole[mesh]` 不是通用的 AICPU AllReduce 配置。是否支持当前算子、dtype 和
拓扑由配套运行库决定；不匹配时可能回退。历史内部执行器名仍可透传，
但新运行库不保证其强制选算语义。构建后需安装新包，配置才会生效。

日常测试可直接在仓库根目录运行
`bash run_benchmark_aicpu.sh --mode api --ops allgather -d fp16 -n 8 -p 8 -b 4K -e 4K --alg 'sole[mesh]'`，
脚本会执行构建、安装、测试和解析，无需另外手工编译自定义算子。

算子别名支持`allgather`、`reducescatter`、`allreduce`、`alltoall`和
`alltoallv`。构建系统只对目标算子调用`SetAlgConfig()`；两个变量必须同时
设置。安装包会在`customize` vendor根目录写入
`hccl_api_test_package.info`，记录`aicpu_ts`模式以及自动选算或强制算法
状态，供`run_benchmark_aicpu.sh --skip-build`校验。
