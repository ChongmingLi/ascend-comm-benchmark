# 固定构建依赖

[`revisions.json`](revisions.json) 记录了 `hccl_api_test`、AscComm 和 SHMEM 的源码提交，以及 MPICH 和 nlohmann/json 的版本及校验值。此目录保存运行标定所需的源码子集。AscComm 和 SHMEM 随附上游许可文件。各上游源文件保留原版权声明。

`standalone/pack.py` 将原生逐 rank 采样补丁注入上传包中的 HCCL 测试源码。原始 C++ 文件保存在本目录，测试在本仓复核补丁的位置和适用性。
