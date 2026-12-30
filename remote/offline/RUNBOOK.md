# 旧版单项离线入口

此入口对应旧版 P0/P1 单项实验和四卡设备约束。从仓库根目录执行 `python remote/offline/pack.py out/npu-kit.tar.gz` 生成早期格式的源码包。服务器解压后在 `npu-kit/` 运行 `bash go.sh check` 查看已安装的 SDK 和 MPI，再按 `bash go.sh help` 打印的命令逐项执行。

无人值守八卡运行使用 [A5 独立包](../../standalone/README.md)的 `run.sh`。
