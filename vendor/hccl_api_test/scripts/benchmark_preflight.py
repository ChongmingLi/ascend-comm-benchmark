"""Read-only plan preview and local checks shared by both benchmark launchers."""
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def _path(value, base):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base) / path).resolve()


def _environment(check):
    env = dict(os.environ)
    note = "当前环境变量"
    error = ""
    if not (env.get("ASCEND_HOME_PATH") or env.get("ASCEND_CANN_PACKAGE_PATH")):
        script = Path("/usr/local/Ascend/cann/set_env.sh")
        note = "默认候选；正式运行以 set_env.sh 为准"
        if check and script.is_file():
            try:
                result = subprocess.run(["bash", "-c", 'source "$1" >&2 && env -0', "preflight", str(script)],
                                        capture_output=True, timeout=15, env=env)
                if result.returncode:
                    error = "默认 CANN set_env.sh 加载失败；请先手动 source 目标环境"
                else:
                    env = dict(os.fsdecode(item).split("=", 1) for item in result.stdout.split(b"\0") if item)
                    note = "在检查子进程中加载默认 set_env.sh"
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = "默认 CANN 环境加载失败：" + str(exc)
    return env, note, error


def _paths(config, env):
    base = config["invocation_dir"]
    cann = _path(env.get("ASCEND_HOME_PATH") or env.get("ASCEND_CANN_PACKAGE_PATH") or "/usr/local/Ascend/cann", base)
    opp = _path(env.get("ASCEND_OPP_PATH") or str(cann / "opp"), base)
    vendors = [x for x in env.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if x]
    custom = env.get("CUSTOM_OP_DIR")
    if not custom and len(vendors) == 1:
        custom = str(_path(vendors[0], base) / "op_api")
    custom = _path(custom or str(opp / "vendors/customize/op_api"), base)
    return dict(cann=cann, mpi=_path(config["mpi_root"] or "/usr/local/mpich", base), custom=custom,
                hccl=_path(env.get("HCCL_DIR") or str(cann), base),
                hccl_test=_path(env.get("HCCL_TEST_DIR") or str(cann / "tools/hccl_test"), base))


def _launcher_probe(config, env, body):
    # Only call existing read-only artifact validators, never main/build/install.
    command = 'source "$1"; shift; parse_arguments "$@"; configure_selections; validate_scalar_arguments; '
    command += 'ASCEND_DIR="$ASCEND_HOME_PATH"; ' + body
    result = subprocess.run(["bash", "-c", command, "preflight", config["launcher"],
                             *config.get("original_args", [])], env=env, capture_output=True,
                            text=True, timeout=30)
    detail = (result.stdout + result.stderr).strip()
    return result.returncode == 0, detail


def preview_run(config, *, check=False):
    env, environment_note, environment_error = _environment(check)
    paths = _paths(config, env)
    print("=== Benchmark 运行前" + ("检查" if check else "预览") + " ===")
    print(f"引擎: {config['engine']} | 路径: {config['mode']} | Rank: {config['ranks']} | 每节点: {config['npus_per_node']}")
    for label, key in (("CANN", "cann"), ("MPI", "mpi"), ("自定义算子 op_api", "custom"), ("Host HCCL", "hccl")):
        ambiguous = key == "custom" and not env.get("CUSTOM_OP_DIR") and len([x for x in env.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if x]) > 1
        print(f"{label}: " + ("无法唯一确定（多个 vendor，请显式设置 CUSTOM_OP_DIR）" if ambiguous else str(paths[key])) + (f"（{environment_note}）" if key == "cann" else ""))
    if env.get("ASCEND_CUSTOM_OPP_PATH") and not env.get("CUSTOM_OP_DIR"):
        print("自定义算子路径来源: ASCEND_CUSTOM_OPP_PATH=" + env["ASCEND_CUSTOM_OPP_PATH"])
    preparation = "检查并复用现有算子包和二进制" if config["skip_build"] else (
        "强制重建测试程序，API 路径重新编译并安装自定义算子" if config.get("rebuild") else
        "正常构建测试程序；API 路径编译并安装自定义算子")
    print("准备方式: " + preparation)
    print(f"API 同步: {config['sync']} | 测量模式: {config['measurement_mode']} | 请求算法: {config['requested_algorithm'] or '自动选择'}")
    groups = OrderedDict()
    for point in config["plan"]:
        group = groups.setdefault((point["path_type"], point["operator"]), dict(dtypes=[], sizes=[], points=0))
        for field, value in (("dtypes", point["dtype"]), ("sizes", point["bytes"])):
            if value not in group[field]:
                group[field].append(value)
        group["points"] += 1
    jobs = 0
    for (path_type, operator), group in groups.items():
        sizes = sorted(group["sizes"])
        jobs += len(group["dtypes"]) * (len(sizes) if path_type == "api" and config["batch_mode"] == 0 else 1)
        print(f"{path_type}/{operator}: dtype={','.join(group['dtypes'])} | {len(sizes)} 档 | {group['points']} 点")
        print("  数据量（B）: " + ", ".join(map(str, sizes)))
    print(f"计划: {len(config['plan'])} 个路径/算子/dtype/数据量测试点；初始采集约 {jobs} 个 MPI 批次（不含重跑和可选算法采集）")
    for item in config["skipped_combinations"]:
        print(f"跳过 {item['path_type']}/{item['operator']}/{item['dtype']}: {item['reason']}")
    if config["requested_algorithm"] and config["batch_mode"] == 1 and any(len(g["sizes"]) > 1 for g in groups.values()):
        print("算法确认提示: 当前 API 范围批测不能逐点确认指定配置；可用 --batch-mode 0 做独立数据点测试，仍需对应的完整 SDK 日志。")
    if not check:
        print("仅预览完成；未检查依赖、未创建运行目录。使用 --check 集中检查本机依赖。")
        return 0

    results = []

    def record(label, passed, detail, remedy=""):
        results.append(bool(passed))
        print(f"[{'通过' if passed else '失败'}] {label}: {detail}")
        if not passed and remedy:
            print("  建议: " + remedy)

    def tool(name, label=None):
        selected = shutil.which(name, path=env.get("PATH"))
        record(label or name, bool(selected), selected or f"未找到 {name}", "将该工具加入 PATH 后重新检查")
        return selected

    record("CANN 环境", not environment_error and bool(env.get("ASCEND_HOME_PATH") or env.get("ASCEND_CANN_PACKAGE_PATH")),
           environment_error or environment_note, "先 source 目标包的 set_env.sh")
    record("CANN 目录", (paths["cann"] / "include").is_dir() and (paths["cann"] / "lib64").is_dir(), str(paths["cann"]),
           "安装目标 CANN 包，并先 source 对应 set_env.sh")
    if env.get("ASCEND_HOME_PATH") and env.get("ASCEND_CANN_PACKAGE_PATH"):
        if _path(env["ASCEND_HOME_PATH"], config["invocation_dir"]) != _path(env["ASCEND_CANN_PACKAGE_PATH"], config["invocation_dir"]):
            print("[提示] 两个 CANN 根路径不同；正式入口优先 ASCEND_HOME_PATH，并统一构建和运行环境。")
    record("MPI", all((paths["mpi"] / name).is_dir() for name in ("include", "lib")) and
           (paths["mpi"] / "bin/mpirun").is_file() and os.access(paths["mpi"] / "bin/mpirun", os.X_OK), str(paths["mpi"]), "设置 MPI_HOME/MPI_PATH 或 --mpich-dir")
    record("Host HCCL 头文件/动态库", (paths["hccl"] / "include/hccl/hccl.h").is_file() and
           (paths["hccl"] / "lib64/libhccl.so").is_file(), str(paths["hccl"]), "设置 HCCL_DIR 指向配套基础 CANN/HCCL 包")
    timeout = shutil.which("timeout", path=env.get("PATH")) or shutil.which("gtimeout", path=env.get("PATH"))
    help_text = ""
    if timeout:
        try:
            run = subprocess.run([timeout, "--help"], capture_output=True, text=True, env=env, timeout=5)
            help_text = run.stdout + run.stderr
        except (OSError, subprocess.TimeoutExpired):
            pass
    record("GNU timeout", "--signal" in help_text and "--kill-after" in help_text, timeout or "未找到 timeout/gtimeout", "安装 GNU Coreutils timeout")
    api = config["mode"] in ("api", "all") and bool(config["api_dtypes"])
    hccl = config["mode"] in ("hccl", "all") and bool(config["hccl_dtypes"])
    if not config["skip_build"]:
        tool(env.get("MAKE_BIN", "make"), "make")
        if api:
            tool("cmake")
            tool("g++", "Host C++ 编译器")
            parent = paths["custom"].parent
            while not parent.exists() and parent != parent.parent:
                parent = parent.parent
            record("自定义算子安装目录写权限", parent.is_dir() and os.access(parent, os.W_OK), str(parent),
                   "使用有权限的安装路径或以具备目标目录写权限的用户运行")
        if hccl:
            record("hccl_test 源码", (paths["hccl_test"] / "Makefile").is_file(), str(paths["hccl_test"]), "设置 HCCL_TEST_DIR 或安装带 hccl_test 的配套包")
    if config["engine"].startswith("ccu"):
        msprof = env.get("MSPROF_BIN")
        candidates = [msprof] if msprof else [str(paths["cann"] / "tools/profiler/bin/msprof"),
            str(paths["cann"] / "tools/profiler/bin/msprof.py"), shutil.which("msprof", path=env.get("PATH"))]
        found = next((p for p in candidates if p and os.access(p, os.X_OK) and Path(p).is_file()), None)
        record("msprof", bool(found), found or "未找到 msprof", "设置 MSPROF_BIN 或将 msprof 加入 PATH")
        topology = config.get("topo_file", "")
        try:
            with Path(topology).open(encoding="utf-8") as handle:
                json.load(handle)
            record("拓扑文件 JSON", True, topology)
        except (OSError, ValueError) as exc:
            record("拓扑文件 JSON", False, f"{topology}: {exc}", "用 --topo-file 指定本次测试的拓扑 JSON")
    if config.get("hostfile"):
        try:
            entries = []
            for number, raw in enumerate(Path(config["hostfile"]).read_text().splitlines(), 1):
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                match = re.fullmatch(r"([^\s:]+)(?::(\d+)|\s+slots=(\d+))?", line)
                if not match:
                    raise ValueError(f"第 {number} 行格式不支持")
                slots = int(match[2] or match[3] or config["npus_per_node"])
                if slots != config["npus_per_node"]:
                    raise ValueError(f"第 {number} 行 slots={slots}，要求 {config['npus_per_node']}")
                entries.append(slots)
            if not entries or sum(entries) != config["ranks"]:
                raise ValueError("hostfile 总 slots 与 Rank 数不一致")
            record("hostfile", True, f"{len(entries)} 个节点，{sum(entries)} slots")
        except (OSError, ValueError) as exc:
            record("hostfile", False, str(exc), "检查 hostfile 格式、节点 slots 与 -n/-p")
        tool("ssh")
        tool("rsync")
        print("[提示] 此入口仅检查本机依赖和 hostfile；远端环境、设备状态与实际通信在正式运行时检查。")
    elif config["ranks"] > config["npus_per_node"]:
        record("hostfile", False, "跨机未指定 hostfile", "增加 --hostfile")
    env.update(ASCEND_HOME_PATH=str(paths["cann"]), ASCEND_CANN_PACKAGE_PATH=str(paths["cann"]),
               MPI_HOME=str(paths["mpi"]), MPI_PATH=str(paths["mpi"]), PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = str(paths["mpi"] / "bin") + os.pathsep + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = str(paths["mpi"] / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    probes = []
    if api:
        probes.append(("自定义算子路径", 'resolve_custom_op_root; printf "%s\\n" "$CUSTOM_OP_ROOT"'))
    if config["skip_build"]:
        if api:
            probes.extend([("已安装自定义算子", 'verify_custom_op_artifacts "none" "auto" 1'),
                           ("API 二进制", 'verify_selected_binaries "${SCRIPT_DIR}/bin" hccl_api_test')])
        if hccl:
            probes.append(("HCCL 二进制", 'resolve_hccl_test_root; verify_selected_binaries "${HCCL_TEST_ROOT}/bin" hccl_test'))
    for label, body in probes:
        try:
            passed, detail = _launcher_probe(config, env, body)
            record(label, passed, detail or "本机检查通过", "按上面的原因修复产物或配置后重试")
        except (OSError, subprocess.TimeoutExpired) as exc:
            record(label, False, str(exc))
    failed = len(results) - sum(results)
    print(f"检查完成: {sum(results)} 项通过，{failed} 项失败；未编译、未安装、未启动 MPI、未创建运行目录。")
    return 2 if failed else 0
