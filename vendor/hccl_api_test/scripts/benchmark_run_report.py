#!/usr/bin/env python3
"""Build a local benchmark overview from the run's existing evidence."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import shlex
import sys
from urllib.parse import quote

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import analyze_hccl_api_profiling as common
from benchmark_report_help import render_report_help
from benchmark_report_status import describe_row

OP_ALIASES = dict(AllGather="allgather", AllReduce="allreduce", ReduceScatter="reducescatter",
                  AllToAll="alltoall", AllToAllV="alltoallv", AllToAllVWrite="alltoallv_write")
LABELS = {"PASS": "通过", "UNCONFIRMED": "待确认（见具体原因）", "FALLBACK": "算法回退", "MISMATCH": "算法不符",
          "TIMEOUT": "执行超时", "FAILED": "执行/采集失败", "NOT_RUN": "未执行",
          "PARSE_FAIL": "解析不完整", "ANOMALY": "启动偏差仍异常", "RETRY_FAIL": "重跑失败，保留已有结果"}
FAILURES = {"TIMEOUT", "FAILED", "PARSE_FAIL", "FALLBACK", "MISMATCH", "ANOMALY", "RETRY_FAIL"}
KEY_FIELDS = ("算子类型", "数据类型", "数据量", "卡数")
STAGE_LABELS = {
    "complete": "完成", "completed": "流程结束", "environment": "环境检查",
    "prepare": "准备", "deployment": "部署", "api-build": "API 构建",
    "hccl-build": "HCCL 构建", "execution": "执行", "collection": "采集",
    "analysis": "解析", "algorithm": "算法验收", "measurement": "启动偏差检查",
    "retry": "异常重跑", "not_started": "未开始", "summary": "汇总",
    "publish": "发布结果", "algorithm-verification": "算法验收", "unknown": "未知",
    "api-collection": "API 采集", "hccl-collection": "HCCL 采集",
    "api-analysis": "API 解析", "hccl-analysis": "HCCL 解析",
}
RUN_LABELS = {"PASS": "全部通过", "NEEDS_REVIEW": "需要检查", "WITH_ISSUES": "存在问题", "INTERRUPTED": "已中断"}


def normalized_dtype(value):
    return str(value).lower().replace("bfp16", "bf16")


def split_csv(value):
    return [item for item in value.split(",") if item]


def absolute(value, base):
    if not value:
        return ""
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else Path(base) / path).resolve())


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_run_config(args):
    if args.ranks < 1 or args.npus_per_node < 1 or args.ranks % args.npus_per_node:
        raise ValueError("invalid ranks / npus-per-node")
    factor = common.float32_value(args.step_factor)
    if not math.isfinite(factor) or factor <= 1:
        raise ValueError("step factor must be finite and greater than 1")
    for threshold in (args.hccl_skew_threshold_us, args.api_skew_threshold_us):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("skew thresholds must be finite and non-negative")
    config = {key: value for key, value in vars(args).items()
              if key not in {"action", "original_args", "run_dir"}}
    config.update(schema_version=1, run_dir=str(args.run_dir.resolve()),
                  invocation_dir=str(args.invocation_dir.resolve()),
                  original_args=list(args.original_args or []), operators=split_csv(args.ops),
                  api_dtypes=[normalized_dtype(x) for x in split_csv(args.api_dtypes)],
                  hccl_dtypes=[normalized_dtype(x) for x in split_csv(args.hccl_dtypes)],
                  min_bytes=common.parse_size(args.min_bytes), max_bytes=common.parse_size(args.max_bytes),
                  step_factor=factor, requested_algorithm=args.requested_alg)
    config["ccu_probes"] = args.engine.startswith("ccu") and "--comm-only" in config["original_args"]
    config["probe_retry"] = config["ccu_probes"]
    for option in config["original_args"]:
        if option in {"--retry", "--no-retry"}:
            config["probe_retry"] = config["ccu_probes"] and option == "--retry"
    for key in ("launcher", "mpi_root", "hostfile", "topo_file"):
        config[key] = absolute(getattr(args, key), config["invocation_dir"])
    config.pop("ops", None)
    config.pop("requested_alg", None)
    plan, skipped = [], []
    for operator in config["operators"]:
        if operator not in OP_ALIASES:
            raise ValueError(f"unknown operator: {operator}")
        sizes = common.generate_data_sizes(config["min_bytes"], config["max_bytes"], factor, operator, args.ranks)
        for path_type in ("hccl", "api"):
            if args.mode not in (path_type, "all"):
                continue
            for dtype in config[path_type + "_dtypes"]:
                if path_type == "hccl" and operator == "AllToAllVWrite":
                    skipped.append(dict(path_type=path_type, operator=operator, dtype=dtype,
                                        reason="AllToAllVWrite 仅有 API 测试入口，无 hccl_test 基线二进制"))
                    continue
                if args.engine.startswith("ccu") and dtype == "int8" and operator in ("AllReduce", "ReduceScatter"):
                    skipped.append(dict(path_type=path_type, operator=operator, dtype=dtype,
                                        reason="CCU Benchmark 按现有配置跳过 AllReduce/ReduceScatter int8 组合"))
                    continue
                plan.extend(dict(path_type=path_type, operator=operator, dtype=dtype, bytes=size,
                                 ranks=args.ranks) for size in sizes)
    config["plan"] = plan
    config["skipped_combinations"] = skipped
    return config


def initialize_run(args):
    config = build_run_config(args)
    save_json(args.run_dir / "run_metadata.json", config)
    return config


def read_json(path, issues):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data
    except (OSError, ValueError) as exc:
        issues.append(f"读取 {path.name} 失败：{exc}")
        return None


def read_csv(path, issues):
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if any(None in row for row in rows):
            issues.append(f"{path} 包含多余 CSV 列，已忽略多余字段")
        return [{key: value for key, value in row.items() if key is not None} for row in rows]
    except (OSError, ValueError, csv.Error) as exc:
        issues.append(f"读取 {path} 失败：{exc}")
        return []


def record_key(row, verification=False):
    if verification:
        return str(row["operator"]), normalized_dtype(row["dtype"]), int(row["bytes"]), int(row["ranks"])
    return str(row["算子类型"]), normalized_dtype(row["数据类型"]), int(row["数据量"]), int(row["卡数"])


def case_records(root, issues):
    result = []
    for path in sorted((root / "initial").rglob("case_status.txt")):
        try:
            values = dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
            values.update(directory=str(path.parent), dtype=normalized_dtype(values.get("dtype", "")),
                          begin=common.parse_size(values["min_bytes"]), end=common.parse_size(values["max_bytes"]))
            result.append(values)
        except (OSError, ValueError, KeyError) as exc:
            issues.append(f"读取用例记录 {path} 失败：{exc}")
    return result


def case_matches(case, row, config):
    if (case.get("path_type"), case.get("operator"), case.get("dtype")) != (
        row["path_type"],
        row["operator"],
        row["dtype"],
    ):
        return False
    if not row.get("ranks") or row["ranks"] < 1:
        # Historical case markers do not record communicator size. They prove
        # a batch observation, not an aligned per-size execution plan.
        return case["begin"] <= row["bytes"] <= case["end"]
    if case.get("partition_sizes"):
        try:
            sizes = [int(value) for value in case["partition_sizes"].split(",")]
            return (
                len(sizes) in (1, 2)
                and sizes == sorted(set(sizes))
                and (sizes[0], sizes[-1]) == (case["begin"], case["end"])
                and row["bytes"] in sizes
            )
        except ValueError:
            return False
    try:
        sizes = common.generate_data_sizes(
            case["begin"],
            case["end"],
            config.get("step_factor", 2),
            row["operator"],
            row["ranks"],
        )
        return row["bytes"] in sizes
    except (ValueError, common.AnalysisError):
        return case["begin"] <= row["bytes"] <= case["end"]


def load_audits(root, issues):
    audits = []
    for path in sorted((root / "analysis").rglob("parse_audit.csv")):
        for row in read_csv(path, issues):
            audits.append((path, row))
    return audits


def audit_profile_paths(value, root, config):
    """Resolve a displayed profile path, including a moved run archive."""
    if not isinstance(value, str) or not value:
        return []
    profile = Path(value)
    original_root = Path(config.get("run_dir") or root).resolve()
    invocation = Path(config.get("invocation_dir") or root.parent).resolve()
    candidates = [profile] if profile.is_absolute() else [invocation / profile, root / profile]
    resolved = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_relative_to(original_root):
            candidate = root / candidate.relative_to(original_root)
        resolved.append(candidate)
    return resolved


def retry_directory(entry, root, config):
    value = entry.get("目录", "")
    if not isinstance(value, str) or not value:
        raise ValueError("重跑目录缺失")
    directory = Path(absolute(value, root))
    original_root = Path(config.get("run_dir") or root).resolve()
    if directory.is_relative_to(original_root):
        directory = root / directory.relative_to(original_root)
    directory = directory.resolve()
    directory.relative_to(root / "retries")
    return directory


def matching_audits(root, selected, row, audits, issues, config=None):
    config = config or {}
    selected_dir = Path(selected["directory"])
    if "retries" in selected_dir.relative_to(root).parts:
        return [(path, item) for path in sorted((selected_dir / "analysis").rglob("parse_audit.csv"))
                for item in read_csv(path, issues)
                if item.get("路径类型", row["path_type"]) == row["path_type"]
                and item.get("算子类型", row["operator"]) == row["operator"]
                and normalized_dtype(item.get("数据类型", row["dtype"])) == row["dtype"]]
    result = []
    analysis_root = root / "analysis" / row["path_type"]
    for path, item in audits:
        if (item.get("路径类型"), item.get("算子类型"), normalized_dtype(item.get("数据类型", ""))) != (
                row["path_type"], row["operator"], row["dtype"]):
            continue
        if not path.is_relative_to(analysis_root):
            continue
        # Both launchers append isolated-size audits to one shared CSV. The
        # per-row profile location, not the CSV's directory, owns the sample.
        profiles = audit_profile_paths(item.get("Profiling JSON", ""), root, config)
        if any(profile.is_relative_to(selected_dir) for profile in profiles):
            try:
                entries = [common.entry_capture.metadata(profile) for profile in profiles]
            except (ValueError, OSError, KeyError) as exc:
                issues.append(f"CCU采集归属无效：{exc}")
                continue
            if any(value is not None for value in entries) and not any(
                    value is not None and value["requested_bytes"] == row["bytes"] for value in entries):
                continue
            result.append((path, item))
        elif not profiles:
            issues.append(f"解析审计缺少可归属的 Profiling JSON 路径：{path}")
    return result


def audit_coverage(root, selected, audits, expected, config):
    """One parser audit per rank must identify a distinct PROF_* directory.

    Use the full archive path: physical device IDs may repeat across nodes.
    Raw audits can name the PROF directory itself; exported audits name a
    descendant JSON. Neither duplicate rows nor multiple JSONs count twice.
    """
    profiles = set()
    unknown = 0
    selected_dir = Path(selected["directory"])
    for _, item in audits:
        identities = set()
        for profile in audit_profile_paths(item.get("Profiling JSON", ""), root, config):
            if not profile.is_relative_to(selected_dir):
                continue
            for parent in (profile, *profile.parents):
                if parent == selected_dir:
                    break
                if parent.name.startswith("PROF_"):
                    identities.add(parent)
                    break
        if len(identities) == 1:
            profiles.update(identities)
        else:
            unknown += 1
    duplicate_count = len(audits) - unknown - len(profiles)
    if not expected or unknown or duplicate_count or len(profiles) != expected:
        reason = (
            f"解析审计覆盖待确认：唯一 Profiling 数 {len(profiles)}，预期 {expected or '未知'}"
            f"，重复记录 {duplicate_count}，无法归属记录 {unknown}"
        )
    else:
        reason = ""
    return len(profiles), reason


def required_metrics(config, path_type, headers):
    ccu = config.get("engine", "").startswith("ccu") or any("loopgroup" in name for name in headers)
    if path_type == "hccl":
        fields = ["hccl通信耗时(us)", "hccl通信带宽(GB/s)", "hccl首通信任务启动偏差p95(us)", "hccl首通信任务启动偏差max(us)"]
        if ccu:
            fields.append("hccl loopgroup耗时(us)")
    elif ccu:
        fields = ["api通信耗时(us)", "api通信带宽(GB/s)", "api loopgroup耗时(us)",
                  "api kernel启动偏差p95(us)", "api kernel启动偏差max(us)"]
    else:
        fields = ["api头开销(us)", "api展开耗时(us)", "api通信耗时(us)", "api通信带宽(GB/s)",
                  "api尾开销(us)", "api kernel耗时(us)", "api kernel启动偏差p95(us)", "api kernel启动偏差max(us)"]
    if config.get("ranks", 1) > config.get("npus_per_node", config.get("ranks", 1)) or any(
            name.startswith(path_type) and "跨节点" in name for name in headers):
        fields.extend([f"{path_type}跨节点{'首通信任务' if path_type == 'hccl' else 'kernel'}启动残差{suffix}(us)"
                       for suffix in ("p95", "max")])
    return fields


def missing_metrics(config, fields, metrics):
    allowed_na = {"api展开耗时(us)", "api kernel耗时(us)"} if config.get("measurement_mode") == "comm_only" else set()
    # The CCU parser marks loopgroup fields NA when the actual executor is AICPU.
    allowed_na.update(name for name in fields if "loopgroup" in name)
    missing = []
    for field in fields:
        value = str(metrics.get(field, "")).strip()
        if value == "NA" and field in allowed_na:
            continue
        try:
            valid = bool(value) and math.isfinite(float(value)) and float(value) >= 0
        except ValueError:
            valid = False
        if not valid:
            missing.append(field)
    return missing


def rerun_command(config, row):
    if not config.get("launcher") or not config.get("invocation_dir"):
        return ""
    args = ["bash", config["launcher"], "--mode", row["path_type"], "--ops", OP_ALIASES.get(row["operator"], row["operator"]),
            "-d", row["dtype"], "-n", str(row["ranks"]), "-p", str(config.get("npus_per_node", row["ranks"])),
            "-b", str(row["bytes"]), "-e", str(row["bytes"]), "-f", str(config.get("step_factor", 2))]
    if config.get("mpi_root"):
        args.extend(["--mpich-dir", config["mpi_root"]])
    if config.get("hostfile"):
        args.extend(["--hostfile", config["hostfile"], "--ssh-user", config.get("ssh_user", "root")])
    if config.get("enable_multinode_skew_retry"):
        args.append("--enable-multinode-skew-retry")
    for path_type, default in (("hccl", 200), ("api", 50)):
        args.extend(["--" + path_type + "-skew-threshold-us", str(config.get(path_type + "_skew_threshold_us", default))])
    if config.get("engine", "").startswith("ccu"):
        args.extend(["--ccu-mode", config["engine"]])
        for option in ("topo_file", "soc"):
            if config.get(option):
                args.extend(["--" + option.replace("_", "-"), config[option]])
        if config.get("retry"):
            args.append("--retry")
        elif not config.get("probe_retry"):
            args.append("--no-retry")
        if config.get("collect_alg"):
            args.append("--collect-alg")
    elif config.get("reduce_op", "sum") != "sum":
        args.extend(["--op", config["reduce_op"]])
    if row["path_type"] == "api":
        args.extend(["--batch-mode", str(config.get("batch_mode", 1))])
        if config.get("requested_algorithm"):
            args.extend(["--alg", config["requested_algorithm"]])
        args.extend(["--sync", config.get("sync", "mpi")])
        if config.get("ccu_probes"):
            args.append("--comm-only")
        elif not config.get("engine", "").startswith("ccu"):
            if config.get("measurement_mode") == "comm_only":
                args.append("--comm-only")
    if config.get("skip_build"):
        args.append("--skip-build")
    if config.get("rebuild"):
        args.append("--rebuild")
    return "cd " + shlex.quote(config["invocation_dir"]) + " && " + shlex.join(args)


def skew_anomalous(config, path_type, metrics):
    prefix = "hccl首通信任务" if path_type == "hccl" else "api kernel"
    try:
        p95 = float(metrics[prefix + "启动偏差p95(us)"])
        maximum = float(metrics[prefix + "启动偏差max(us)"])
        threshold = float(config.get(path_type + "_skew_threshold_us", 200 if path_type == "hccl" else 50))
        return math.isfinite(p95) and math.isfinite(maximum) and maximum > threshold and (maximum > 2 * p95 or p95 > threshold)
    except (KeyError, TypeError, ValueError):
        return False


def build_report(run_dir, exit_code=None, phase="unknown"):
    root = Path(run_dir).resolve()
    issues = []
    config = read_json(root / "run_metadata.json", issues) or {}
    if not config:
        issues.append("缺少运行元数据：只能展示已观察结果，完整计划和未执行点数未知。")
    for skipped in config.get("skipped_combinations", []):
        issues.append(f"跳过 {skipped['path_type']}/{skipped['operator']}/{skipped['dtype']}：{skipped['reason']}")
    summaries = read_csv(root / "analysis" / "summary.csv", issues)
    summary_map, duplicates = {}, set()
    for item in summaries:
        try:
            key = record_key(item)
            if key in summary_map:
                duplicates.add(key)
            else:
                summary_map[key] = item
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"性能表含无效主键：{exc}")
    verification = read_json(root / "analysis" / "algorithm_verification.json", issues) or {}
    verified, duplicate_verifications = {}, set()
    verification_rows = verification.get("rows", [])
    if not isinstance(verification_rows, list):
        issues.append("算法验收的 rows 结构无效，不能作为命中证据")
        verification_rows = []
    for item in verification_rows:
        try:
            key = record_key(item, True)
            if key in verified:
                duplicate_verifications.add(key)
            else:
                verified[key] = item
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"算法验收含无效主键：{exc}")
    cases = case_records(root, issues)
    audits = load_audits(root, issues)
    retries = defaultdict(list)
    for item in read_csv(root / "retry_history.csv", issues):
        try:
            key = (item["路径"], item["算子类型"], normalized_dtype(item["数据类型"]), int(item["数据量"]))
            retries[key].append(item)
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"重跑记录含无效主键：{exc}")
    anomalies = set()
    anomaly_path = root / "anomalies.tsv"
    if anomaly_path.is_file():
        for line in anomaly_path.read_text(encoding="utf-8", errors="replace").splitlines():
            columns = line.split("\t")
            try:
                anomalies.add((columns[0], columns[1], normalized_dtype(columns[2]), int(columns[3])))
            except (IndexError, ValueError):
                issues.append("anomalies.tsv 含无效条目")
    plan = config.get("plan")
    points = list(plan or [])
    if plan is None:
        observed = {}
        for key, item in summary_map.items():
            for path_type in ("hccl", "api"):
                if any(str(value).strip() for name, value in item.items() if name.startswith(path_type)):
                    observed[(path_type,) + key] = dict(path_type=path_type, operator=key[0], dtype=key[1], bytes=key[2], ranks=key[3])
        for case in cases:
            if not any(case_matches(case, row, config) for row in observed.values()):
                observed[(case.get("path_type"), case.get("operator"), case["dtype"], case["begin"], None)] = dict(
                    path_type=case.get("path_type", ""), operator=case.get("operator", ""), dtype=case["dtype"],
                    bytes=case["begin"], max_bytes=case["end"], ranks=None, observation_scope="case_range")
        points = list(observed.values())
    rows = []
    for point in points:
        row = dict(point)
        row["dtype"] = normalized_dtype(row["dtype"])
        key = row["operator"], row["dtype"], int(row["bytes"]), int(row["ranks"] or 0)
        summary = summary_map.get(key, {})
        path_type = row["path_type"]
        row["metrics"] = {name: value for name, value in summary.items()
                          if name.startswith(path_type) and name != path_type + "算法"}
        row["requested_algorithm"] = config.get("requested_algorithm", "") if path_type == "api" else ""
        row["actual_algorithm"] = summary.get(path_type + "算法", "") or ""
        row["algorithm_status"] = "OBSERVED" if row["actual_algorithm"] else "NOT_COLLECTED"
        row["algorithm_reason"] = ""
        check = verified.get(key) if path_type == "api" else None
        if row["requested_algorithm"]:
            row["algorithm_status"] = "UNCONFIRMED"
            row["algorithm_reason"] = "缺少该点的算法验收记录"
            if check:
                row["algorithm_status"] = check.get("verification_status", "UNCONFIRMED")
                row["algorithm_reason"] = check.get("reason", "")
                if key in duplicate_verifications:
                    row["algorithm_status"] = "UNCONFIRMED"
                    row["algorithm_reason"] = "算法验收存在重复主键，不能确定采用哪一条证据"
                elif check.get("requested_config") != row["requested_algorithm"]:
                    row["algorithm_status"] = "UNCONFIRMED"
                    row["algorithm_reason"] = "算法验收中的请求配置与本轮配置不一致"
                elif row["algorithm_status"] not in ("MATCHED", "CONFIRMED", "UNCONFIRMED", "FALLBACK", "MISMATCH"):
                    row["algorithm_status"] = "UNCONFIRMED"
                    row["algorithm_reason"] = "算法验收状态未知"
                if check.get("actual_executor") and row["actual_algorithm"] and check["actual_executor"] != row["actual_algorithm"]:
                    row["algorithm_status"] = "UNCONFIRMED"
                    row["algorithm_reason"] = "性能表与算法验收中的实际执行器不一致"
        elif path_type == "api" and not row["actual_algorithm"] and (
                config.get("engine") == "aicpu_ts" or config.get("collect_alg")):
            row["algorithm_status"] = "UNCONFIRMED"
            row["algorithm_reason"] = "本轮要求采集算法，但性能表中未解析到实际算法"
        initial = [case for case in cases if case_matches(case, row, config)]
        selected = initial[0] if len(initial) == 1 else None
        history = retries.get((path_type, row["operator"], row["dtype"], row["bytes"]), [])
        row["retries"] = history
        accepted = [entry for entry in history if entry.get("状态") == "PASS"
                    and entry.get("是否采用", "yes") == "yes"]
        retry_evidence_error = ""
        if accepted:
            # New histories explicitly distinguish valid candidates from adopted
            # attempts. Legacy PASS rows retain their original adoption meaning.
            try:
                directory = retry_directory(accepted[-1], root, config)
                values = dict(line.split("=", 1) for line in (directory / "case_status.txt").read_text(encoding="utf-8").splitlines() if "=" in line)
                if values.get("status") != "PASS" or (values.get("path_type"), values.get("operator"), normalized_dtype(values.get("dtype", ""))) != (
                        path_type, row["operator"], row["dtype"]) or common.parse_size(values["min_bytes"]) != row["bytes"] or common.parse_size(values["max_bytes"]) != row["bytes"]:
                    raise ValueError("重跑用例与主表数据点不一致")
                selected = dict(values, directory=str(directory))
            except (OSError, KeyError, ValueError) as exc:
                selected = None
                retry_evidence_error = f"无法确认已采用的重跑批次：{exc}"
                issues.append(retry_evidence_error)
        row["selected_attempt"] = selected["directory"] if selected else ""
        row["case_status"] = selected.get("status", "") if selected else ""
        fields = required_metrics(config, path_type, summary)
        absent = missing_metrics(config, fields, row["metrics"])
        if path_type == "api" and config.get("ccu_probes"):
            from benchmark_ccu_probe_retry import quality
            try:
                row["probe_quality"] = quality(row["metrics"])
                classification = row["probe_quality"]["classification"]
                row["probe_warning"] = (
                    "探针低覆盖，保留五段与有效常规性能" if classification == "low_coverage"
                    else "探针覆盖不足，五段不展示，有效常规性能保留" if classification == "unavailable"
                    else ""
                )
            except ValueError as error:
                absent.append(str(error))
        row["metrics_complete"] = not absent and bool(summary)
        matched_audits = matching_audits(root, selected, row, audits, issues, config) if selected else []
        failed_audits = [(path, item) for path, item in matched_audits if item.get("状态") != "PASS"]
        row["audit_count"] = len(matched_audits)
        row["audit_profile_count"], coverage_issue = audit_coverage(
            root, selected, matched_audits, row.get("ranks"), config
        ) if selected else (0, "")
        row["audit_scope"] = "selected_case" if accepted or config.get("batch_mode") == 0 else "batch"
        row.update(status="PASS", stage="complete", reason="", performance_valid=False)
        if key in duplicates:
            row.update(status="PARSE_FAIL", stage="analysis", reason="性能表存在重复主键，不能确定采用哪一行")
        elif selected and selected.get("status") == "TIMEOUT":
            scope = f"，批次范围 {selected.get('min_bytes', '?')}..{selected.get('max_bytes', '?')} B，无法断言各档均已执行"
            row.update(status="TIMEOUT", stage="execution", reason="MPI 用例超过执行时限" + scope)
        elif selected and selected.get("status") != "PASS":
            detail = selected.get("exit_code", "unknown")
            stage = "collection" if detail.startswith(("artifact_", "profile_count_")) else "execution"
            row.update(status="FAILED", stage=stage, reason=f"用例状态 {selected.get('status', '未知')}，返回值 {detail}")
        elif not selected:
            not_started_stage = phase if any(name in phase for name in ("environment", "prepare", "preparation", "build", "deploy")) else "not_started"
            row.update(status="UNCONFIRMED" if any(row["metrics"].values()) else "NOT_RUN",
                       stage="analysis" if any(row["metrics"].values()) else not_started_stage,
                       reason=retry_evidence_error or ("缺少唯一的已完成用例记录" if any(row["metrics"].values()) else "没有执行记录或有效性能结果；请查看运行/构建日志"))
        elif absent:
            row.update(status="PARSE_FAIL", stage="analysis", reason="缺少有效字段：" + "、".join(absent))
        elif failed_audits:
            row.update(status="PARSE_FAIL", stage="analysis", reason="所采用批次的解析审计未通过（范围：" + row["audit_scope"] + "）")
        elif not matched_audits or not config:
            row.update(status="UNCONFIRMED", stage="analysis", reason="缺少所采用批次的解析审计" if not matched_audits else "缺少原始运行元数据，完整性待确认")
        elif coverage_issue:
            row.update(status="UNCONFIRMED", stage="analysis", reason=coverage_issue)
        else:
            row["performance_valid"] = True
            if row["algorithm_status"] in ("FALLBACK", "MISMATCH", "UNCONFIRMED"):
                row.update(status=row["algorithm_status"], stage="algorithm", reason=row["algorithm_reason"])
            if row["status"] not in ("FALLBACK", "MISMATCH") and (
                    (accepted and accepted[-1].get("是否仍异常") == "yes") or
                    skew_anomalous(config, path_type, row["metrics"]) or
                    (not accepted and (path_type, row["operator"], row["dtype"], row["bytes"]) in anomalies)):
                row.update(status="ANOMALY", stage="measurement", reason="所采用结果的启动偏差仍超过配置阈值")
            elif row["status"] == "PASS" and any(
                    entry.get("状态") != "PASS" and entry.get("重跑原因") != "probe_missing"
                    for entry in history):
                row.update(status="RETRY_FAIL", stage="retry", reason="有重跑失败；当前性能保留所采用的有效批次，详情见重跑记录")
        logs = []
        if selected:
            logs.append(dict(label="用例输出", path=str(Path(selected["directory"]) / "stdout.log")))
            logs.append(dict(label="用例状态", path=str(Path(selected["directory"]) / "case_status.txt")))
        for path in sorted({path for path, _ in matched_audits}):
            logs.append(dict(label="解析审计", path=str(path)))
            log = path.parent / "analysis.log"
            if log.is_file():
                logs.append(dict(label="解析日志", path=str(log)))
        if row["requested_algorithm"] and (root / "analysis" / "algorithm_verification.json").is_file():
            logs.append(dict(label="算法验收", path=str(root / "analysis" / "algorithm_verification.json")))
        for entry in history:
            try:
                directory = retry_directory(entry, root, config)
            except (OSError, ValueError) as exc:
                issues.append(f"重跑 {entry.get('尝试次数', '?')} 的诊断目录无法归属到本轮：{exc}")
                continue
            for label, filename in (("输出", "stdout.log"), ("状态", "case_status.txt"),
                                    ("解析日志", "analysis/analysis.log"), ("解析审计", "analysis/parse_audit.csv")):
                logs.append(dict(label=f"重跑 {entry.get('尝试次数', '?')} {label}", path=str(directory / filename)))
        if not selected:
            logs.extend(dict(label="构建日志：" + path.name, path=str(path)) for path in sorted((root / "build").glob("*.log")))
            path = root / "analysis" / path_type / "analysis.log"
            logs.append(dict(label="解析日志", path=str(path)))
        row["logs"] = [item for item in logs if Path(item["path"]).is_file()]
        row["rerun_command"] = rerun_command(config, row)
        row["status_detail"] = describe_row(row)
        rows.append(row)
    benchmark_log = root / "benchmark.log"
    if benchmark_log.is_file():
        messages = [line for line in benchmark_log.read_text(encoding="utf-8", errors="replace").splitlines()
                    if any(tag in line for tag in ("[FATAL]", "[WARNING]", "[ERROR]"))]
        issues.extend(messages[-30:])
    by_status = Counter(row["status"] for row in rows)
    counts = dict(planned=len(plan) if plan is not None else None, observed=len(rows),
                  completed=sum(row["case_status"] == "PASS" for row in rows),
                  terminal_records=sum(row["case_status"] in ("PASS", "FAILED", "TIMEOUT") for row in rows),
                  performance_valid=sum(row["performance_valid"] for row in rows), passed=by_status["PASS"],
                  failed=sum(by_status[state] for state in FAILURES), not_run=by_status["NOT_RUN"],
                  unconfirmed=by_status["UNCONFIRMED"], anomalous=by_status["ANOMALY"],
                  retry_failed=by_status["RETRY_FAIL"], skipped_combinations=len(config.get("skipped_combinations", [])), by_status=dict(by_status))
    artifacts = [dict(label="运行日志", path=str(benchmark_log)),
                 dict(label="性能总表", path=str(root / "analysis" / "summary.csv")),
                 dict(label="重跑记录", path=str(root / "retry_history.csv")),
                 dict(label="CCU补采策略对照", path=str(root / "ccu_probe_retries.json")),
                 dict(label="补采前原始总表", path=str(root / "analysis/probe_retry_original.csv"))]
    for path_type in ("api", "hccl"):
        artifacts.append(dict(label=path_type.upper() + " 测试打屏",
                              path=str(root / "initial" / path_type / f"prof_{path_type}.txt")))
    artifacts.extend(dict(label="构建：" + path.name, path=str(path)) for path in sorted((root / "build").glob("*.log")))
    artifacts = [item for item in artifacts if Path(item["path"]).is_file()]
    run_status = "PASS" if exit_code == 0 and rows and all(row["status"] == "PASS" for row in rows) else "NEEDS_REVIEW"
    if exit_code not in (None, 0):
        run_status = "INTERRUPTED" if exit_code in (130, 143) else "WITH_ISSUES"
    return dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(),
                run=dict(directory=str(root), metadata_available=bool(config), exit_code=exit_code, phase=phase,
                         status=run_status, config=config), counts=counts, rows=rows,
                issues=list(dict.fromkeys(issues)), artifacts=artifacts)


def render_html(report, output):
    from benchmark_report_view import RESULTS_STYLE, render_results
    esc = lambda value: html.escape(str(value), quote=True)
    def link(item):
        relative = os.path.relpath(item["path"], output.parent)
        return '<a href="' + esc(quote(relative, safe="/")) + '">' + esc(item["label"]) + '</a>'
    counts, run = report["counts"], report["run"]
    config = run["config"]
    cards = [("计划点数", counts["planned"] if counts["planned"] is not None else "未知"),
             ("采集完成", counts["completed"]), ("性能可用", counts["performance_valid"]),
             ("通过", counts["passed"]), ("失败/异常", counts["failed"]),
             ("待确认", counts["unconfirmed"]), ("未执行", counts["not_run"])]
    summary = '引擎 ' + str(config.get("engine", "未知")) + ' · 模式 ' + str(config.get("mode", "未知")) + ' · 同步 ' + str(config.get("sync", "未知")) + ' · 测量 ' + str(config.get("measurement_mode", "未知"))
    html_text = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Benchmark 运行总览</title><style>
:root{font-family:system-ui,-apple-system,"PingFang SC",sans-serif;color:#172334;background:#f4f6fa}body{margin:0;padding:28px}main{max-width:1600px;margin:auto}h1{margin:0 0 10px;font-size:28px}p{line-height:1.6}.muted{color:#66758a;font-size:13px}.cards{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}.card{background:white;border:1px solid #dfe5ed;border-radius:10px;padding:14px 22px;min-width:105px}.card strong{display:block;font-size:26px;margin-top:5px}.tools{display:flex;gap:12px;margin:18px 0}input,select,button{font:inherit;border:1px solid #cad3e0;border-radius:6px;padding:8px;background:white}input{min-width:250px}.table{overflow:auto;border:1px solid #dfe5ed;border-radius:10px;background:white}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:12px;vertical-align:top;text-align:left;border-bottom:1px solid #e6ebf1;min-width:85px}th{background:#eaf0f7;position:sticky;top:0}td:nth-child(5),td:nth-child(6){min-width:200px}details{margin:8px 0;max-width:530px}summary{cursor:pointer;color:#24548e}pre{overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f8;padding:12px}a{color:#245ba4;overflow-wrap:anywhere}.badge{display:inline-block;padding:3px 8px;border-radius:5px;background:#fff1d0;color:#825500}.PASS{background:#ddf5e8;color:#12653b}.TIMEOUT,.FAILED,.PARSE_FAIL,.FALLBACK,.MISMATCH,.ANOMALY{background:#fde4e2;color:#9d2520}.notice{padding:12px 16px;background:#fff5d9;border-radius:8px}.issues{background:white;padding:16px;border-radius:8px;margin-top:20px;overflow-wrap:anywhere}li{margin:7px 0}@media(max-width:650px){body{padding:14px}.tools{flex-wrap:wrap}input{min-width:170px}}
.help{max-width:none;background:white;border:1px solid #dfe5ed;border-radius:10px;padding:16px 20px;margin:18px 0}.help h2{font-size:19px;margin:0 0 10px}.help details{max-width:none}.metric-guide{overflow:auto}.metric-guide table{font-size:13px}.metric-guide td,.metric-guide th{min-width:160px}.metric-guide th{position:static}.metric-guide td:first-child{font-weight:600}.row-guidance{max-width:360px}abbr[title]{text-decoration:underline dotted;text-underline-offset:3px;cursor:help}
''' + RESULTS_STYLE + '''</style><main><h1>Benchmark 运行总览</h1>'''
    html_text += '<p class="muted">' + esc(run["directory"]) + '<br>' + esc(summary) + '</p>'
    html_text += '<p>作业状态：<b>' + esc(RUN_LABELS.get(run["status"], run["status"])) + '</b> · 退出码：' + esc(run["exit_code"] if run["exit_code"] is not None else "未知（离线快照）") + ' · 最后阶段：' + esc(STAGE_LABELS.get(run["phase"], run["phase"])) + '</p>'
    html_text += '<p>' + ' · '.join(link(item) for item in report["artifacts"]) + '</p>'
    html_text += '<div class="cards">' + ''.join('<div class="card">' + esc(name) + '<strong>' + esc(value) + '</strong></div>' for name, value in cards) + '</div>'
    html_text += '<p class="notice">按“路径 × 算子 × dtype × 数据量”计数，同一轮 API 与 HCCL 分开统计。性能可用与算法命中分别判断；“待确认”不会被当作命中。重跑记录展示历史尝试，当前指标来自原性能总表。</p>'
    html_text += render_report_help(config)
    html_text += render_results(report, link=link, status_labels=LABELS, stage_labels=STAGE_LABELS)
    if report["issues"]:
        html_text += '<details class="issues"><summary>运行诊断（' + str(len(report["issues"])) + '）</summary><ul>' + ''.join('<li>' + esc(message) + '</li>' for message in report["issues"]) + '</ul></details>'
    html_text += '</main></html>'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(html_text, encoding="utf-8")
    temporary.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("init", "preview", "check"):
        init = sub.add_parser(action, help={"init": "Archive the normalized run plan", "preview": "Preview without building or running", "check": "Preview and check local prerequisites"}[action])
        init.add_argument("--run-dir", type=Path, default=Path.cwd(), required=action == "init")
        init.add_argument("--launcher", required=True)
        init.add_argument("--invocation-dir", type=Path, required=True)
        init.add_argument("--engine", choices=("aicpu_ts", "ccu_ms", "ccu_sched"), required=True)
        init.add_argument("--mode", choices=("api", "hccl", "all"), required=True)
        init.add_argument("--ops", required=True)
        init.add_argument("--api-dtypes", default="")
        init.add_argument("--hccl-dtypes", default="")
        init.add_argument("--ranks", type=int, required=True)
        init.add_argument("--npus-per-node", type=int, required=True)
        init.add_argument("--min-bytes", required=True)
        init.add_argument("--max-bytes", required=True)
        init.add_argument("--step-factor", default="2")
        init.add_argument("--batch-mode", type=int, choices=(0, 1), default=1)
        init.add_argument("--sync", choices=("mpi", "device"), default="mpi")
        init.add_argument("--measurement-mode", choices=("normal", "comm_only"), default="normal")
        init.add_argument("--hccl-skew-threshold-us", type=float, default=200)
        init.add_argument("--api-skew-threshold-us", type=float, default=50)
        for name, default in (("requested-alg", ""), ("mpi-root", ""), ("hostfile", ""), ("ssh-user", "root"),
                              ("topo-file", ""), ("soc", ""), ("reduce-op", "sum")):
            init.add_argument("--" + name, default=default)
        for name in ("collect-alg", "skip-build", "rebuild", "retry", "enable-multinode-skew-retry"):
            init.add_argument("--" + name, action="store_true")
        init.add_argument("--original-args", nargs=argparse.REMAINDER, default=[])
    render = sub.add_parser("render", help="Regenerate an overview from an existing run archive")
    render.add_argument("--run-dir", type=Path, required=True)
    render.add_argument("--exit-code", type=int)
    render.add_argument("--phase", default="unknown")
    render.add_argument("--publish-html", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action in ("init", "preview", "check"):
            if args.action == "init":
                initialize_run(args)
                return 0
            from benchmark_preflight import preview_run
            return preview_run(build_run_config(args), check=args.action == "check")
        output = args.run_dir.resolve() / "analysis" / "run_overview.html"
        # An offline redraw should retain an outcome recorded by the launcher.
        previous = read_json(output.with_suffix(".json"), []) or {}
        previous_run = previous.get("run", {})
        if previous.get("schema_version") == 1 and isinstance(previous_run, dict):
            if args.exit_code is None:
                args.exit_code = previous_run.get("exit_code")
            if args.phase == "unknown":
                args.phase = previous_run.get("phase", "unknown")
        report = build_report(args.run_dir, args.exit_code, args.phase)
        save_json(output.with_suffix(".json"), report)
        render_html(report, output)
        if args.publish_html:
            render_html(report, args.publish_html.resolve())
        from benchmark_report_bundle import export_bundle
        bundle_html, bundle_zip = export_bundle(report, args.run_dir.resolve(), renderer=render_html)
        counts = report["counts"]
        planned = counts["planned"] if counts["planned"] is not None else "unknown"
        print(f"run overview: planned={planned}, completed={counts['completed']}, performance_valid={counts['performance_valid']}, "
              f"pass={counts['passed']}, failed={counts['failed']}, unconfirmed={counts['unconfirmed']}, not_run={counts['not_run']}")
        print(f"run overview HTML: {bundle_html}")
        print(f"离线报告下载目录: {bundle_html.parent}")
        print(f"离线报告压缩包: {bundle_zip}")
        print("下载并解压 report.zip，用本地浏览器打开 report/index.html；重跑命令在原远程环境执行。")
        return 0
    except (OSError, ValueError, TypeError, KeyError, common.AnalysisError) as exc:
        print(f"[ERROR] Cannot generate run overview: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
