#!/usr/bin/env python3
"""Parse raw HCCL or HCCL API AICPU profiling phase timings.

The input directory is scanned recursively for complete ``PROF_*`` outputs.
Raw AICPU/STARS records provide the task boundaries without ``msprof --export``.
Co-located logs provide API executor metadata, while HCCL printed results
provide the summary communication time and bandwidth.
"""

from __future__ import annotations

import argparse
import importlib.util
import bisect
import csv
import dataclasses
import datetime
import itertools
import json
import math
import os
import re
import sqlite3
import statistics
import struct
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


_mode_spec = importlib.util.spec_from_file_location(
    "hccl_measurement_mode", Path(__file__).with_name("measurement_mode.py")
)
measurement = importlib.util.module_from_spec(_mode_spec)
_mode_spec.loader.exec_module(measurement)

_inlier_spec = importlib.util.spec_from_file_location(
    "hccl_inlier_statistics", Path(__file__).with_name("inlier_statistics.py")
)
inlier_statistics = importlib.util.module_from_spec(_inlier_spec)
_inlier_spec.loader.exec_module(inlier_statistics)

_entry_spec = importlib.util.spec_from_file_location(
    "hccl_ccu_entry_capture", Path(__file__).with_name("ccu_entry_capture.py")
)
entry_capture = importlib.util.module_from_spec(_entry_spec)
_entry_spec.loader.exec_module(entry_capture)

PROBE_INLIER_FIELDS = (
    "api_algorithm_us", "api_kfc_head_us", "api_kfc_load_us",
    "api_kfc_signal_us", "api_kfc_tail_us",
)
INLIER_FIELDS = ("api_communication_us", *PROBE_INLIER_FIELDS)
# The CCU front-end replaces this with its five probe fields: its final
# communication time comes from bench Wait/Event, not this parser's span.
INLIER_SUMMARY_FIELDS = ("api_communication_us",)

DEFAULT_WARMUP_ITERS = 10
DEFAULT_ITERS = 20
DEFAULT_JOBS = 4
API_LAUNCH_MODE_ACLNN = "aclnn"
API_LAUNCH_MODE_MC2_AICPU_DIRECT = "mc2_aicpu_direct"
API_LAUNCH_MODES = (API_LAUNCH_MODE_ACLNN, API_LAUNCH_MODE_MC2_AICPU_DIRECT)
# Measured-loop rank sync mode of the collected API run ("device"/"mpi"),
# mirroring the benchmark's -s/--sync option. In device mode the test submits
# one align op (same operator, tiny size, repeatable executor, control stream)
# before each measured iteration: that adds one align kernel per iteration to
# the trace and one build-time [MC2_ALG_INFO] resource record per run, both of
# which change the counts the parsers rely on.


def resolved_sync_mode(profile: Any) -> str:
    """Return the effective measured-loop sync mode for one profile.

    Non-api profiles (including hccl baselines) always resolve to "mpi" —
    an explicit ``--sync device`` never crosses over. The explicit value is
    carried on the profile (``profile.sync_mode``, set in run_analysis) so
    it survives the pickle trip into forkserver parse workers. "auto"
    (default) resolves an api profile from the nearest benchmark
    case_status.txt ``sync=`` marker.
    """
    if getattr(profile, "path_type", "") != "api":
        return "mpi"
    explicit = getattr(profile, "sync_mode", "auto")
    if explicit in ("device", "mpi"):
        return explicit
    anchor = getattr(profile, "raw_profile_root", None) or getattr(
        profile, "json_path", None
    )
    if anchor is None:
        return "mpi"
    current = lexical_absolute(anchor if anchor.is_dir() else anchor.parent)
    while True:
        marker = current / BENCHMARK_CASE_STATUS_FILENAME
        if marker.is_file():
            try:
                for line in marker.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    key, separator, value = line.partition("=")
                    if separator and key.strip() == "sync":
                        value = value.strip()
                        return value if value in ("device", "mpi") else "mpi"
            except OSError:
                return "mpi"
            return "mpi"
        if current == current.parent:
            return "mpi"
        current = current.parent


def _drop_align_entries(
    entries: Sequence[Any],
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    calls_per_size: int,
) -> list[Any]:
    """Drop align-op entries from the per-size [warmup..][align,measured]* layout.

    Device-sync runs submit one same-operator tiny align op before each
    measured iteration; it is indistinguishable by name, so entries are paired
    by position (align first) and the align entries dropped, restoring the
    no-align expected-count layout.
    """
    per_size = calls_per_size + iters
    kept: list[Any] = []
    for size_index in range(len(sizes)):
        block = entries[size_index * per_size:(size_index + 1) * per_size]
        kept.extend(block[:warmup_iters])
        kept.extend(block[warmup_iters + 1:warmup_iters + 1 + 2 * iters:2])
    return kept
PROGRESS_PROF_DIR_INTERVAL = 100
PROGRESS_DIRECTORY_INTERVAL = 1000
PROFILE_SCAN_OVERLAP_BYTES = 64 * 1024
JSON_STREAM_CHUNK_CHARS = 4 * 1024 * 1024
BUF_ALIGN_SIZE = 512
BUF_ALIGN_LINE = 16 * 1024 * 1024
TIME_QUANT = Decimal("0.001")

SUPPORTED_DTYPES = {
    "int8",
    "int16",
    "int32",
    "fp16",
    "fp32",
    "int64",
    "uint64",
    "uint8",
    "uint16",
    "uint32",
    "fp64",
    "bfp16",
    "bf16",
    "int128",
    "hif8",
    "fp8e4m3",
    "fp8e5m2",
    "fp8e8m0",
}

PROFILER_DTYPE_MAP = {
    "INT8": "int8",
    "INT16": "int16",
    "INT32": "int32",
    "FLOAT16": "fp16",
    "FP16": "fp16",
    "FLOAT": "fp32",
    "FLOAT32": "fp32",
    "FP32": "fp32",
    "INT64": "int64",
    "UINT64": "uint64",
    "UINT8": "uint8",
    "UINT16": "uint16",
    "UINT32": "uint32",
    "DOUBLE": "fp64",
    "FLOAT64": "fp64",
    "FP64": "fp64",
    "BF16": "bf16",
    "BFP16": "bf16",
    "BFLOAT16": "bf16",
    "INT128": "int128",
    "HIF8": "hif8",
    "FLOAT8_E4M3FN": "fp8e4m3",
    "FP8E4M3": "fp8e4m3",
    "FLOAT8_E5M2": "fp8e5m2",
    "FP8E5M2": "fp8e5m2",
    "FP8E8M0": "fp8e8m0",
}

SUPPORTED_OPERATORS = (
    "AllGather",
    "AllReduce",
    "ReduceScatter",
    "AllToAllVWrite",
    "AllToAllV",
    "AllToAll",
)
ALIGN_OPERATORS = {"AllGather", "ReduceScatter", "AllToAll", "AllToAllV", "AllToAllVWrite"}

API_KERNEL_RE = re.compile(
    r"^(AllGather|AllReduce|ReduceScatter|AllToAllVWrite|AllToAllV|AllToAll)"
    r"CustomV\d+Mc2AicpuKernel$"
)
API_KERNEL_SCAN_RE = re.compile(
    rb'"name"\s*:\s*"'
    rb"(AllGather|AllReduce|ReduceScatter|AllToAllVWrite|AllToAllV|AllToAll)"
    rb'CustomV\d+Mc2AicpuKernel"'
)
HCCL_LAUNCH_SCAN_RE = re.compile(
    rb'"name"\s*:\s*"HcclLaunchAicpuKernel"'
)
HCCL_OP_SCAN_RE = re.compile(
    rb'"name"\s*:\s*"AscendCL@OpType::'
    rb'(ALLGATHER|ALLREDUCE|REDUCESCATTER|ALLTOALLV|ALLTOALL)"'
)
HCCL_DEVICE_KERNEL_SCAN_RE = re.compile(
    rb'"name"\s*:\s*"hcom_'
    rb"(allgather|allreduce|reducescatter|alltoallv|alltoall)"
    rb'_AicpuKernel(?:_[^"]*)?"',
    re.IGNORECASE,
)
HCCL_DEVICE_EVENT_SCAN_RE = re.compile(
    rb'\{\s*"name"\s*:\s*"hcom_'
    rb"(?P<operator>allgather|allreduce|reducescatter|alltoallv|alltoall)"
    rb'_AicpuKernel(?:_[^"]*)?"'
    rb"(?P<body>.*?)"
    rb'(?=\}\s*,\s*\{\s*"name"|\}\s*\]\s*$)',
    re.DOTALL | re.IGNORECASE,
)
HCCL_EVENT_DATA_TYPE_RE = re.compile(
    rb'"data_type"\s*:\s*"([^"]+)"'
)
HCCL_EVENT_ALG_TYPE_RE = re.compile(rb'"alg_type"\s*:')
HCCL_OP_MAP = {
    "ALLGATHER": "AllGather",
    "ALLREDUCE": "AllReduce",
    "REDUCESCATTER": "ReduceScatter",
    "ALLTOALLVWRITE": "AllToAllVWrite",
    # HalfAlltoAllVAutoSelector -> stem "HalfAlltoAllV"
    "HALFALLTOALLV": "AllToAllVWrite",
    "ALLTOALLV": "AllToAllV",
    "ALLTOALL": "AllToAll",
}
HCCL_DEVICE_OP_MAP = {
    "allgather": "AllGather",
    "allreduce": "AllReduce",
    "reducescatter": "ReduceScatter",
    "alltoallv": "AllToAllV",
    "alltoall": "AllToAll",
}
RAW_PID_OPERATOR_MAP = {
    "all_gather": "AllGather",
    "allreduce": "AllReduce",
    "all_reduce": "AllReduce",
    "reduce_scatter": "ReduceScatter",
    "reducescatter": "ReduceScatter",
    "alltoallvwrite": "AllToAllVWrite",
    "alltoallv_write": "AllToAllVWrite",
    "all_to_all_v_write": "AllToAllVWrite",
    "alltoallv": "AllToAllV",
    "all_to_all_v": "AllToAllV",
    "alltoall": "AllToAll",
    "all_to_all": "AllToAll",
}
RAW_PID_COMM_LIMIT = 15
RAW_PID_TRUNCATED_TOKEN_MIN = 6
CLI_OPERATOR_ALIASES = {
    "allgather": "AllGather",
    "all_gather": "AllGather",
    "allreduce": "AllReduce",
    "all_reduce": "AllReduce",
    "reducescatter": "ReduceScatter",
    "reduce_scatter": "ReduceScatter",
    "alltoall": "AllToAll",
    "all_to_all": "AllToAll",
    "alltoallvwrite": "AllToAllVWrite",
    "alltoallv_write": "AllToAllVWrite",
    "all_to_all_v_write": "AllToAllVWrite",
    "alltoallv": "AllToAllV",
    "all_to_all_v": "AllToAllV",
}
HCCL_DTYPE_BY_ENUM = {
    0: "int8",
    1: "int16",
    2: "int32",
    3: "fp16",
    4: "fp32",
    5: "int64",
    6: "uint64",
    7: "uint8",
    8: "uint16",
    9: "uint32",
    10: "fp64",
    11: "bf16",
    12: "int128",
    14: "hif8",
    15: "fp8e4m3",
    16: "fp8e5m2",
    17: "fp8e8m0",
}
RAW_ADDITIONAL_RECORD_BYTES = 256
RAW_STARS_RECORD_BYTES = 32
RAW_ADDITIONAL_MAGIC = 0x5A5A
RAW_STARS_MAGIC = 0x6BD3
# Per-series cap on individual warnings for records lacking the
# additional-info magic; further skips are folded into one summary warning
# so a systematically corrupted stream cannot flood the log.
RAW_MAGIC_SKIP_WARNING_LIMIT = 10
RAW_AICPU_NODE_TYPE = 0
RAW_HCCL_OP_INFO_TYPE = 10
RAW_HCCL_FLAG_TASK_TYPE = 12
RAW_STARS_TASK_START = 0
RAW_STARS_TASK_END = 1
RAW_SQE_NOTIFY_RECORD = 6
RAW_SQE_NOTIFY_WAIT = 7
RAW_SQE_UBDMA = 9
RAW_SQE_SDMA = 11
RAW_SQE_CONDITION = 20
RAW_COMMUNICATION_SQE_TYPES = {
    RAW_SQE_NOTIFY_RECORD,
    RAW_SQE_NOTIFY_WAIT,
    RAW_SQE_UBDMA,
    RAW_SQE_SDMA,
}
RAW_DEVICE_TASK_ID_HIGH_BIT = 0x80000000
RAW_CYCLES_PER_US = Decimal(1000)
HCCL_PRINT_SECTION_RE = re.compile(
    r"^\s*=+\s*HCCL\s+(?P<dtype>[A-Za-z0-9_]+)\s*=+\s*$",
    re.IGNORECASE,
)
HCCL_PRINT_OPERATOR_RE = re.compile(
    r"^\s*=+\s*(?P<operator>"
    r"AllGather|AllReduce|ReduceScatter|AllToAllV|AllToAll"
    r")\s*=+\s*$",
    re.IGNORECASE,
)
HCCL_PRINT_RESULT_RE = re.compile(
    r"^\s*(?P<size>\d+)\s*\|\s*"
    r"(?P<time>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<bandwidth>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<result>[A-Za-z]+)\s*$"
)
PROFILE_ROOT_PID_RE = re.compile(r"_(\d{8})[A-Za-z]")
PLOG_PID_RE = re.compile(r"^plog-(\d+)_.*\.log$")
BENCHMARK_CASE_STATUS_FILENAME = "case_status.txt"
RUN_LOG_TIMESTAMP_RE = re.compile(
    r"(?P<date>\d{4}-\d{2}-\d{2})-"
    r"(?P<clock>\d{2}:\d{2}:\d{2})\."
    r"(?P<millis>\d{3})\.(?P<micros>\d{3})"
)
API_ALGORITHM_LOG_RE = re.compile(
    r"\[MC2_ALG_INFO\]\s+"
    r"rank\[(?P<rank>\d+)\],\s+"
    r"group\[(?P<group>[^\]]*)\],\s+"
    r"opType\[(?P<operator>"
    r"AllGather|AllReduce|ReduceScatter|AllToAllV|AllToAll"
    r")\]\(\d+\),\s+"
    r"algName\[(?P<algorithm>[^\]]+)\],\s+"
    r"srcDataType\[(?P<src_dtype>[^\]]+)\]\(\d+\)",
    re.IGNORECASE,
)
DATA_TASK_RE = re.compile(
    r"(?:UBDMA|SDMA(?:_SQE)?|RDMA(?:_SQE)?|ROCE(?:_SQE)?|"
    r"PCIE(?:_DMA|_SQE)?|MEMCPY_SQE)",
    re.IGNORECASE,
)
NOTIFY_TASK_RE = re.compile(r"NOTIFY_(?:WAIT|RECORD)_SQE", re.IGNORECASE)
CONDITION_TASK_RE = re.compile(r"CONDITION(?:_WAIT|_RECORD)?_SQE", re.IGNORECASE)

SUMMARY_HEADERS = [
    "算子类型",
    "数据类型",
    "数据量",
    "卡数",
    "hccl通信耗时(us)",
    "hccl通信带宽(GB/s)",
    "hccl首通信任务启动偏差p95(us)",
    "hccl首通信任务启动偏差max(us)",
    "api头开销(us)",
    "api展开耗时(us)",
    "api通信耗时(us)",
    "api通信带宽(GB/s)",
    "api尾开销(us)",
    "api kernel耗时(us)",
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
    "api算法",
]

MULTI_NODE_SUMMARY_HEADERS = [
    "算子类型",
    "数据类型",
    "数据量",
    "卡数",
    "hccl通信耗时(us)",
    "hccl通信带宽(GB/s)",
    "hccl首通信任务启动偏差p95(us)",
    "hccl首通信任务启动偏差max(us)",
    "hccl跨节点首通信任务启动残差p95(us)",
    "hccl跨节点首通信任务启动残差max(us)",
    "api头开销(us)",
    "api展开耗时(us)",
    "api通信耗时(us)",
    "api通信带宽(GB/s)",
    "api尾开销(us)",
    "api kernel耗时(us)",
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
    "api跨节点kernel启动残差p95(us)",
    "api跨节点kernel启动残差max(us)",
    "api算法",
]

RAW_HEADERS = [
    "路径类型",
    "Profiling JSON",
    "算子类型",
    "数据类型",
    "数据量(Bytes)",
    "卡数",
    "Device ID",
    "数据量索引",
    "原始调用索引",
    "measured iteration",
    "Kernel开始(us)",
    "首Condition/通信任务开始(us)",
    "首Condition结束(us)",
    "首通信任务开始(us)",
    "末Condition/通信任务结束(us)",
    "Kernel结束/下一Launcher开始(us)",
    "通信任务数",
    "Condition数",
    "hccl通信耗时(us)",
    "api头开销(us)",
    "api展开耗时(us)",
    "api通信耗时(us)",
    "api尾开销(us)",
    "api kernel耗时(us)",
    "hccl loopgroup耗时(us)",
    "api loopgroup耗时(us)",
]

DEVICE_HEADERS = [
    "路径类型",
    "算子类型",
    "数据类型",
    "数据量(Bytes)",
    "卡数",
    "Device ID",
    "样本数",
    "hccl通信耗时(us)",
    "api头开销(us)",
    "api展开耗时(us)",
    "api通信耗时(us)",
    "api尾开销(us)",
    "api kernel耗时(us)",
    "hccl loopgroup耗时(us)",
    "api loopgroup耗时(us)",
]

AUDIT_HEADERS = [
    "路径类型",
    "算子类型",
    "数据类型",
    "Device ID",
    "Profiling JSON",
    "Kernel数量",
    "预期Kernel数量",
    "有效measured样本",
    "预期样本",
    "异常数",
    "状态",
]


class AnalysisError(RuntimeError):
    """Fatal input or structure error."""


_RUN_LOG_HANDLE: Any | None = None
_PENDING_LOG_MESSAGES: list[str] = []
_RECOVERABLE_ERROR_COUNT = 0


def log_message(level: str, message: str) -> None:
    global _RECOVERABLE_ERROR_COUNT
    timestamp = datetime.datetime.now().astimezone().isoformat(
        timespec="milliseconds"
    )
    line = f"{timestamp} [{level}] {message}"
    if level == "ERROR":
        _RECOVERABLE_ERROR_COUNT += 1
    print(line, file=sys.stderr, flush=True)
    if _RUN_LOG_HANDLE is None:
        _PENDING_LOG_MESSAGES.append(line)
        return
    _RUN_LOG_HANDLE.write(line + "\n")
    _RUN_LOG_HANDLE.flush()


def open_run_log(output_path: Path) -> None:
    global _RUN_LOG_HANDLE
    log_path = output_path / "analysis.log"
    _RUN_LOG_HANDLE = log_path.open("a", encoding="utf-8")
    _RUN_LOG_HANDLE.write(
        "\n"
        + "=" * 80
        + "\n"
        + datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        + " analysis started\n"
    )
    for line in _PENDING_LOG_MESSAGES:
        _RUN_LOG_HANDLE.write(line + "\n")
    _PENDING_LOG_MESSAGES.clear()
    _RUN_LOG_HANDLE.flush()


def close_run_log() -> None:
    global _RUN_LOG_HANDLE
    if _RUN_LOG_HANDLE is None:
        return
    _RUN_LOG_HANDLE.write(
        datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        + " analysis finished\n"
    )
    _RUN_LOG_HANDLE.close()
    _RUN_LOG_HANDLE = None


def print_progress(message: str) -> None:
    log_message("PROGRESS", message)


@dataclass(frozen=True)
class Event:
    name: str
    pid: int
    tid: int
    start: Decimal
    duration: Decimal
    args: Mapping[str, Any] = field(default_factory=dict)

    @property
    def end(self) -> Decimal:
        return self.start + self.duration


@dataclass(frozen=True)
class ProfileFile:
    path_type: str
    device_id: int
    json_path: Path
    op_summary_path: Path | None
    operator: str = ""
    dtype: str = ""
    profiling_level: str = "level1"
    raw_profile_root: Path | None = None
    local_device_id: int = -1
    node_key: str = ""
    execution_scope: str = ""
    # Explicit measured-loop sync mode requested via --sync ("auto" resolves
    # per profile from the case_status.txt marker). Set on every profile in
    # run_analysis before parse tasks are dispatched: forkserver workers do
    # not inherit parent runtime module state, so the explicit mode must
    # travel with the pickled task.
    sync_mode: str = "auto"


@dataclass(frozen=True)
class ApiAlgorithmLogRecord:
    process_id: int
    timestamp: Decimal
    line_number: int
    rank: int
    group: str
    operator: str
    algorithm: str
    src_dtype: str
    log_path: Path


@dataclass
class AlgorithmLogCatalog:
    ranks_by_pid: dict[object, set[int]] = field(
        default_factory=lambda: defaultdict(set)
    )
    api_by_pid: dict[object, list[ApiAlgorithmLogRecord]] = field(
        default_factory=lambda: defaultdict(list)
    )


@dataclass(frozen=True)
class RankManifest:
    global_rank: int
    local_rank: int
    local_device: int
    npus_per_node: int
    node_key: str
    process_id: int


@dataclass(frozen=True)
class BenchmarkCaseStatus:
    status: str
    exit_code: str
    values: Mapping[str, str]
    path: Path


@dataclass
class Sample:
    path_type: str
    profile_path: str
    operator: str
    dtype: str
    data_size: int
    ranks: int
    device_id: int
    size_index: int
    call_index: int
    measured_iteration: int
    kernel_start: Decimal
    first_boundary_start: Decimal
    first_condition_end: Decimal | None
    first_communication_start: Decimal
    last_boundary_end: Decimal
    kernel_or_next_start: Decimal
    communication_task_count: int
    condition_count: int
    kernel_start_wall_us: Decimal | None = None
    hccl_communication_us: Decimal | None = None
    api_head_us: Decimal | None = None
    api_expand_us: Decimal | None = None
    api_communication_us: Decimal | None = None
    api_tail_us: Decimal | None = None
    api_kernel_us: Decimal | None = None
    hccl_loopgroup_us: Decimal | None = None
    api_loopgroup_us: Decimal | None = None
    api_algorithm_us: Decimal | None = None
    api_kfc_head_us: Decimal | None = None
    api_kfc_load_us: Decimal | None = None
    api_kfc_signal_us: Decimal | None = None
    api_kfc_tail_us: Decimal | None = None


@dataclass(frozen=True)
class StartSkewSummary:
    node_local_p95_us: float
    node_local_max_us: float
    cross_node_residual_p95_us: float | None = None
    cross_node_residual_max_us: float | None = None


@dataclass
class Audit:
    path_type: str
    operator: str
    dtype: str
    device_id: int
    profile_path: str
    kernel_count: int
    expected_kernel_count: int
    valid_samples: int
    expected_samples: int
    anomaly_count: int
    status: str


PHASE_FIELDS = (
    "hccl_communication_us",
    "api_head_us",
    "api_expand_us",
    "api_communication_us",
    "api_tail_us",
    "api_kernel_us",
    "hccl_loopgroup_us",
    "api_loopgroup_us",
    "api_algorithm_us",
    "api_kfc_head_us",
    "api_kfc_load_us",
    "api_kfc_signal_us",
    "api_kfc_tail_us",
)


@dataclass
class MetricAccumulator:
    sample_count: int = 0
    sums: dict[str, Decimal] = field(
        default_factory=lambda: defaultdict(Decimal)
    )
    counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    inlier_values: dict[str, list[Decimal]] = field(default_factory=dict)

    def add(self, sample: Sample) -> None:
        self.sample_count += 1
        complete_probe = all(getattr(sample, name) is not None for name in PROBE_INLIER_FIELDS)
        for name in INLIER_FIELDS:
            values = self.inlier_values.setdefault(name, [])
            value = getattr(sample, name)
            if value is not None and (name == "api_communication_us" or complete_probe):
                values.append(quantize_time(value))
        for name in PHASE_FIELDS:
            value = getattr(sample, name)
            if value is None:
                continue
            self.sums[name] += quantize_time(value)
            self.counts[name] += 1

    def mean(self, name: str) -> float | None:
        count = self.counts.get(name, 0)
        if count == 0:
            return None
        return float(self.sums[name] / count)

    def inlier_summary(self, name: str) -> dict[str, Any]:
        if name not in self.inlier_values and self.counts.get(name, 0):
            # Pre-aggregated callers have no individual samples to filter.
            return dict(policy=inlier_statistics.POLICY, mean_us=self.mean(name),
                        raw_mean_us=self.mean(name), sample_count=self.counts[name],
                        excluded_count=0, reason="aggregate_without_sample_values")
        return inlier_statistics.summarize(self.inlier_values.get(name, []))

    def inlier_mean(self, name: str) -> float | None:
        return self.inlier_summary(name)["mean_us"]


@dataclass
class ParsedTrace:
    events: list[Event]
    event_starts: list[Decimal]
    process_names: dict[int, str]
    hardware_pids: set[int]
    complete_event_count: int


@dataclass(frozen=True)
class ProfileParseTask:
    profile_index: int
    profile: ProfileFile
    sizes: tuple[int, ...]
    warmup_iters: int
    iters: int
    ranks: int
    hccl_has_check_call: bool = True


@dataclass
class HcclPrintCatalog:
    values: dict[tuple[str, str, int], tuple[float, float]] = field(
        default_factory=dict
    )
    check_call_by_group: dict[tuple[str, str], bool] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class ProfileClassifyTask:
    profile_index: int
    json_path: Path
    requested_dtype: str | None
    api_log_dtypes: tuple[str, ...] = ()


@dataclass
class ProfileClassifyResult:
    profile_index: int
    json_path: Path
    op_summary_path: Path | None
    device_id: int | None
    path_type: str
    operator: str
    dtype: str
    profiling_level: str
    elapsed_seconds: float


@dataclass(frozen=True)
class HcclTaskBoundary:
    aicpu_stream_id: int
    aicpu_task_id: int
    first_stream_id: int
    first_task_id: int
    last_stream_id: int
    last_task_id: int


@dataclass(frozen=True)
class RawStarsEvent:
    task_key: int
    sqe_type: int
    start: Decimal
    end: Decimal


@dataclass(frozen=True)
class RawAicpuNode:
    stream_id: int
    task_id: int
    start: Decimal
    end: Decimal


@dataclass(frozen=True)
class RawHcclOpInfo:
    dtype: str
    task_id: int
    timestamp: int


@dataclass(frozen=True)
class RawHcclFlagTask:
    aicpu_task_key: int
    communication_task_key: int
    flag_type: int
    timestamp: int


@dataclass
class ProfileParseResult:
    profile_index: int
    profile: ProfileFile
    samples: list[Sample]
    kernel_windows: dict[int, tuple[Decimal, Decimal]]
    audit: Audit
    retained_event_count: int
    complete_event_count: int
    load_seconds: float
    phase_parse_seconds: float
    elapsed_seconds: float
    diagnostics: list[str] = field(default_factory=list)


def decimal_value(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, str):
        return Decimal(value.strip())
    return Decimal(str(value))


def quantize_time(value: Decimal) -> Decimal:
    return value.quantize(TIME_QUANT, rounding=ROUND_HALF_UP)


def numeric_time(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return float(quantize_time(value))


def timestamp_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return f"{quantize_time(value):f} us"


def parse_size(text: str) -> int:
    match = re.fullmatch(r"\s*(0[xX][0-9a-fA-F]+|\d+)\s*([kKmMgG]?)\s*", text)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid size {text!r}; use bytes or a K/M/G suffix"
        )
    base_text, suffix = match.groups()
    value = int(base_text, 0)
    multiplier = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3}[suffix.lower()]
    result = value * multiplier
    if result <= 0:
        raise argparse.ArgumentTypeError("size must be greater than zero")
    return result


def parse_operator_order(text: str) -> tuple[str, ...]:
    raw_operators = [item.strip() for item in text.split(",")]
    if not raw_operators or any(not item for item in raw_operators):
        raise argparse.ArgumentTypeError(
            "--ops must be a comma-separated non-empty operator list"
        )
    operators: list[str] = []
    for raw_operator in raw_operators:
        normalized = CLI_OPERATOR_ALIASES.get(raw_operator.lower())
        if normalized is None:
            raise argparse.ArgumentTypeError(
                f"unsupported operator {raw_operator!r} in --ops; supported "
                "values are allgather, reducescatter, allreduce, alltoall "
                "and alltoallv"
            )
        if normalized in operators:
            raise argparse.ArgumentTypeError(
                f"duplicate operator {raw_operator!r} in --ops"
            )
        operators.append(normalized)
    return tuple(operators)


def float32_value(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid factor {text!r}") from exc
    value = struct.unpack("f", struct.pack("f", value))[0]
    if not math.isfinite(value) or value <= 1.0:
        raise argparse.ArgumentTypeError("step factor must be greater than 1")
    return value


def normalize_dtype(value: str) -> str | None:
    normalized = value.strip().replace(" ", "").upper()
    if not normalized or normalized == "N/A":
        return None
    if normalized.startswith("DT_"):
        normalized = normalized[3:]
    if normalized.lower() in SUPPORTED_DTYPES:
        return normalized.lower()
    return PROFILER_DTYPE_MAP.get(normalized)


def canonical_operator(value: str) -> str | None:
    return HCCL_OP_MAP.get(value.replace("_", "").upper())


def align_endpoint(value: int, ranks: int) -> int:
    value = max(value, ranks)
    alignment = ranks * BUF_ALIGN_SIZE if value > BUF_ALIGN_LINE else ranks
    return (value // alignment) * alignment


def generate_data_sizes(
    min_bytes: int,
    max_bytes: int,
    factor: float,
    operator: str,
    ranks: int,
) -> list[int]:
    if max_bytes < min_bytes:
        raise AnalysisError("maxbytes must be greater than or equal to minbytes")
    if operator in ALIGN_OPERATORS:
        min_bytes = align_endpoint(min_bytes, ranks)
        max_bytes = align_endpoint(max_bytes, ranks)
    if min_bytes <= 0 or max_bytes <= 0:
        raise AnalysisError("aligned minbytes/maxbytes must remain positive")

    sizes: list[int] = []
    current = min_bytes
    while current <= max_bytes:
        sizes.append(current)
        next_value = int(current * factor)
        if next_value <= current:
            raise AnalysisError(
                f"step factor does not advance data size at {current} bytes"
            )
        current = next_value
    return sizes


def iter_json_array(path: Path) -> Iterable[Any]:
    """Stream one value at a time from a top-level JSON array."""

    decoder = json.JSONDecoder(parse_float=Decimal)
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise AnalysisError(f"failed to open profiling JSON {path}: {exc}") from exc

    with handle:
        buffer = ""
        cursor = 0
        eof = False
        item_index = 0

        def read_more() -> bool:
            nonlocal buffer, cursor, eof
            if eof:
                return False
            chunk = handle.read(JSON_STREAM_CHUNK_CHARS)
            buffer = buffer[cursor:] + chunk
            cursor = 0
            if not chunk:
                eof = True
                return False
            return True

        def skip_whitespace() -> None:
            nonlocal cursor
            while True:
                while cursor < len(buffer) and buffer[cursor].isspace():
                    cursor += 1
                if cursor < len(buffer) or eof:
                    return
                read_more()

        if not read_more():
            raise AnalysisError(f"profiling JSON is empty: {path}")
        skip_whitespace()
        if cursor >= len(buffer) or buffer[cursor] != "[":
            raise AnalysisError(f"profiling JSON root must be an array: {path}")
        cursor += 1
        first_item = True

        while True:
            skip_whitespace()
            if cursor >= len(buffer):
                raise AnalysisError(f"unterminated profiling JSON array: {path}")
            if buffer[cursor] == "]":
                cursor += 1
                break

            if not first_item:
                if buffer[cursor] != ",":
                    raise AnalysisError(
                        f"invalid profiling JSON array delimiter before item "
                        f"{item_index + 1}: {path}"
                    )
                cursor += 1
                skip_whitespace()
                if cursor >= len(buffer):
                    raise AnalysisError(f"unterminated profiling JSON array: {path}")

            while True:
                try:
                    value, end = decoder.raw_decode(buffer, cursor)
                except json.JSONDecodeError as exc:
                    if eof:
                        raise AnalysisError(
                            f"failed to decode profiling JSON item "
                            f"{item_index + 1} in {path}: {exc}"
                        ) from exc
                    if not read_more() and cursor >= len(buffer):
                        raise AnalysisError(
                            f"unterminated profiling JSON item "
                            f"{item_index + 1}: {path}"
                        ) from exc
                    continue
                cursor = end
                item_index += 1
                first_item = False
                yield value
                break

        skip_whitespace()
        while not eof:
            read_more()
            skip_whitespace()
        if cursor < len(buffer):
            raise AnalysisError(f"trailing data after profiling JSON array: {path}")


def raw_event_task_type(raw: Mapping[str, Any]) -> str:
    args = raw.get("args")
    if isinstance(args, Mapping):
        for key in ("Task Type", "task type"):
            if key in args:
                return str(args[key])
    return str(raw.get("name", ""))


def should_retain_complete_event(raw: Mapping[str, Any]) -> bool:
    name = str(raw.get("name", ""))
    if (
        name == "HcclLaunchAicpuKernel"
        or API_KERNEL_RE.fullmatch(name)
    ):
        return True
    task_type = raw_event_task_type(raw)
    return bool(
        DATA_TASK_RE.search(name)
        or DATA_TASK_RE.search(task_type)
        or NOTIFY_TASK_RE.search(name)
        or NOTIFY_TASK_RE.search(task_type)
        or CONDITION_TASK_RE.search(name)
        or CONDITION_TASK_RE.search(task_type)
    )


def load_trace(path: Path) -> ParsedTrace:
    process_names: dict[int, str] = {}
    events: list[Event] = []
    complete_event_count = 0
    try:
        raw_events = iter_json_array(path)
        for raw in raw_events:
            if not isinstance(raw, dict):
                continue
            if raw.get("ph") == "M" and raw.get("name") == "process_name":
                args = raw.get("args") or {}
                if isinstance(args, dict) and "name" in args:
                    process_names[int(raw.get("pid", 0))] = str(args["name"])
                continue
            if raw.get("ph") != "X" or "ts" not in raw or "dur" not in raw:
                continue
            complete_event_count += 1
            if not should_retain_complete_event(raw):
                continue
            try:
                event = Event(
                    name=str(raw.get("name", "")),
                    pid=int(raw.get("pid", 0)),
                    tid=int(raw.get("tid", 0)),
                    start=decimal_value(raw["ts"]),
                    duration=decimal_value(raw["dur"]),
                    args=raw.get("args")
                    if isinstance(raw.get("args"), dict)
                    else {},
                )
            except (TypeError, ValueError, InvalidOperation):
                continue
            if event.duration < 0:
                continue
            events.append(event)
    except OSError as exc:
        raise AnalysisError(f"failed to read profiling JSON {path}: {exc}") from exc

    if not events:
        raise AnalysisError(
            f"profiling JSON contains no relevant complete events: {path}"
        )
    events.sort(key=lambda event: (event.start, event.end, event.pid, event.tid))
    event_starts = [event.start for event in events]
    hardware_pids = {
        pid
        for pid, name in process_names.items()
        if name.strip().lower() == "ascend hardware"
    }
    return ParsedTrace(
        events=events,
        event_starts=event_starts,
        process_names=process_names,
        hardware_pids=hardware_pids,
        complete_event_count=complete_event_count,
    )


def event_task_type(event: Event) -> str:
    for key in ("Task Type", "task type"):
        if key in event.args:
            return str(event.args[key])
    return event.name


def is_condition_event(event: Event) -> bool:
    return bool(
        CONDITION_TASK_RE.search(event.name)
        or CONDITION_TASK_RE.search(event_task_type(event))
    )


def is_data_event(event: Event) -> bool:
    return bool(
        DATA_TASK_RE.search(event.name) or DATA_TASK_RE.search(event_task_type(event))
    )


def is_communication_event(event: Event) -> bool:
    task = event_task_type(event)
    return bool(
        is_data_event(event)
        or NOTIFY_TASK_RE.search(event.name)
        or NOTIFY_TASK_RE.search(task)
        or is_condition_event(event)
    )


def events_in_window(
    trace: ParsedTrace,
    start: Decimal,
    end: Decimal,
    allowed_pids: set[int] | None = None,
) -> list[Event]:
    left = bisect.bisect_left(trace.event_starts, start)
    right = bisect.bisect_left(trace.event_starts, end, left)
    return [
        event
        for event in trace.events[left:right]
        if allowed_pids is None or event.pid in allowed_pids
    ]


def find_profile_root(json_path: Path) -> Path:
    for parent in json_path.parents:
        if parent.name.startswith("PROF_"):
            return parent
    raise AnalysisError(
        f"profiling JSON is not under a PROF_* directory: {json_path}"
    )


def read_profile_layout(json_path: Path) -> tuple[str, int | None]:
    profile_root = find_profile_root(json_path)
    device_dirs = sorted(
        path
        for path in profile_root.glob("device_*")
        if path.is_dir() and path.name.removeprefix("device_").isdigit()
    )
    directory_device_id: int | None = None
    if len(device_dirs) == 1:
        directory_device_id = int(device_dirs[0].name.removeprefix("device_"))
    elif len(device_dirs) > 1:
        raise AnalysisError(
            f"multiple device_* directories found in {profile_root}: "
            + ", ".join(path.name for path in device_dirs)
        )

    sample_paths = [path / "sample.json" for path in device_dirs]
    if not sample_paths:
        sample_paths = [profile_root / "host" / "sample.json"]
    sample_paths = [path for path in sample_paths if path.is_file()]
    if not sample_paths:
        return "level1", directory_device_id

    levels: set[str] = set()
    for sample_path in sample_paths:
        try:
            with sample_path.open("r", encoding="utf-8") as handle:
                sample = json.load(handle)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise AnalysisError(f"failed to read {sample_path}: {exc}") from exc
        level = str(sample.get("prof_level", "")).strip().lower()
        if level not in {"level0", "level1"}:
            raise AnalysisError(
                f"unsupported or missing prof_level in {sample_path}: "
                f"{level or '<blank>'}"
            )
        levels.add(level)
    if len(levels) != 1:
        raise AnalysisError(
            f"conflicting prof_level values under {profile_root}: "
            f"{sorted(levels)}"
        )
    return next(iter(levels)), directory_device_id


def find_op_summary(json_path: Path) -> Path | None:
    matches = sorted(json_path.parent.glob("op_summary_*.csv"))
    if len(matches) > 1:
        raise AnalysisError(
            f"multiple op_summary CSV files next to {json_path}: "
            + ", ".join(str(path) for path in matches)
        )
    return matches[0] if matches else None


def read_device_id(op_summary_path: Path | None) -> int | None:
    if op_summary_path is None:
        return None
    try:
        with op_summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            values = {
                int(str(row.get("Device_id", "")).strip())
                for row in reader
                if str(row.get("Device_id", "")).strip()
            }
    except (OSError, ValueError, csv.Error) as exc:
        raise AnalysisError(f"failed to read {op_summary_path}: {exc}") from exc
    if len(values) != 1:
        return None
    return next(iter(values))


def relative_display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def profile_process_id(json_path: Path) -> int | None:
    profile_root = find_profile_root(json_path)
    info_path = profile_root / "host" / "info.json"
    if info_path.is_file():
        try:
            with info_path.open("r", encoding="utf-8") as handle:
                raw_pid = json.load(handle).get("pid")
            if raw_pid is not None:
                return int(raw_pid)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    match = PROFILE_ROOT_PID_RE.search(profile_root.name)
    return int(match.group(1)) if match else None


def parse_run_log_timestamp(line: str) -> Decimal | None:
    match = RUN_LOG_TIMESTAMP_RE.search(line)
    if match is None:
        return None
    try:
        parsed = time.strptime(
            f"{match.group('date')} {match.group('clock')}",
            "%Y-%m-%d %H:%M:%S",
        )
        epoch_seconds = int(time.mktime(parsed))
        subsecond_us = (
            int(match.group("millis")) * 1000
            + int(match.group("micros"))
        )
    except (OverflowError, ValueError):
        return None
    return Decimal(epoch_seconds * 1_000_000 + subsecond_us)


def lexical_absolute(path: Path) -> Path:
    """Return an absolute path without resolving input-view symlinks."""
    return Path(os.path.abspath(path))


def read_benchmark_case_status(
    path: Path, root: Path
) -> BenchmarkCaseStatus | None:
    """Return the nearest benchmark case status, or None for legacy data."""
    root = lexical_absolute(root)
    current = lexical_absolute(path if path.is_dir() else path.parent)
    while True:
        marker = current / BENCHMARK_CASE_STATUS_FILENAME
        if marker.is_file():
            try:
                values: dict[str, str] = {}
                for line in marker.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    key, separator, value = line.partition("=")
                    if separator:
                        values[key.strip()] = value.strip()
                status = values.get("status", "").upper() or "INVALID"
                return BenchmarkCaseStatus(
                    status=status,
                    exit_code=values.get("exit_code", ""),
                    values=values,
                    path=marker,
                )
            except OSError:
                return BenchmarkCaseStatus("INVALID", "", {}, marker)
        if current == root or root not in current.parents:
            break
        current = current.parent
    return None


def benchmark_case_status(path: Path, root: Path) -> str | None:
    record = read_benchmark_case_status(path, root)
    return record.status if record is not None else None


def node_scope_from_path(path: Path, root: Path) -> str:
    try:
        parts = lexical_absolute(path).relative_to(lexical_absolute(root)).parts
    except ValueError:
        return ""
    if "nodes" in parts:
        index = parts.index("nodes")
        if index + 1 < len(parts):
            return parts[index + 1]
    return ""


def execution_scope_from_path(path: Path, root: Path) -> str:
    root = lexical_absolute(root)
    current = lexical_absolute(path if path.is_dir() else path.parent)
    while current == root or root in current.parents:
        if (current / "rank_manifests").is_dir():
            try:
                return str(current.relative_to(root))
            except ValueError:
                return str(current)
        if current == root:
            break
        current = current.parent
    return ""


MULTI_ROOT_COUNT_FAILURE_RE = re.compile(
    r"^profile_count_\d+_manifest_count_\d+$"
)


def validate_input_roots(primary: Path, additional: Sequence[Path]) -> list[Path]:
    roots = [primary.resolve(), *(path.resolve() for path in additional)]
    for root in roots:
        if not root.is_dir():
            raise AnalysisError(f"profiling directory does not exist: {root}")
    if len(set(roots)) != len(roots):
        raise AnalysisError("profiling input roots must be unique")
    for index, root in enumerate(roots):
        for other in roots[index + 1 :]:
            if root in other.parents or other in root.parents:
                raise AnalysisError(
                    f"profiling input roots must not be nested: {root} and {other}"
                )
    return roots


def case_scope_from_manifest_dir(path: Path, root: Path) -> Path:
    try:
        return path.parent.relative_to(root)
    except ValueError as exc:
        raise AnalysisError(
            f"rank manifest directory is outside input root: {path}"
        ) from exc


def read_manifest_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip()] = value.strip()
    return values


def merged_case_is_complete(
    case_roots: Sequence[Path], npus: int
) -> tuple[bool, str]:
    manifests: dict[int, tuple[str, int, int, int, Path]] = {}
    profile_keys: dict[tuple[str, int], Path] = {}
    for case_root in case_roots:
        for path in sorted(case_root.glob("rank_manifests/rank_*.env")):
            try:
                values = read_manifest_values(path)
                rank = int(values["global_rank"])
                local_rank = int(values["local_rank"])
                local_device = int(values["local_device"])
                npus_per_node = int(values["npus_per_node"])
                node_key = values["node_key"]
                pid = int(values["pid"])
            except (OSError, KeyError, ValueError) as exc:
                return False, f"invalid manifest {path}: {exc}"
            current = (node_key, pid, local_rank, local_device, path)
            previous = manifests.get(rank)
            if previous is not None and previous != current:
                return False, f"conflicting manifests for global rank {rank}"
            manifests[rank] = current
            if npus_per_node <= 0 or local_rank != rank % npus_per_node:
                return False, f"invalid local-rank placement in {path}"
            if local_device < 0:
                return False, f"local device does not match local rank in {path}"

        for profile in sorted(case_root.glob("nodes/*/profiling/PROF_*")):
            if not profile.is_dir():
                continue
            info_path = profile / "host" / "info.json"
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                pid = int(info["pid"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return False, f"invalid profile identity {info_path}: {exc}"
            node_key = profile.parent.parent.name
            key = (node_key, pid)
            previous_profile = profile_keys.get(key)
            if previous_profile is not None and previous_profile != profile:
                return False, f"duplicate profile for node={node_key}, pid={pid}"
            profile_keys[key] = profile

    expected_ranks = set(range(npus))
    if set(manifests) != expected_ranks:
        return False, (
            f"manifest ranks {sorted(manifests)} do not match "
            f"{sorted(expected_ranks)}"
        )
    if len(profile_keys) != npus:
        return False, f"found {len(profile_keys)} profiles, expected {npus}"
    for rank, (node_key, pid, _, local_device, _) in manifests.items():
        profile = profile_keys.get((node_key, pid))
        if profile is None:
            return False, f"rank {rank} has no matching profile"
        if len([p for p in profile.glob("device_*") if p.is_dir()]) != 1:
            return False, f"rank {rank} profile must have one physical device directory"
    return True, ""


def stdout_has_complete_size_table(
    stdout_path: Path,
    operator: str,
    minbytes: int,
    maxbytes: int,
    stepfactor: float,
    npus: int,
) -> bool:
    if not stdout_path.is_file():
        return False
    try:
        lines = stdout_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    except OSError:
        return False
    expected = set(
        generate_data_sizes(minbytes, maxbytes, stepfactor, operator, npus)
    )
    actual: set[int] = set()
    in_table = False
    for line in lines:
        if "data_size(Bytes)" in line:
            in_table = True
            continue
        if not in_table:
            continue
        match = re.match(r"^\s*(\d+)\s*\|", line)
        if match is not None:
            actual.add(int(match.group(1)))
    return bool(expected) and expected <= actual


def symlink_unique(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() and destination.resolve() == source.resolve():
            return
        raise AnalysisError(
            f"conflicting multi-root input path {destination}: {source}"
        )
    destination.symlink_to(source, target_is_directory=source.is_dir())


def build_multi_root_view(
    roots: Sequence[Path],
    view_root: Path,
    npus: int,
    minbytes: int,
    maxbytes: int,
    stepfactor: float,
) -> list[str]:
    """Create a no-copy logical input view and return recovery diagnostics."""
    primary = roots[0]
    case_sources: dict[Path, list[Path]] = defaultdict(list)
    for root in roots:
        for manifest_dir in sorted(root.rglob("rank_manifests")):
            if not manifest_dir.is_dir():
                continue
            scope = case_scope_from_manifest_dir(manifest_dir, root)
            case_sources[scope].append(manifest_dir.parent)
    if not case_sources:
        raise AnalysisError("additional profiling roots contain no rank manifests")

    diagnostics: list[str] = []
    for scope, sources in sorted(case_sources.items(), key=lambda item: str(item[0])):
        destination_case = view_root / scope
        destination_case.mkdir(parents=True, exist_ok=True)
        primary_case = primary / scope

        for source_case in sources:
            plan = source_case / entry_capture.PLAN
            if plan.is_file():
                destination = destination_case / entry_capture.PLAN
                if destination.is_file():
                    if entry_capture.read(destination) != entry_capture.read(plan):
                        raise AnalysisError("additional roots have different CCU entry plans")
                else:
                    symlink_unique(plan, destination)
            for manifest in sorted(source_case.glob("rank_manifests/rank_*.env")):
                symlink_unique(
                    manifest,
                    destination_case / "rank_manifests" / manifest.name,
                )
            for profile in sorted(source_case.glob("nodes/*/profiling/PROF_*")):
                if not profile.is_dir():
                    continue
                node_key = profile.parent.parent.name
                symlink_unique(
                    profile,
                    destination_case / "nodes" / node_key / "profiling" / profile.name,
                )
            for profile in sorted(source_case.glob("nodes/*/profiling/*/PROF_*")):
                symlink_unique(profile, destination_case / profile.relative_to(source_case))
                marker = profile.parent / entry_capture.RECORD
                if marker.is_file():
                    symlink_unique(marker, destination_case / marker.relative_to(source_case))
            for log_path in sorted(source_case.glob("nodes/*/logs/**/plog-*.log")):
                relative_path = log_path.relative_to(source_case)
                node_key = relative_path.parts[1]
                relative_log = Path(*relative_path.parts[3:])
                symlink_unique(
                    log_path,
                    destination_case / "nodes" / node_key / "logs" / relative_log,
                )

        stdout_path = primary_case / "stdout.log"
        if stdout_path.is_file():
            symlink_unique(stdout_path, destination_case / "stdout.log")

        status_record = read_benchmark_case_status(primary_case, primary)
        if (destination_case / entry_capture.PLAN).is_file():
            try:
                manifests = entry_capture.rank_records(destination_case)
                per_node = int(next(iter(manifests.values()))["npus_per_node"])
                entry_capture.validate(destination_case, destination_case / entry_capture.PLAN,
                                       0, npus, per_node)
                complete, reason = True, ""
            except (ValueError, OSError, KeyError, StopIteration) as exc:
                complete, reason = False, str(exc)
        else:
            complete, reason = merged_case_is_complete(sources, npus)
        recovered = False
        if status_record is not None:
            status = status_record.status
            if (
                status == "FAILED"
                and MULTI_ROOT_COUNT_FAILURE_RE.fullmatch(status_record.exit_code)
                and complete
            ):
                operator = canonical_operator(
                    status_record.values.get("operator", scope.name)
                )
                if operator is not None and stdout_has_complete_size_table(
                    stdout_path,
                    operator,
                    minbytes,
                    maxbytes,
                    stepfactor,
                    npus,
                ):
                    status = "PASS"
                    recovered = True
                else:
                    reason = "controller stdout does not contain a complete size table"
            if status == "PASS" and not complete:
                status = "FAILED"
            status_values = dict(status_record.values)
            status_values["status"] = status
            if recovered:
                status_values["recovered_from"] = status_record.exit_code
            status_path = destination_case / BENCHMARK_CASE_STATUS_FILENAME
            with status_path.open("w", encoding="utf-8") as handle:
                for key, value in status_values.items():
                    handle.write(f"{key}={value}\n")
            if recovered:
                diagnostics.append(
                    f"recovered legacy split-archive case {scope}: "
                    f"{status_record.exit_code}; merged ranks=0..{npus - 1}"
                )
            elif status_record.status == "PASS" and status != "PASS":
                diagnostics.append(
                    f"multi-root case {scope} was marked incomplete: {reason}"
                )

    for path in sorted(primary.rglob("prof_hccl.txt")):
        symlink_unique(path, view_root / path.relative_to(primary))
    return diagnostics


def discover_rank_manifests(
    root: Path,
) -> dict[tuple[str, str, int], RankManifest]:
    manifests: dict[tuple[str, str, int], RankManifest] = {}
    for path in sorted(root.rglob("rank_manifests/rank_*.env")):
        try:
            values = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if separator:
                    values[key.strip()] = value.strip()
            manifest = RankManifest(
                global_rank=int(values["global_rank"]),
                local_rank=int(values["local_rank"]),
                local_device=int(values["local_device"]),
                npus_per_node=int(values["npus_per_node"]),
                node_key=values["node_key"],
                process_id=int(values["pid"]),
            )
        except (OSError, KeyError, ValueError) as exc:
            log_message("ERROR", f"invalid MPI rank manifest {path}: {exc}")
            continue
        expected_local = (manifest.global_rank % manifest.npus_per_node
                          if manifest.npus_per_node > 0 else -1)
        if (
            manifest.npus_per_node <= 0
            or manifest.local_rank != expected_local
            or manifest.local_device < 0
        ):
            log_message(
                "ERROR",
                f"inconsistent MPI rank placement in {path}: "
                f"global_rank={manifest.global_rank}, "
                f"local_rank={manifest.local_rank}, "
                f"local_device={manifest.local_device}, "
                f"npus_per_node={manifest.npus_per_node}",
            )
            continue
        scope = execution_scope_from_path(path, root)
        key = (scope, manifest.node_key, manifest.process_id)
        previous = manifests.get(key)
        if previous is not None and previous != manifest:
            log_message(
                "ERROR",
                f"conflicting MPI rank manifests for scope={key[0]}, "
                f"node={key[1]}, pid={key[2]}: {previous} versus {manifest}",
            )
            continue
        manifests[key] = manifest
    if manifests:
        print_progress(
            f"MPI rank manifests discovered: {len(manifests)} records, "
            f"nodes={sorted({item.node_key for item in manifests.values()})}"
        )
    return manifests


def algorithm_records_for_process(
    catalog: AlgorithmLogCatalog,
    execution_scope: str,
    node_key: str,
    process_id: int,
) -> Sequence[ApiAlgorithmLogRecord]:
    records = catalog.api_by_pid.get((execution_scope, node_key, process_id))
    if records is not None:
        return records
    if not node_key:
        return catalog.api_by_pid.get(process_id, ())
    return ()


def resolve_profile_rank(catalog, scope, node_key, process_id,
                         physical_device_id, manifest=None):
    """Resolve MPI identity independently of Runtime's physical device label."""
    ranks = set(catalog.ranks_by_pid.get((scope, node_key, process_id), ()))
    ranks.update(record.rank for record in algorithm_records_for_process(
        catalog, scope, node_key, process_id
    ))
    if manifest is not None:
        ranks.add(manifest.global_rank)
    if len(ranks) > 1:
        raise AnalysisError(
            f"conflicting global ranks for scope={scope}, node={node_key}, "
            f"pid={process_id}: {sorted(ranks)}"
        )
    if ranks:
        return next(iter(ranks))
    # Preserve old default-device archives without identity evidence. Range and
    # full-rank checks still apply; never sort/remap physical IDs to invent ranks.
    return physical_device_id


def discover_algorithm_logs(root: Path) -> AlgorithmLogCatalog:
    catalog = AlgorithmLogCatalog()
    all_log_paths = sorted(root.rglob("plog-*.log"))
    log_paths: list[Path] = []
    skipped_logs = 0
    for log_path in all_log_paths:
        status = benchmark_case_status(log_path, root)
        if status is not None and status != "PASS":
            skipped_logs += 1
            continue
        log_paths.append(log_path)
    for log_path in log_paths:
        pid_match = PLOG_PID_RE.fullmatch(log_path.name)
        if pid_match is None:
            continue
        process_id = int(pid_match.group(1))
        node_key = node_scope_from_path(log_path, root)
        execution_scope = execution_scope_from_path(log_path, root)
        try:
            with log_path.open(
                "r", encoding="utf-8", errors="replace"
            ) as handle:
                for line_number, line in enumerate(handle, 1):
                    if ("Entry-HcclCommInitRootInfoConfig" in line
                            or "[MC2_ALG_INFO]" in line):
                        rank_match = re.search(r"\brank\[(\d+)\]", line)
                        if rank_match:
                            catalog.ranks_by_pid[
                                (execution_scope, node_key, process_id)
                            ].add(int(rank_match.group(1)))
                    if "[MC2_ALG_INFO]" not in line:
                        continue
                    timestamp = parse_run_log_timestamp(line)
                    if timestamp is None:
                        continue

                    api_match = API_ALGORITHM_LOG_RE.search(line)
                    if api_match is not None:
                        operator = canonical_operator(
                            api_match.group("operator")
                        )
                        src_dtype = normalize_dtype(
                            api_match.group("src_dtype")
                        )
                        if operator is None or src_dtype is None:
                            continue
                        catalog.api_by_pid[
                            (execution_scope, node_key, process_id)
                        ].append(
                            ApiAlgorithmLogRecord(
                                process_id=process_id,
                                timestamp=timestamp,
                                line_number=line_number,
                                rank=int(api_match.group("rank")),
                                group=api_match.group("group"),
                                operator=operator,
                                algorithm=api_match.group("algorithm"),
                                src_dtype=src_dtype,
                                log_path=log_path,
                            )
                        )
                        continue
        except OSError as exc:
            log_message(
                "WARNING",
                f"failed to read algorithm log {log_path}: {exc}",
            )

    for records in catalog.api_by_pid.values():
        records.sort(
            key=lambda record: (
                record.timestamp,
                record.line_number,
                str(record.log_path),
            )
        )
    print_progress(
        f"algorithm log scan: files={len(log_paths)}, "
        f"skipped_non_pass={skipped_logs}, "
        f"api_records={sum(map(len, catalog.api_by_pid.values()))}"
    )
    return catalog


def find_profiling_jsons(base: Path, path_type: str) -> list[Path]:
    matches: list[Path] = []
    scanned_directories = 0
    prof_directories = 0
    next_prof_report = PROGRESS_PROF_DIR_INTERVAL
    next_directory_report = PROGRESS_DIRECTORY_INTERVAL

    print_progress(f"scanning {path_type} profiles under {base}")
    for directory, _, filenames in os.walk(base):
        scanned_directories += 1
        directory_path = Path(directory)
        if directory_path.name.startswith("PROF_"):
            prof_directories += 1

        if directory_path.name == "mindstudio_profiler_output":
            matches.extend(
                directory_path / filename
                for filename in filenames
                if filename.startswith("msprof_") and filename.endswith(".json")
            )

        should_report = False
        if prof_directories >= next_prof_report:
            next_prof_report += PROGRESS_PROF_DIR_INTERVAL
            should_report = True
        if scanned_directories >= next_directory_report:
            next_directory_report += PROGRESS_DIRECTORY_INTERVAL
            should_report = True
        if should_report:
            print_progress(
                f"scanning {path_type}: directories={scanned_directories}, "
                f"PROF_*={prof_directories}, msprof_json={len(matches)}"
            )

    # os.walk intentionally does not follow the PROF_* directory symlinks used
    # by --additional-root. Search only their exported output directories here;
    # raw-profile discovery already handles the same symlinks directly.
    for profile_root in base.rglob("PROF_*"):
        if not profile_root.is_symlink() or not profile_root.is_dir():
            continue
        matches.extend(
            path
            for path in profile_root.glob(
                "device_*/mindstudio_profiler_output/msprof_*.json"
            )
            if path.is_file()
        )

    print_progress(
        f"scan complete for {path_type}: directories={scanned_directories}, "
        f"PROF_*={prof_directories}, msprof_json={len(matches)}"
    )
    return sorted(set(matches))


def slice_series_and_index(path: Path) -> tuple[str, int, int]:
    """Return (series stem, numeric series id, numeric slice index)."""
    match = re.search(r"\.slice_(\d+)$", path.name)
    if match:
        stem = path.name[: match.start()]
        series = re.search(r"(\d+)$", stem)
        return (
            stem,
            int(series.group(1)) if series else -1,
            int(match.group(1)),
        )
    return path.name, -1, -1


def slice_path_sort_key(path: Path) -> tuple[str, int, str, int]:
    stem, series, index = slice_series_and_index(path)
    # The stem must be part of the key so that paths sharing a series id
    # (e.g. "aicpu.data.0" and "aicpu.data.backup0") stay contiguous per
    # stem; iter_raw_additional_records groups on (stem, series).
    return (str(path.parent), series, stem, index)


def raw_data_slices(device_dir: Path, prefix: str) -> list[Path]:
    return sorted(
        (
            path
            for path in (device_dir / "data").glob(f"{prefix}*.slice_*")
            if not path.name.endswith(".done")
        ),
        key=slice_path_sort_key,
    )


def _record_origin(path: Path, offset: int, carry_len: int) -> str:
    """Describe where a parsed stream offset came from.

    A record that starts inside the tail carried over from the previous
    slice has no non-negative offset inside the current file, so name the
    carried tail instead of reporting a misleading negative file offset.
    """
    if carry_len and offset < carry_len:
        return (
            f"the tail carried over from the previous slice of {path} "
            f"(stream offset {offset})"
        )
    return (
        f"file offset {offset - carry_len} while parsing {path} "
        f"(stream offset {offset})"
    )


def iter_raw_additional_records(
    device_dir: Path,
) -> Iterable[tuple[int, int, int, bytes]]:
    # Slices of one series (e.g. aicpu.data.0.slice_*) are contiguous
    # fragments of a single byte stream that is cut at fixed sizes without
    # respecting 256-byte record boundaries. Parse each series as one
    # stream: an unconsumed slice tail is carried into the next slice, and
    # only the very end of the stream can hold a truncated record.
    for _, slices in itertools.groupby(
        raw_data_slices(device_dir, "aicpu.data."),
        key=lambda path: slice_series_and_index(path)[:2],
    ):
        carry = b""
        last_path = Path(device_dir)
        prev_index: int | None = None
        magic_skips = 0
        misaligned = False
        for path in slices:
            index = slice_series_and_index(path)[2]
            if prev_index is None:
                if index != 0:
                    log_message(
                        "WARNING",
                        f"raw AICPU data series of {path} starts at "
                        f"slice {index} instead of slice 0; records from "
                        "the missing earlier slices cannot be recovered "
                        "and the surviving records may be misaligned and "
                        "lack the additional-info magic",
                    )
                    misaligned = True
            elif index != prev_index + 1:
                if carry:
                    log_message(
                        "WARNING",
                        f"raw AICPU data series of {path} skipped from "
                        f"slice {prev_index} to slice {index}; dropping "
                        f"{len(carry)} bytes of carried data because the "
                        "missing slice may have changed the stream "
                        "alignment; the records that follow may also be "
                        "misaligned and lack the additional-info magic",
                    )
                    carry = b""
                else:
                    log_message(
                        "WARNING",
                        f"raw AICPU data series of {path} skipped from "
                        f"slice {prev_index} to slice {index}; records "
                        "from the missing slice cannot be recovered and "
                        "the records that follow may be misaligned and "
                        "lack the additional-info magic",
                    )
                misaligned = True
            prev_index = index
            try:
                data = carry + path.read_bytes()
            except OSError as exc:
                raise AnalysisError(f"failed to read raw AICPU data {path}: {exc}") from exc
            last_path = path

            carry_len = len(carry)
            complete_size = (
                len(data) // RAW_ADDITIONAL_RECORD_BYTES * RAW_ADDITIONAL_RECORD_BYTES
            )
            for offset in range(0, complete_size, RAW_ADDITIONAL_RECORD_BYTES):
                magic, _level, record_type, _thread_id, data_len, timestamp = (
                    struct.unpack_from("<HHIIIQ", data, offset)
                )
                if magic != RAW_ADDITIONAL_MAGIC:
                    if magic_skips < RAW_MAGIC_SKIP_WARNING_LIMIT:
                        reason = (
                            "; the series has missing slices, so it is "
                            "probably misaligned rather than corrupted"
                            if misaligned
                            else ""
                        )
                        log_message(
                            "WARNING",
                            f"raw AICPU record at {_record_origin(path, offset, carry_len)} "
                            f"lacks the additional-info magic{reason}; "
                            "skipping it",
                        )
                    magic_skips += 1
                    continue
                if data_len > RAW_ADDITIONAL_RECORD_BYTES - 24:
                    raise AnalysisError(
                        f"invalid additional-info dataLen {data_len} at "
                        f"{_record_origin(path, offset, carry_len)}"
                    )
                payload = data[offset + 24 : offset + 24 + data_len]
                yield record_type, data_len, timestamp, payload
            carry = data[complete_size:]

        if magic_skips > RAW_MAGIC_SKIP_WARNING_LIMIT:
            summary = (
                f"raw AICPU data series of {last_path} had "
                f"{magic_skips - RAW_MAGIC_SKIP_WARNING_LIMIT} further "
                "records lacking the additional-info magic that were "
                "skipped without individual warnings"
            )
            if misaligned:
                summary += (
                    "; the series has missing slices, so they are "
                    "probably misaligned rather than corrupted"
                )
            log_message("WARNING", summary)

        if not carry:
            continue
        context = last_path
        if len(carry) < 24:
            log_message(
                "WARNING",
                f"raw AICPU data stream of {context} ends with "
                f"{len(carry)} bytes, shorter than an additional-info "
                "header; ignoring them",
            )
            continue

        magic, _level, record_type, _thread_id, data_len, timestamp = (
            struct.unpack_from("<HHIIIQ", carry, 0)
        )
        if magic != RAW_ADDITIONAL_MAGIC or data_len > len(carry) - 24:
            log_message(
                "WARNING",
                f"raw AICPU data stream of {context} ends with "
                f"{len(carry)} bytes that do not hold a complete "
                "additional-info record; ignoring them",
            )
            continue

        payload = carry[24 : 24 + data_len]
        log_message(
            "WARNING",
            f"raw AICPU data stream of {context} ends with a truncated "
            f"{RAW_ADDITIONAL_RECORD_BYTES}-byte record; accepting its "
            f"complete {data_len}-byte payload and ignoring "
            f"{RAW_ADDITIONAL_RECORD_BYTES - len(carry)} bytes of padding",
        )
        yield record_type, data_len, timestamp, payload


def raw_profile_device_dir(profile_root: Path) -> tuple[Path, int]:
    device_dirs = sorted(
        path
        for path in profile_root.iterdir()
        if path.is_dir() and re.fullmatch(r"device_\d+", path.name)
    )
    if len(device_dirs) != 1:
        raise AnalysisError(
            f"expected one device_N directory under {profile_root}, found "
            f"{[path.name for path in device_dirs]}"
        )
    device_id = int(device_dirs[0].name.split("_", 1)[1])
    return device_dirs[0], device_id


def raw_profile_process_info(profile_root: Path) -> tuple[int | None, str]:
    info_path = profile_root / "host" / "info.json"
    try:
        with info_path.open("r", encoding="utf-8") as handle:
            info = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"failed to read raw profile metadata {info_path}: {exc}") from exc
    process_id: int | None
    try:
        process_id = int(info["pid"])
    except (KeyError, TypeError, ValueError):
        process_id = None
    return process_id, str(info.get("pid_name", ""))


def operator_from_process_name(process_name: str) -> str | None:
    normalized = process_name.strip().lower()
    ordered_tokens = sorted(
        RAW_PID_OPERATOR_MAP.items(), key=lambda item: len(item[0]), reverse=True
    )
    for token, operator in ordered_tokens:
        if token in normalized:
            return operator
    if len(normalized) != RAW_PID_COMM_LIMIT:
        return None
    candidates: set[str] = set()
    for start in range(len(normalized) - RAW_PID_TRUNCATED_TOKEN_MIN + 1):
        tail = normalized[start:]
        for token, operator in ordered_tokens:
            if len(tail) < len(token) and token.startswith(tail):
                candidates.add(operator)
    return candidates.pop() if len(candidates) == 1 else None


def raw_profile_level(device_dir: Path) -> str:
    sample_path = device_dir / "sample.json"
    try:
        with sample_path.open("r", encoding="utf-8") as handle:
            level = str(json.load(handle).get("prof_level", "")).strip().lower()
    except (OSError, ValueError, json.JSONDecodeError):
        return "raw"
    return level if level in {"level0", "level1"} else "raw"


def inspect_raw_hccl_dtype(device_dir: Path) -> str | None:
    """Read OpInfo dtype after classification; MC2 also emits this record."""
    dtype_values: set[str] = set()
    for record_type, data_len, _timestamp, payload in iter_raw_additional_records(
        device_dir
    ):
        if record_type != RAW_HCCL_OP_INFO_TYPE:
            continue
        if data_len < 36:
            raise AnalysisError(
                f"HCCL OpInfo in {device_dir} has dataLen {data_len}, expected 36"
            )
        dtype_enum = payload[1]
        dtype = HCCL_DTYPE_BY_ENUM.get(dtype_enum)
        if dtype is None:
            raise AnalysisError(
                f"unsupported hcom dataType enum {dtype_enum} in {device_dir}"
            )
        dtype_values.add(dtype)
    if len(dtype_values) > 1:
        raise AnalysisError(
            f"hcom AicpuKernel records in {device_dir} contain multiple "
            f"data types {sorted(dtype_values)}"
        )
    return next(iter(dtype_values), None)


def classify_raw_profile(
    profile_root: Path,
    root: Path,
    device_dir: Path,
    process_id: int | None,
    operator: str,
    rank_id: int,
    execution_scope: str,
    node_key: str,
    algorithm_logs: AlgorithmLogCatalog,
) -> tuple[str, str]:
    status = read_benchmark_case_status(profile_root, root)
    if status is not None and "path_type" in status.values:
        path_type = status.values["path_type"]
        if path_type not in {"api", "hccl"}:
            raise AnalysisError(
                f"invalid path_type={path_type!r} in {status.path}"
            )
        return path_type, f"benchmark metadata {status.path}: path_type={path_type}"

    # Historical captures have no path metadata. OpInfo is shared by both
    # paths, so only task boundaries and process-scoped logs identify them.
    has_api_log = process_id is not None and any(
        record.operator == operator and record.rank == rank_id
        for record in algorithm_records_for_process(
            algorithm_logs, execution_scope, node_key, process_id
        )
    )
    nodes, _op_infos, flags = parse_raw_aicpu_records(device_dir)
    stars_events, _complete_count, _diagnostics = parse_raw_stars_events(device_dir)
    starts = [event.start for event in stars_events]
    has_api_window = False
    for node in nodes:
        try:
            raw_api_kernel_boundaries(node, stars_events, starts)
        except AnalysisError:
            continue
        has_api_window = True
        break
    evidence = (
        f"historical evidence: MC2_ALG_INFO={has_api_log}, "
        f"API_CONDITION_window={has_api_window}, HCCL_flag_records={len(flags)}"
    )
    if flags and (has_api_log or has_api_window):
        raise AnalysisError(f"conflicting raw path evidence; {evidence}")
    if flags:
        return "hccl", evidence
    if has_api_window:
        return "api", evidence
    raise AnalysisError(f"insufficient raw path evidence; {evidence}")


def infer_raw_api_dtype(
    process_id: int | None,
    operator: str,
    rank_id: int,
    execution_scope: str,
    node_key: str,
    requested_dtype: str | None,
    algorithm_logs: AlgorithmLogCatalog,
) -> str:
    records = (
        [
            record
            for record in algorithm_records_for_process(
                algorithm_logs, execution_scope, node_key, process_id
            )
            if record.operator == operator and record.rank == rank_id
        ]
        if process_id is not None
        else []
    )
    log_dtypes = {record.src_dtype for record in records}
    if len(log_dtypes) == 1:
        dtype = next(iter(log_dtypes))
        if requested_dtype is not None and requested_dtype != dtype:
            log_message(
                "ERROR",
                f"API dtype conflict for pid={process_id}, operator={operator}, "
                f"rank={rank_id}: MC2_ALG_INFO={dtype}, -d={requested_dtype}; "
                "using MC2_ALG_INFO",
            )
        return dtype
    if len(log_dtypes) > 1:
        log_message(
            "ERROR",
            f"API pid={process_id}, operator={operator}, rank={rank_id} "
            f"contains multiple MC2_ALG_INFO source dtypes {sorted(log_dtypes)}; "
            "dtype is left blank",
        )
        return ""
    if requested_dtype is not None:
        log_message(
            "WARNING",
            f"API pid={process_id}, operator={operator}, rank={rank_id} "
            f"has no MC2_ALG_INFO dtype; falling back to -d {requested_dtype}",
        )
        return requested_dtype
    log_message(
        "ERROR",
        f"API pid={process_id}, operator={operator}, rank={rank_id} has no "
        "MC2_ALG_INFO source dtype and -d was not supplied; dtype is left blank",
    )
    return ""


def discover_raw_profiles(
    root: Path,
    npus: int,
    requested_dtype: str | None,
    algorithm_logs: AlgorithmLogCatalog,
) -> tuple[list[ProfileFile], set[tuple[str, str, str]]]:
    candidate_roots = sorted(
        {
            path
            for path in (
                ([root] if root.name.startswith("PROF_") else [])
                + list(root.rglob("PROF_*"))
            )
            if path.is_dir()
            and (path / "host" / "info.json").is_file()
            and any(path.glob("device_*/data/aicpu.data.*.slice_*"))
        }
    )
    profile_roots: list[Path] = []
    rank_manifests = discover_rank_manifests(root)
    for profile_root in candidate_roots:
        status = benchmark_case_status(profile_root, root)
        if status is not None and status != "PASS":
            log_message(
                "WARNING",
                f"raw profile skipped because benchmark case status is "
                f"{status}: {profile_root}",
            )
            continue
        profile_roots.append(profile_root)
    if not profile_roots:
        return [], set()

    print_progress(
        f"discovered {len(profile_roots)} raw PROF_* directories; "
        "raw aicpu.data/stars_soc.data parsing is enabled"
    )
    profiles: list[ProfileFile] = []
    seen_devices: set[tuple[str, str, str, int]] = set()
    for index, profile_root in enumerate(profile_roots, 1):
        try:
            device_dir, local_device_id = raw_profile_device_dir(profile_root)
            process_id, process_name = raw_profile_process_info(profile_root)
            node_key = node_scope_from_path(profile_root, root)
            execution_scope = execution_scope_from_path(profile_root, root)
            manifest = (
                rank_manifests.get((execution_scope, node_key, process_id))
                if process_id is not None
                else None
            )
            if rank_manifests and manifest is None:
                raise AnalysisError(
                    f"no MPI rank manifest for node={node_key or '<local>'}, "
                    f"pid={process_id}"
                )
            device_id = resolve_profile_rank(
                algorithm_logs, execution_scope, node_key, process_id,
                local_device_id, manifest,
            )
            operator = operator_from_process_name(process_name)
            if operator is None:
                raise AnalysisError(
                    f"cannot infer operator from pid_name {process_name!r}"
                )
            path_type, classification_reason = classify_raw_profile(
                profile_root,
                root,
                device_dir,
                process_id,
                operator,
                device_id,
                execution_scope,
                node_key,
                algorithm_logs,
            )
            log_message(
                "INFO",
                f"raw profile classified {profile_root}: path_type={path_type}; "
                f"{classification_reason}",
            )
            is_hccl = path_type == "hccl"
            dtype = (
                inspect_raw_hccl_dtype(device_dir) or ""
                if is_hccl
                else infer_raw_api_dtype(
                    process_id,
                    operator,
                    device_id,
                    execution_scope,
                    node_key,
                    requested_dtype,
                    algorithm_logs,
                )
            )
            if is_hccl and requested_dtype is not None and dtype != requested_dtype:
                log_message(
                    "ERROR",
                    f"HCCL dtype conflict in {profile_root}: hcom dataType={dtype}, "
                    f"-d={requested_dtype}; using hcom dataType",
                )
            if not 0 <= device_id < npus:
                raise AnalysisError(
                    f"device id {device_id} is outside [0, {npus - 1}]"
                )
            unique_key = (operator, dtype, path_type, device_id)
            if unique_key in seen_devices:
                raise AnalysisError(
                    f"duplicate {operator}/{dtype or '<blank>'}/{path_type} "
                    f"device {device_id}"
                )
            seen_devices.add(unique_key)
            profiles.append(
                ProfileFile(
                    path_type=path_type,
                    device_id=device_id,
                    json_path=profile_root / "host" / "info.json",
                    op_summary_path=None,
                    operator=operator,
                    dtype=dtype,
                    profiling_level=raw_profile_level(device_dir),
                    raw_profile_root=profile_root,
                    local_device_id=local_device_id,
                    node_key=node_key,
                    execution_scope=execution_scope,
                )
            )
        except AnalysisError as exc:
            log_message(
                "ERROR",
                f"raw profile classification skipped {profile_root}: {exc}",
            )
        if index % PROGRESS_PROF_DIR_INTERVAL == 0:
            print_progress(
                f"raw classification {index}/{len(profile_roots)} complete"
            )

    groups: dict[tuple[str, str, str], list[ProfileFile]] = defaultdict(list)
    for profile in profiles:
        groups[(profile.operator, profile.dtype, profile.path_type)].append(profile)
    for key, group in groups.items():
        devices = sorted(profile.device_id for profile in group)
        if devices != list(range(npus)):
            log_message(
                "ERROR",
                f"raw group {key[0]}/{key[1] or '<blank>'}/{key[2]} has "
                f"devices {devices}, expected {list(range(npus))}; available "
                "profiles will still be parsed and summary fields requiring all "
                "ranks will remain blank",
            )
    profiles.sort(
        key=lambda profile: (
            SUPPORTED_OPERATORS.index(profile.operator),
            profile.dtype,
            0 if profile.path_type == "hccl" else 1,
            profile.device_id,
        )
    )
    print_progress(
        "raw classification complete: "
        + ", ".join(
            f"{operator}/{dtype or '<blank>'}/{path_type}={len(group)}"
            for (operator, dtype, path_type), group in sorted(
                groups.items(),
                key=lambda item: (
                    SUPPORTED_OPERATORS.index(item[0][0]),
                    item[0][1],
                    item[0][2],
                ),
            )
        )
    )
    return profiles, set(groups)


def inspect_profile_identity(json_path: Path) -> tuple[str, str, set[str]]:
    api_operators: set[str] = set()
    hccl_operators: set[str] = set()
    trace_dtypes: set[str] = set()
    has_hccl_launcher = False
    overlap = b""

    try:
        with json_path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                searchable = overlap + chunk
                api_operators.update(
                    match.group(1).decode("ascii")
                    for match in API_KERNEL_SCAN_RE.finditer(searchable)
                )
                if HCCL_LAUNCH_SCAN_RE.search(searchable):
                    has_hccl_launcher = True
                hccl_operators.update(
                    HCCL_OP_MAP[match.group(1).decode("ascii")]
                    for match in HCCL_OP_SCAN_RE.finditer(searchable)
                )
                hccl_operators.update(
                    HCCL_DEVICE_OP_MAP[
                        match.group(1).decode("ascii").lower()
                    ]
                    for match in HCCL_DEVICE_KERNEL_SCAN_RE.finditer(searchable)
                )
                for event_match in HCCL_DEVICE_EVENT_SCAN_RE.finditer(searchable):
                    event_body = event_match.group("body")
                    if not HCCL_EVENT_ALG_TYPE_RE.search(event_body):
                        continue
                    dtype_match = HCCL_EVENT_DATA_TYPE_RE.search(event_body)
                    if dtype_match is None:
                        continue
                    dtype = normalize_dtype(
                        dtype_match.group(1).decode("ascii", errors="ignore")
                    )
                    if dtype is not None:
                        trace_dtypes.add(dtype)
                overlap = searchable[-PROFILE_SCAN_OVERLAP_BYTES:]
    except OSError as exc:
        raise AnalysisError(f"failed to inspect profiling JSON {json_path}: {exc}") from exc

    has_hccl_identity = has_hccl_launcher or bool(hccl_operators)
    if api_operators and has_hccl_identity:
        raise AnalysisError(
            f"both HCCL and API AICPU kernels found in one profile: {json_path}"
        )
    if api_operators:
        if len(api_operators) != 1:
            raise AnalysisError(
                f"multiple API operators found in {json_path}: "
                f"{sorted(api_operators)}"
            )
        return "api", next(iter(api_operators)), trace_dtypes
    if has_hccl_identity:
        if len(hccl_operators) != 1:
            detail = sorted(hccl_operators) if hccl_operators else "none"
            raise AnalysisError(
                f"cannot infer one HCCL operator from {json_path}: {detail}"
            )
        return "hccl", next(iter(hccl_operators)), trace_dtypes
    raise AnalysisError(
        "cannot classify profile as HCCL or API from AICPU kernel names: "
        f"{json_path}"
    )


def assign_profile_device_ids(
    operator: str,
    dtype: str,
    path_type: str,
    classified: Sequence[tuple[Path, Path | None, int | None, str]],
    npus: int,
) -> list[ProfileFile]:
    group_label = f"operator={operator}, dtype={dtype or '<blank>'}, path={path_type}"
    if len(classified) != npus:
        raise AnalysisError(
            f"detected {len(classified)} profiles for {group_label}, "
            f"expected -p {npus}"
        )

    used_ids: set[int] = set()
    unresolved: list[tuple[Path, Path | None, str]] = []
    profiles: list[ProfileFile] = []
    for json_path, op_summary, device_id, profiling_level in classified:
        if device_id is None:
            unresolved.append((json_path, op_summary, profiling_level))
            continue
        if device_id in used_ids:
            raise AnalysisError(
                f"duplicate Device ID {device_id} in {group_label}"
            )
        if device_id < 0 or device_id >= npus:
            raise AnalysisError(
                f"Device ID {device_id} is outside [0, {npus - 1}] in {json_path}"
            )
        used_ids.add(device_id)
        profiles.append(
            ProfileFile(
                path_type=path_type,
                device_id=device_id,
                json_path=json_path,
                op_summary_path=op_summary,
                operator=operator,
                dtype=dtype,
                profiling_level=profiling_level,
            )
        )

    remaining_ids = sorted(set(range(npus)) - used_ids)
    if len(remaining_ids) != len(unresolved):
        raise AnalysisError(
            f"cannot infer unique Device IDs for {group_label}: "
            + ", ".join(str(path) for path, _, _ in unresolved)
        )
    for device_id, (json_path, op_summary, profiling_level) in zip(
        remaining_ids, unresolved
    ):
        profiles.append(
            ProfileFile(
                path_type=path_type,
                device_id=device_id,
                json_path=json_path,
                op_summary_path=op_summary,
                operator=operator,
                dtype=dtype,
                profiling_level=profiling_level,
            )
        )
    return sorted(profiles, key=lambda profile: profile.device_id)


def resolve_profile_dtype(
    requested_dtype: str | None,
    path_type: str,
    trace_dtypes: set[str],
    api_log_dtypes: set[str],
    json_path: Path,
) -> str:
    if path_type == "api":
        source = f"[MC2_ALG_INFO] records paired with {json_path}"
        if len(api_log_dtypes) > 1:
            raise AnalysisError(
                f"multiple source data types {sorted(api_log_dtypes)} were "
                f"inferred from {source}; expected exactly one data type "
                "for each Profiling file"
            )
        if len(api_log_dtypes) == 1:
            log_dtype = next(iter(api_log_dtypes))
            if requested_dtype is not None and requested_dtype != log_dtype:
                raise AnalysisError(
                    f"-d {requested_dtype} conflicts with source data type "
                    f"{log_dtype} inferred from {source}"
                )
            return log_dtype
        if requested_dtype is not None:
            return requested_dtype
        raise AnalysisError(
            f"unable to infer API data type for {json_path}: no matching "
            "[MC2_ALG_INFO] source data type was found in the input "
            "directory; specify -d/--datatype explicitly"
        )

    inferred = trace_dtypes
    source = (
        "data_type in hcom_*_AicpuKernel_* events that also contain "
        f"alg_type in {json_path}"
    )
    if requested_dtype is not None:
        if inferred and inferred != {requested_dtype}:
            raise AnalysisError(
                f"-d {requested_dtype} conflicts with data types "
                f"{sorted(inferred)} inferred from {source}"
            )
        return requested_dtype
    if len(inferred) == 1:
        return next(iter(inferred))
    if inferred:
        raise AnalysisError(
            f"multiple data types {sorted(inferred)} were inferred from "
            f"{source}; expected exactly one data type for each Profiling file"
        )
    raise AnalysisError(
        f"unable to infer HCCL data type for {json_path}: "
        f"no supported data type was found in {source}; "
        "verify the profiling metadata or specify -d explicitly"
    )


def classify_profile_task(task: ProfileClassifyTask) -> ProfileClassifyResult:
    started = time.monotonic()
    profiling_level, directory_device_id = read_profile_layout(task.json_path)
    path_type, operator, trace_dtypes = inspect_profile_identity(task.json_path)
    op_summary = find_op_summary(task.json_path)
    summary_device_id = read_device_id(op_summary)
    if (
        summary_device_id is not None
        and directory_device_id is not None
        and summary_device_id != directory_device_id
    ):
        raise AnalysisError(
            f"Device ID {summary_device_id} in {op_summary} conflicts with "
            f"device_{directory_device_id} under "
            f"{find_profile_root(task.json_path)}"
        )
    device_id = (
        summary_device_id
        if summary_device_id is not None
        else directory_device_id
    )
    dtype = resolve_profile_dtype(
        task.requested_dtype,
        path_type,
        trace_dtypes,
        set(task.api_log_dtypes),
        task.json_path,
    )
    return ProfileClassifyResult(
        profile_index=task.profile_index,
        json_path=task.json_path,
        op_summary_path=op_summary,
        device_id=device_id,
        path_type=path_type,
        operator=operator,
        dtype=dtype,
        profiling_level=profiling_level,
        elapsed_seconds=time.monotonic() - started,
    )


def iter_profile_classify_results(
    tasks: Sequence[ProfileClassifyTask], jobs: int
) -> Iterable[ProfileClassifyResult]:
    worker_count = min(jobs, len(tasks))
    if worker_count <= 1:
        for task in tasks:
            yield classify_profile_task(task)
        return

    try:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            yield from executor.map(classify_profile_task, tasks, chunksize=1)
    except AnalysisError:
        raise
    except Exception as exc:
        raise AnalysisError(f"parallel profile classification failed: {exc}") from exc


def discover_profiles(
    root: Path,
    npus: int,
    requested_dtype: str | None = None,
    jobs: int = DEFAULT_JOBS,
    algorithm_logs: AlgorithmLogCatalog | None = None,
) -> tuple[list[ProfileFile], set[tuple[str, str, str]]]:
    all_matches = find_profiling_jsons(root, "input")
    matches: list[Path] = []
    for json_path in all_matches:
        status = benchmark_case_status(json_path, root)
        if status is not None and status != "PASS":
            log_message(
                "WARNING",
                f"exported profile skipped because benchmark case status is "
                f"{status}: {json_path}",
            )
            continue
        matches.append(json_path)
    if not matches:
        raise AnalysisError(f"no msprof_*.json files found under {root}")

    rank_manifests = discover_rank_manifests(root)
    profile_rank_info: dict[Path, tuple[int, int, str]] = {}
    classified: dict[
        tuple[str, str, str],
        list[tuple[Path, Path | None, int | None, str]],
    ] = defaultdict(list)
    classify_tasks: list[ProfileClassifyTask] = []
    for index, json_path in enumerate(matches):
        process_id = profile_process_id(json_path)
        node_key = node_scope_from_path(json_path, root)
        api_log_dtypes: set[str] = set()
        if algorithm_logs is not None and process_id is not None:
            for record in algorithm_records_for_process(
                algorithm_logs,
                execution_scope_from_path(json_path, root),
                node_key,
                process_id,
            ):
                api_log_dtypes.add(record.src_dtype)
        classify_tasks.append(
            ProfileClassifyTask(
                index,
                json_path,
                requested_dtype,
                tuple(sorted(api_log_dtypes)),
            )
        )
    worker_count = min(jobs, len(classify_tasks))
    print_progress(
        f"classifying {len(matches)} profiling JSON files with "
        f"workers={worker_count}"
    )
    profiling_levels: set[str] = set()
    for result_index, result in enumerate(
        iter_profile_classify_results(classify_tasks, jobs), 1
    ):
        process_id = profile_process_id(result.json_path)
        node_key = node_scope_from_path(result.json_path, root)
        execution_scope = execution_scope_from_path(result.json_path, root)
        local_device_id = result.device_id
        manifest = (
            rank_manifests.get((execution_scope, node_key, process_id))
            if process_id is not None
            else None
        )
        if rank_manifests and manifest is None:
            raise AnalysisError(
                f"no MPI rank manifest for exported profile node="
                f"{node_key or '<local>'}, pid={process_id}"
            )
        global_rank = resolve_profile_rank(
            algorithm_logs or AlgorithmLogCatalog(), execution_scope,
            node_key, process_id, local_device_id, manifest,
        )
        if global_rank is None:
            resolved_device_id = None
        else:
            resolved_device_id = global_rank
            profile_rank_info[result.json_path] = (
                local_device_id if local_device_id is not None else global_rank,
                global_rank,
                node_key,
            )
        profiling_levels.add(result.profiling_level)
        group_key = (result.operator, result.dtype, result.path_type)
        classified[group_key].append(
            (
                result.json_path,
                result.op_summary_path,
                resolved_device_id,
                result.profiling_level,
            )
        )
        print_progress(
            f"[{result_index}/{len(matches)}] classified "
            f"{result.json_path.parent.parent.name}/{result.json_path.name} "
            f"as {result.path_type}, operator={result.operator}, "
            f"dtype={result.dtype or '<blank>'}, "
            f"profiling_level={result.profiling_level}, "
            f"rank={resolved_device_id if resolved_device_id is not None else 'unresolved'}, "
            f"worker_elapsed={result.elapsed_seconds:.1f}s"
        )
    print_progress(
        "detected collection profiling levels: "
        f"{sorted(profiling_levels)}; parse_strategy=level0-compatible"
    )

    profiles: list[ProfileFile] = []
    by_capture = defaultdict(list)
    for (operator, dtype, path_type), items in classified.items():
        for item in items:
            entry = entry_capture.metadata(item[0])
            capture_id = entry["entry_id"] if entry is not None else -1
            by_capture[(operator, dtype, path_type, capture_id)].append(item)
    for operator, dtype, path_type, capture_id in sorted(
        by_capture,
        key=lambda key: (
            SUPPORTED_OPERATORS.index(key[0]),
            key[1],
            0 if key[2] == "hccl" else 1,
        ),
    ):
        assigned = assign_profile_device_ids(
                operator,
                dtype,
                path_type,
                by_capture[(operator, dtype, path_type, capture_id)],
                npus,
            )
        profiles.extend(
            replace(
                profile,
                local_device_id=profile_rank_info.get(
                    profile.json_path, (profile.device_id, profile.device_id, "")
                )[0],
                node_key=profile_rank_info.get(
                    profile.json_path, (profile.device_id, profile.device_id, "")
                )[2],
                execution_scope=execution_scope_from_path(profile.json_path, root),
            )
            for profile in assigned
        )
    group_keys = set(classified)
    profiles.sort(
        key=lambda profile: (
            SUPPORTED_OPERATORS.index(profile.operator),
            profile.dtype,
            0 if profile.path_type == "hccl" else 1,
            profile.device_id,
        )
    )
    print_progress(
        "classification complete: "
        + ", ".join(
            f"{operator}/{dtype or '<blank>'}/{path_type}={len(classified[key])}"
            for key in sorted(
                group_keys,
                key=lambda item: (
                    SUPPORTED_OPERATORS.index(item[0]),
                    item[1],
                    item[2],
                ),
            )
            for operator, dtype, path_type in (key,)
        )
    )
    return profiles, group_keys


def event_integer_arg(event: Event, key: str) -> int:
    try:
        return int(event.args[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisError(
            f"{event.name} is missing integer argument {key!r}"
        ) from exc


def load_hccl_level0_boundaries(
    profile: ProfileFile,
) -> list[HcclTaskBoundary]:
    profile_root = find_profile_root(profile.json_path)
    database = (
        profile_root
        / f"device_{profile.local_device_id if profile.local_device_id >= 0 else profile.device_id}"
        / "sqlite"
        / "kfc_info.db"
    )
    if not database.is_file():
        raise AnalysisError(
            f"HCCL Level-0 profiling requires {database}; keep the original "
            "device_N/sqlite/kfc_info.db instead of retaining only "
            "mindstudio_profiler_output"
        )

    uri = database.resolve().as_uri() + "?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as connection:
            rows = connection.execute(
                """
                SELECT aicpu_stream_id, aicpu_task_id,
                       stream_id, task_id, type
                FROM AicpuMasterStreamHcclTask
                ORDER BY timestamp, rowid
                """
            ).fetchall()
    except sqlite3.Error as exc:
        raise AnalysisError(
            f"failed to read AicpuMasterStreamHcclTask from {database}: {exc}"
        ) from exc

    if not rows or len(rows) % 2 != 0:
        raise AnalysisError(
            f"invalid AicpuMasterStreamHcclTask row count {len(rows)} in "
            f"{database}; expected one type=0/type=1 pair per launcher"
        )

    boundaries: list[HcclTaskBoundary] = []
    for row_index in range(0, len(rows), 2):
        first_row = rows[row_index]
        last_row = rows[row_index + 1]
        try:
            first_values = tuple(int(value) for value in first_row)
            last_values = tuple(int(value) for value in last_row)
        except (TypeError, ValueError) as exc:
            raise AnalysisError(
                f"non-integer HCCL task mapping at rows "
                f"{row_index + 1}-{row_index + 2} in {database}"
            ) from exc
        (
            first_aicpu_stream,
            first_aicpu_task,
            first_stream,
            first_task,
            first_type,
        ) = first_values
        (
            last_aicpu_stream,
            last_aicpu_task,
            last_stream,
            last_task,
            last_type,
        ) = last_values
        if first_type != 0 or last_type != 1:
            raise AnalysisError(
                f"invalid HCCL task mapping types {first_type}/{last_type} "
                f"at rows {row_index + 1}-{row_index + 2} in {database}"
            )
        if (
            first_aicpu_stream != last_aicpu_stream
            or first_aicpu_task != last_aicpu_task
        ):
            raise AnalysisError(
                f"HCCL task mapping rows {row_index + 1}-{row_index + 2} "
                f"refer to different AICPU launchers in {database}"
            )
        boundaries.append(
            HcclTaskBoundary(
                aicpu_stream_id=first_aicpu_stream,
                aicpu_task_id=first_aicpu_task,
                first_stream_id=first_stream,
                first_task_id=first_task,
                last_stream_id=last_stream,
                last_task_id=last_task,
            )
        )
    return boundaries


def build_communication_task_index(
    trace: ParsedTrace,
) -> dict[int, list[Event]]:
    index: dict[int, list[Event]] = defaultdict(list)
    for event in trace.events:
        if event.pid not in trace.hardware_pids or not is_communication_event(event):
            continue
        try:
            task_id = event_integer_arg(event, "Task Id")
        except AnalysisError:
            continue
        index[task_id].append(event)
    for events in index.values():
        events.sort(key=lambda event: (event.start, event.end))
    return index


def parse_hccl_level0_sample(
    trace: ParsedTrace,
    launcher: Event,
    next_launcher: Event | None,
    boundary: HcclTaskBoundary,
    task_index: Mapping[int, Sequence[Event]],
    profile: ProfileFile,
    operator: str,
    dtype: str,
    data_size: int,
    size_index: int,
    call_index: int,
    measured_iteration: int,
    ranks: int,
) -> Sample:
    first_candidates = [
        event
        for event in task_index.get(boundary.first_task_id, ())
        if event.start >= launcher.start
    ]
    if not first_candidates:
        raise AnalysisError(
            f"cannot find first HCCL communication task "
            f"{boundary.first_task_id} after launcher"
        )
    first = first_candidates[0]

    last_candidates = [
        event
        for event in task_index.get(boundary.last_task_id, ())
        if event.start >= first.start
    ]
    if not last_candidates:
        raise AnalysisError(
            f"cannot find last HCCL communication task "
            f"{boundary.last_task_id} after first task"
        )
    last = last_candidates[0]
    communication = last.end - first.start
    if first.start < launcher.start or communication < 0:
        raise AnalysisError("invalid HCCL Level-0 phase boundaries")

    communication_events = [
        event
        for event in events_in_window(
            trace, first.start, last.end, trace.hardware_pids
        )
        if is_communication_event(event)
        and event.start >= first.start
        and event.end <= last.end
    ]
    if not communication_events:
        raise AnalysisError(
            "no HCCL communication task inside Level-0 boundary envelope"
        )

    return Sample(
        path_type="hccl",
        profile_path=relative_display_path(profile.json_path),
        operator=operator,
        dtype=dtype,
        data_size=data_size,
        ranks=ranks,
        device_id=profile.device_id,
        size_index=size_index,
        call_index=call_index,
        measured_iteration=measured_iteration,
        kernel_start=launcher.start,
        first_boundary_start=first.start,
        first_condition_end=None,
        first_communication_start=first.start,
        last_boundary_end=last.end,
        kernel_or_next_start=(
            next_launcher.start if next_launcher is not None else launcher.end
        ),
        communication_task_count=len(communication_events),
        condition_count=0,
        hccl_communication_us=communication,
    )


def parse_api_sample(
    trace: ParsedTrace,
    kernel: Event,
    profile: ProfileFile,
    operator: str,
    dtype: str,
    data_size: int,
    size_index: int,
    call_index: int,
    measured_iteration: int,
    ranks: int,
) -> Sample:
    window = events_in_window(
        trace, kernel.start, kernel.end, trace.hardware_pids
    )
    conditions = [event for event in window if is_condition_event(event)]
    if len(conditions) < 2:
        raise AnalysisError(
            f"expected at least two CONDITION tasks, found {len(conditions)}"
        )
    conditions.sort(key=lambda event: (event.start, event.end))
    first_condition = conditions[0]
    last_condition = max(conditions[1:], key=lambda event: event.end)
    communication_streams = {event.tid for event in conditions}

    communication_events = [
        event
        for event in window
        if event.tid in communication_streams
        and not is_condition_event(event)
        and is_communication_event(event)
        and event.start >= first_condition.end
        and event.start < last_condition.end
    ]
    if not communication_events:
        raise AnalysisError("no API communication task between CONDITION tasks")
    first_communication = min(communication_events, key=lambda event: event.start)

    head = first_condition.start - kernel.start
    expand = first_communication.start - first_condition.end
    communication = last_condition.end - first_communication.start
    tail = kernel.end - last_condition.end
    kernel_duration = kernel.end - kernel.start
    if min(head, expand, communication, tail, kernel_duration) < 0:
        raise AnalysisError("invalid API phase boundaries")

    return Sample(
        path_type="api",
        profile_path=relative_display_path(profile.json_path),
        operator=operator,
        dtype=dtype,
        data_size=data_size,
        ranks=ranks,
        device_id=profile.device_id,
        size_index=size_index,
        call_index=call_index,
        measured_iteration=measured_iteration,
        kernel_start=kernel.start,
        first_boundary_start=first_condition.start,
        first_condition_end=first_condition.end,
        first_communication_start=first_communication.start,
        last_boundary_end=last_condition.end,
        kernel_or_next_start=kernel.end,
        communication_task_count=len(communication_events),
        condition_count=len(conditions),
        api_head_us=head,
        api_expand_us=expand,
        api_communication_us=communication,
        api_tail_us=tail,
        api_kernel_us=kernel_duration,
    )


def parse_profile(
    profile: ProfileFile,
    trace: ParsedTrace,
    operator: str,
    dtype: str,
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    ranks: int,
    hccl_has_check_call: bool = True,
) -> tuple[list[Sample], dict[int, tuple[Decimal, Decimal]], Audit]:
    hardware_pids = trace.hardware_pids
    if not hardware_pids:
        raise AnalysisError(
            f"cannot identify Ascend Hardware process in {profile.json_path}"
        )

    if profile.path_type == "hccl":
        kernel_name = "HcclLaunchAicpuKernel"
        calls_per_size = (
            warmup_iters + iters + (1 if hccl_has_check_call else 0)
        )
        kernel_match = lambda event: event.name == kernel_name
    else:
        calls_per_size = warmup_iters + iters
        kernel_match = lambda event: bool(API_KERNEL_RE.fullmatch(event.name))

    kernels = [
        event
        for event in trace.events
        if event.pid in hardware_pids and kernel_match(event)
    ]
    kernels.sort(key=lambda event: event.start)
    hccl_level0_boundaries: list[HcclTaskBoundary] = []
    communication_task_index: dict[int, list[Event]] = {}
    if profile.path_type == "hccl":
        hccl_level0_boundaries = load_hccl_level0_boundaries(profile)
        if len(hccl_level0_boundaries) != len(kernels):
            raise AnalysisError(
                f"HCCL Level-0 task mapping count "
                f"{len(hccl_level0_boundaries)} does not match launcher count "
                f"{len(kernels)} in {profile.json_path}"
            )
        for kernel_index, (kernel, boundary) in enumerate(
            zip(kernels, hccl_level0_boundaries)
        ):
            launcher_stream_id = event_integer_arg(
                kernel, "Physic Stream Id"
            )
            launcher_task_id = event_integer_arg(kernel, "Task Id")
            if (
                launcher_stream_id != boundary.aicpu_stream_id
                or launcher_task_id != boundary.aicpu_task_id
            ):
                raise AnalysisError(
                    f"HCCL Level-0 mapping {kernel_index} identifies AICPU "
                    f"launcher {boundary.aicpu_stream_id}/"
                    f"{boundary.aicpu_task_id}, but JSON contains "
                    f"{launcher_stream_id}/{launcher_task_id}"
                )
        communication_task_index = build_communication_task_index(trace)

    expected_kernel_count = len(sizes) * calls_per_size
    expected_samples = len(sizes) * iters
    align_extra = len(sizes) * iters
    if (
        profile.path_type == "api"
        and resolved_sync_mode(profile) == "device"
        and len(kernels) == expected_kernel_count + align_extra
    ):
        # -s device：每档 warmup 前缀之后为 [对齐,被测] 交替（对齐轮是控制流上
        # 的同算子 tiny 执行，与被测轮同名不可按名字区分），剔除对齐 kernel
        # 后按原逻辑配对。
        kernels = _drop_align_entries(
            kernels, sizes, warmup_iters, iters, calls_per_size
        )
        log_message(
            "INFO",
            f"api device {profile.device_id}: align-op pairing detected, "
            f"dropped {align_extra} align kernels",
        )
    samples: list[Sample] = []
    kernel_windows: dict[int, tuple[Decimal, Decimal]] = {}
    anomaly_count = 0
    kernel_count_valid = len(kernels) == expected_kernel_count

    if kernel_count_valid:
        for size_index, data_size in enumerate(sizes):
            base = size_index * calls_per_size
            kernel_windows[data_size] = (
                kernels[base].start,
                kernels[base + calls_per_size - 1].end,
            )
            for measured_index in range(iters):
                call_index = warmup_iters + measured_index
                kernel_index = base + call_index
                try:
                    if profile.path_type == "hccl":
                        sample = parse_hccl_level0_sample(
                            trace,
                            kernels[kernel_index],
                            (
                                kernels[kernel_index + 1]
                                if kernel_index + 1 < len(kernels)
                                else None
                            ),
                            hccl_level0_boundaries[kernel_index],
                            communication_task_index,
                            profile,
                            operator,
                            dtype,
                            data_size,
                            size_index,
                            call_index,
                            measured_index + 1,
                            ranks,
                        )
                    else:
                        sample = parse_api_sample(
                            trace,
                            kernels[kernel_index],
                            profile,
                            operator,
                            dtype,
                            data_size,
                            size_index,
                            call_index,
                            measured_index + 1,
                            ranks,
                        )
                except (AnalysisError, IndexError) as exc:
                    anomaly_count += 1
                    log_message(
                        "WARNING",
                        f"{profile.path_type} device {profile.device_id}, "
                        f"size {data_size}, iteration "
                        f"{measured_index + 1}: {exc}",
                    )
                    continue
                samples.append(sample)
    else:
        anomaly_count = expected_samples
        if not kernel_count_valid:
            log_message(
                "WARNING",
                f"{profile.path_type} device {profile.device_id}: kernel count "
                f"{len(kernels)} != expected {expected_kernel_count}; samples "
                "from this device are skipped",
            )

    status = (
        "PASS"
        if kernel_count_valid
        and len(samples) == expected_samples
        and anomaly_count == 0
        else "FAIL"
    )
    audit = Audit(
        path_type=profile.path_type,
        operator=operator,
        dtype=dtype,
        device_id=profile.device_id,
        profile_path=relative_display_path(profile.json_path),
        kernel_count=len(kernels),
        expected_kernel_count=expected_kernel_count,
        valid_samples=len(samples),
        expected_samples=expected_samples,
        anomaly_count=anomaly_count,
        status=status,
    )
    return samples, kernel_windows, audit


def parse_raw_aicpu_records(
    device_dir: Path,
) -> tuple[
    list[RawAicpuNode],
    list[RawHcclOpInfo],
    list[RawHcclFlagTask],
]:
    nodes: list[RawAicpuNode] = []
    hccl_ops: list[RawHcclOpInfo] = []
    flags: list[RawHcclFlagTask] = []
    for record_type, data_len, timestamp, payload in iter_raw_additional_records(
        device_dir
    ):
        if record_type == RAW_AICPU_NODE_TYPE:
            if data_len < 128:
                raise AnalysisError(
                    f"AICPU node record in {device_dir} has dataLen {data_len}, "
                    "expected at least 128"
                )
            stream_id, task_id = struct.unpack_from("<HH", payload, 0)
            run_start_tick = struct.unpack_from("<Q", payload, 16)[0]
            run_end_tick = struct.unpack_from("<Q", payload, 56)[0]
            if run_start_tick == 0 or run_end_tick == 0:
                raise AnalysisError(
                    f"AICPU node {stream_id}/{task_id} in {device_dir} lacks "
                    "Device counter timestamps"
                )
            if run_end_tick < run_start_tick:
                raise AnalysisError(
                    f"AICPU node {stream_id}/{task_id} in {device_dir} has "
                    f"runEndTick {run_end_tick} before runStartTick "
                    f"{run_start_tick}"
                )
            # Match STARS sysCount in the Device CNTVCT time domain. The
            # adjacent runStartTime/runEndTime fields are derived with
            # ``cntvct * 1000000ULL / cntfrq`` in Runtime and their absolute
            # values can wrap when the uint64 multiplication overflows.
            run_start = Decimal(run_start_tick) / RAW_CYCLES_PER_US
            run_end = Decimal(run_end_tick) / RAW_CYCLES_PER_US
            nodes.append(
                RawAicpuNode(
                    stream_id=stream_id,
                    task_id=task_id,
                    start=run_start,
                    end=run_end,
                )
            )
            continue
        if record_type == RAW_HCCL_OP_INFO_TYPE:
            if data_len < 36:
                raise AnalysisError(
                    f"HCCL OpInfo in {device_dir} has dataLen {data_len}, "
                    "expected 36"
                )
            dtype_enum = payload[1]
            dtype = HCCL_DTYPE_BY_ENUM.get(dtype_enum)
            if dtype is None:
                raise AnalysisError(
                    f"unsupported hcom dataType enum {dtype_enum} in "
                    f"{device_dir}"
                )
            task_id = struct.unpack_from("<I", payload, 32)[0]
            hccl_ops.append(
                RawHcclOpInfo(
                    dtype=dtype,
                    task_id=task_id,
                    timestamp=timestamp,
                )
            )
            continue
        if record_type == RAW_HCCL_FLAG_TASK_TYPE:
            if data_len < 16:
                raise AnalysisError(
                    f"HCCL flag task in {device_dir} has dataLen {data_len}, "
                    "expected 16"
                )
            (
                aicpu_task_low,
                aicpu_task_high,
                communication_task_low,
                communication_task_high,
                flag_type,
                _reserve0,
                _reserve1,
                _reserve2,
            ) = struct.unpack_from("<8H", payload, 0)
            flags.append(
                RawHcclFlagTask(
                    aicpu_task_key=(
                        (aicpu_task_high << 16) | aicpu_task_low
                    ),
                    communication_task_key=(
                        (communication_task_high << 16)
                        | communication_task_low
                    ),
                    flag_type=flag_type,
                    timestamp=timestamp,
                )
            )
    nodes.sort(key=lambda node: (node.start, node.end))
    hccl_ops.sort(key=lambda item: item.timestamp)
    flags.sort(key=lambda item: item.timestamp)
    return nodes, hccl_ops, flags


def parse_raw_stars_events(
    device_dir: Path,
) -> tuple[list[RawStarsEvent], int, list[str]]:
    pending: dict[tuple[int, int], list[Decimal]] = defaultdict(list)
    events: list[RawStarsEvent] = []
    diagnostics: list[str] = []
    complete_records = 0
    for path in raw_data_slices(device_dir, "stars_soc.data."):
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise AnalysisError(f"failed to read raw STARS data {path}: {exc}") from exc
        if len(data) % RAW_STARS_RECORD_BYTES != 0:
            raise AnalysisError(
                f"raw STARS data size {len(data)} in {path} is not aligned "
                f"to {RAW_STARS_RECORD_BYTES} bytes"
            )
        for offset in range(0, len(data), RAW_STARS_RECORD_BYTES):
            (
                first_word,
                magic,
                task_low,
                task_high,
                sys_count_low,
                sys_count_high,
            ) = struct.unpack_from("<HHHHII", data, offset)
            if magic != RAW_STARS_MAGIC:
                continue
            log_type = first_word & 0x3F
            if log_type not in {RAW_STARS_TASK_START, RAW_STARS_TASK_END}:
                continue
            complete_records += 1
            sqe_type = (first_word >> 10) & 0x3F
            task_key = (task_high << 16) | task_low
            cycle = (sys_count_high << 32) | sys_count_low
            timestamp_us = Decimal(cycle) / RAW_CYCLES_PER_US
            pending_key = (task_key, sqe_type)
            if log_type == RAW_STARS_TASK_START:
                pending[pending_key].append(timestamp_us)
                continue
            starts = pending.get(pending_key)
            if not starts:
                diagnostics.append(
                    f"STARS task {task_key:#x} sqeType={sqe_type} has an "
                    f"end record without a start record in {path}"
                )
                continue
            start = starts.pop(0)
            if timestamp_us < start:
                diagnostics.append(
                    f"STARS task {task_key:#x} sqeType={sqe_type} ends before "
                    f"it starts in {path}"
                )
                continue
            events.append(
                RawStarsEvent(
                    task_key=task_key,
                    sqe_type=sqe_type,
                    start=start,
                    end=timestamp_us,
                )
            )
    unmatched = sum(len(starts) for starts in pending.values())
    if unmatched:
        diagnostics.append(
            f"{unmatched} STARS task start records have no matching end record "
            f"under {device_dir}"
        )
    events.sort(key=lambda event: (event.start, event.end, event.task_key))
    return events, complete_records, diagnostics


def raw_device_time_to_epoch_offset_us(
    profile_root: Path, device_dir: Path
) -> Decimal:
    start_info_paths = sorted(
        path
        for path in device_dir.glob("start_info.*")
        if not path.name.endswith(".done")
    )
    dev_start_paths = sorted(
        path
        for path in device_dir.glob("dev_start.log.*")
        if not path.name.endswith(".done")
    )
    host_start_paths = sorted(
        path
        for path in device_dir.glob("host_start.log.*")
        if not path.name.endswith(".done")
    )
    if (
        len(start_info_paths) != 1
        or len(dev_start_paths) != 1
        or len(host_start_paths) != 1
    ):
        raise AnalysisError(
            f"cannot build device-to-wall clock mapping for {profile_root}: "
            f"start_info={start_info_paths}, dev_start={dev_start_paths}, "
            f"host_start={host_start_paths}"
        )
    try:
        with start_info_paths[0].open("r", encoding="utf-8") as handle:
            start_info = json.load(handle)
        collection_begin_us = Decimal(
            str(start_info["collectionTimeBegin"])
        )
        collection_monotonic_ns = Decimal(
            str(start_info["clockMonotonicRaw"])
        )
        dev_start_text = dev_start_paths[0].read_text(
            encoding="utf-8", errors="replace"
        )
        host_start_text = host_start_paths[0].read_text(
            encoding="utf-8", errors="replace"
        )
    except (OSError, KeyError, ValueError, InvalidOperation) as exc:
        raise AnalysisError(
            f"failed to read raw clock mapping under {device_dir}: {exc}"
        ) from exc

    device_counter_match = re.search(
        r"^cntvct:\s*(\d+)\s*$",
        dev_start_text,
        re.MULTILINE,
    )
    if device_counter_match is None:
        raise AnalysisError(f"missing cntvct in {dev_start_paths[0]}")
    host_monotonic_match = re.search(
        r"^clock_monotonic_raw:\s*(\d+)\s*$",
        host_start_text,
        re.MULTILINE,
    )
    if host_monotonic_match is None:
        raise AnalysisError(
            f"missing clock_monotonic_raw in {host_start_paths[0]}"
        )

    device_counter_us = (
        Decimal(device_counter_match.group(1)) / RAW_CYCLES_PER_US
    )
    host_anchor_monotonic_us = (
        Decimal(host_monotonic_match.group(1)) / Decimal(1000)
    )
    collection_monotonic_us = collection_monotonic_ns / Decimal(1000)

    # start_info pairs the collection wall clock with a Host monotonic
    # timestamp. host_start.log and dev_start.log are emitted from the same
    # GetHostAndDeviceTime sample and pair another Host monotonic timestamp
    # with the Device cntvct. Bridge both pairs before applying the offset to
    # raw AICPU/STARS timestamps, which are already expressed in Device
    # cntvct microseconds.
    return (
        collection_begin_us
        + host_anchor_monotonic_us
        - collection_monotonic_us
        - device_counter_us
    )


def raw_events_in_window(
    events: Sequence[RawStarsEvent],
    starts: Sequence[Decimal],
    begin: Decimal,
    end: Decimal,
) -> list[RawStarsEvent]:
    left = bisect.bisect_left(starts, begin)
    right = bisect.bisect_right(starts, end)
    return [
        event
        for event in events[left:right]
        if event.start >= begin and event.end <= end
    ]


def raw_api_kernel_boundaries(
    kernel: RawAicpuNode,
    stars_events: Sequence[RawStarsEvent],
    starts: Sequence[Decimal],
) -> tuple[
    RawStarsEvent,
    RawStarsEvent,
    RawStarsEvent,
    list[RawStarsEvent],
    int,
]:
    window = [
        event
        for event in raw_events_in_window(
            stars_events,
            starts,
            kernel.start,
            kernel.end,
        )
        if event.task_key & RAW_DEVICE_TASK_ID_HIGH_BIT
    ]
    conditions = sorted(
        (
            event
            for event in window
            if event.sqe_type == RAW_SQE_CONDITION
        ),
        key=lambda event: (event.start, event.end, event.task_key),
    )
    if len(conditions) < 2:
        raise AnalysisError(
            f"expected at least two CONDITION tasks, found {len(conditions)}"
        )

    first_condition = conditions[0]
    last_condition = max(
        conditions[1:],
        key=lambda event: (event.end, event.start, event.task_key),
    )
    communication_events = [
        event
        for event in window
        if event.sqe_type in RAW_COMMUNICATION_SQE_TYPES
        and event.start >= first_condition.end
        and event.start < last_condition.end
    ]
    if not communication_events:
        raise AnalysisError(
            "no UBDMA/SDMA/Notify task between CONDITION tasks"
        )
    first_communication = min(
        communication_events,
        key=lambda event: (event.start, event.end, event.task_key),
    )

    ordered_boundaries = (
        kernel.start <= first_condition.start
        and first_condition.start <= first_condition.end
        and first_condition.end <= first_communication.start
        and first_communication.start < last_condition.end
        and last_condition.end <= kernel.end
    )
    if not ordered_boundaries:
        raise AnalysisError(
            "invalid API raw phase order: "
            f"kernel=[{kernel.start},{kernel.end}], "
            f"first_condition=[{first_condition.start},"
            f"{first_condition.end}], "
            f"first_communication={first_communication.start}, "
            f"last_condition_end={last_condition.end}"
        )
    return (
        first_condition,
        first_communication,
        last_condition,
        communication_events,
        len(conditions),
    )


def parse_raw_api_profile(
    task: ProfileParseTask,
    nodes: Sequence[RawAicpuNode],
    stars_events: Sequence[RawStarsEvent],
    complete_event_count: int,
    diagnostics: list[str],
    wall_offset_us: Decimal | None,
) -> ProfileParseResult:
    profile = task.profile
    starts = [event.start for event in stars_events]
    kernels: list[RawAicpuNode] = []
    boundary_rejection_counts: dict[str, int] = defaultdict(int)
    for node in nodes:
        try:
            raw_api_kernel_boundaries(node, stars_events, starts)
            kernels.append(node)
        except AnalysisError as exc:
            reason = str(exc)
            if reason.startswith("invalid API raw phase order:"):
                reason = "invalid API raw phase order"
            boundary_rejection_counts[reason] += 1
            continue

    calls_per_size = task.warmup_iters + task.iters
    expected_kernel_count = len(task.sizes) * calls_per_size
    expected_samples = len(task.sizes) * task.iters
    align_extra = len(task.sizes) * task.iters
    if (
        profile.path_type == "api"
        and resolved_sync_mode(profile) == "device"
        and len(kernels) == expected_kernel_count + align_extra
    ):
        # -s device：每档 warmup 前缀之后为 [对齐,被测] 交替，剔除对齐 kernel。
        # path_type 判断为防御性显式化：本函数经 parse_raw_profile_task 的
        # else 分支只应收到 api 路径，不依赖调用点分发这一隐式契约。
        kernels = _drop_align_entries(
            kernels, task.sizes, task.warmup_iters, task.iters, calls_per_size
        )
        log_message(
            "INFO",
            f"api device {profile.device_id}: align-op pairing detected, "
            f"dropped {align_extra} align kernels",
        )
    samples: list[Sample] = []
    kernel_windows: dict[int, tuple[Decimal, Decimal]] = {}
    anomaly_count = 0
    if len(kernels) == expected_kernel_count:
        for size_index, data_size in enumerate(task.sizes):
            base = size_index * calls_per_size
            first_node = kernels[base]
            last_node = kernels[base + calls_per_size - 1]
            if wall_offset_us is not None:
                kernel_windows[data_size] = (
                    first_node.start + wall_offset_us,
                    last_node.end + wall_offset_us,
                )
            for measured_index in range(task.iters):
                call_index = task.warmup_iters + measured_index
                kernel = kernels[base + call_index]
                try:
                    (
                        first_condition,
                        first_communication,
                        last_condition,
                        communication_events,
                        condition_count,
                    ) = raw_api_kernel_boundaries(
                        kernel,
                        stars_events,
                        starts,
                    )
                    head = first_condition.start - kernel.start
                    expand = first_communication.start - first_condition.end
                    communication = (
                        last_condition.end - first_communication.start
                    )
                    tail = kernel.end - last_condition.end
                    kernel_duration = kernel.end - kernel.start
                    if min(
                        head,
                        expand,
                        communication,
                        tail,
                        kernel_duration,
                    ) < 0:
                        raise AnalysisError("invalid API raw phase boundaries")
                    samples.append(
                        Sample(
                            path_type="api",
                            profile_path=relative_display_path(
                                profile.raw_profile_root or profile.json_path
                            ),
                            operator=profile.operator,
                            dtype=profile.dtype,
                            data_size=data_size,
                            ranks=task.ranks,
                            device_id=profile.device_id,
                            size_index=size_index,
                            call_index=call_index,
                            measured_iteration=measured_index + 1,
                            kernel_start=kernel.start,
                            first_boundary_start=first_condition.start,
                            first_condition_end=first_condition.end,
                            first_communication_start=first_communication.start,
                            last_boundary_end=last_condition.end,
                            kernel_or_next_start=kernel.end,
                            communication_task_count=len(
                                communication_events
                            ),
                            condition_count=condition_count,
                            kernel_start_wall_us=(
                                kernel.start + wall_offset_us
                                if wall_offset_us is not None
                                else None
                            ),
                            api_head_us=head,
                            api_expand_us=expand,
                            api_communication_us=communication,
                            api_tail_us=tail,
                            api_kernel_us=kernel_duration,
                        )
                    )
                except (AnalysisError, IndexError) as exc:
                    anomaly_count += 1
                    diagnostics.append(
                        f"API device={profile.device_id}, size={data_size}, "
                        f"iteration={measured_index + 1}: {exc}"
                    )
    else:
        anomaly_count = expected_samples
        diagnostics.append(
            f"API device={profile.device_id} custom kernel count "
            f"{len(kernels)} != expected {expected_kernel_count}; all samples "
            "from this profile are skipped"
        )
        if boundary_rejection_counts:
            rejection_summary = ", ".join(
                f"{reason} ({count})"
                for reason, count in sorted(
                    boundary_rejection_counts.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            )
            diagnostics.append(
                f"API device={profile.device_id} AICPU node boundary "
                f"rejections: {rejection_summary}"
            )

    status = (
        "PASS"
        if len(kernels) == expected_kernel_count
        and len(samples) == expected_samples
        and anomaly_count == 0
        else "FAIL"
    )
    audit = Audit(
        path_type="api",
        operator=profile.operator,
        dtype=profile.dtype,
        device_id=profile.device_id,
        profile_path=relative_display_path(
            profile.raw_profile_root or profile.json_path
        ),
        kernel_count=len(kernels),
        expected_kernel_count=expected_kernel_count,
        valid_samples=len(samples),
        expected_samples=expected_samples,
        anomaly_count=anomaly_count,
        status=status,
    )
    return ProfileParseResult(
        profile_index=task.profile_index,
        profile=profile,
        samples=samples,
        kernel_windows=kernel_windows,
        audit=audit,
        retained_event_count=len(stars_events),
        complete_event_count=complete_event_count,
        load_seconds=0.0,
        phase_parse_seconds=0.0,
        elapsed_seconds=0.0,
        diagnostics=diagnostics,
    )


def parse_raw_hccl_profile(
    task: ProfileParseTask,
    nodes: Sequence[RawAicpuNode],
    hccl_ops: Sequence[RawHcclOpInfo],
    flags: Sequence[RawHcclFlagTask],
    stars_events: Sequence[RawStarsEvent],
    complete_event_count: int,
    diagnostics: list[str],
    wall_offset_us: Decimal | None,
) -> ProfileParseResult:
    profile = task.profile
    stars_starts = [event.start for event in stars_events]
    event_index: dict[int, list[RawStarsEvent]] = defaultdict(list)
    for event in stars_events:
        event_index[event.task_key].append(event)

    node_index: dict[int, list[RawAicpuNode]] = defaultdict(list)
    for node in nodes:
        node_index[node.task_id].append(node)
    node_offsets: dict[int, int] = defaultdict(int)
    previous_kernel_start: Decimal | None = None

    calls: list[
        tuple[
            RawHcclOpInfo,
            Decimal,
            Decimal,
            int,
            RawAicpuNode,
        ]
    ] = []
    if len(flags) != len(hccl_ops) * 2:
        diagnostics.append(
            f"HCCL flag task count {len(flags)} != 2 * OpInfo count "
            f"{len(hccl_ops)}"
        )
    pair_count = min(len(hccl_ops), len(flags) // 2)
    for call_index in range(pair_count):
        op_info = hccl_ops[call_index]
        head = flags[call_index * 2]
        tail = flags[call_index * 2 + 1]
        try:
            if head.flag_type != 0 or tail.flag_type != 1:
                raise AnalysisError(
                    f"flag types are {head.flag_type}/{tail.flag_type}, "
                    "expected 0/1"
                )
            if head.aicpu_task_key != tail.aicpu_task_key:
                raise AnalysisError(
                    "HEAD and TAIL refer to different AICPU kernels"
                )
            if op_info.task_id != head.aicpu_task_key:
                raise AnalysisError(
                    f"OpInfo task {op_info.task_id} != flag AICPU task "
                    f"{head.aicpu_task_key}"
                )
            node_task_id = op_info.task_id & 0xFFFF
            candidates = node_index.get(node_task_id, ())
            candidate_offset = node_offsets[node_task_id]
            while (
                candidate_offset < len(candidates)
                and previous_kernel_start is not None
                and candidates[candidate_offset].start < previous_kernel_start
            ):
                candidate_offset += 1
            if candidate_offset >= len(candidates):
                raise AnalysisError(
                    f"missing unused hcom AICPU node for task "
                    f"{op_info.task_id}"
                )
            kernel = candidates[candidate_offset]
            node_offsets[node_task_id] = candidate_offset + 1
            previous_kernel_start = kernel.start
            first_candidates = event_index.get(
                head.communication_task_key, ()
            )
            last_candidates = event_index.get(
                tail.communication_task_key, ()
            )
            if not first_candidates or not last_candidates:
                raise AnalysisError(
                    f"missing STARS boundary event for "
                    f"{head.communication_task_key:#x}/"
                    f"{tail.communication_task_key:#x}"
                )
            first = first_candidates[0]
            last = next(
                (
                    candidate
                    for candidate in last_candidates
                    if candidate.end >= first.start
                ),
                None,
            )
            if last is None:
                raise AnalysisError("TAIL event precedes HEAD event")
            communication_task_count = sum(
                1
                for event in raw_events_in_window(
                    stars_events,
                    stars_starts,
                    first.start,
                    last.end,
                )
                if event.task_key & RAW_DEVICE_TASK_ID_HIGH_BIT
                and event.sqe_type
                in RAW_COMMUNICATION_SQE_TYPES | {RAW_SQE_CONDITION}
            )
            calls.append(
                (
                    op_info,
                    first.start,
                    last.end,
                    communication_task_count,
                    kernel,
                )
            )
        except AnalysisError as exc:
            diagnostics.append(
                f"HCCL device={profile.device_id}, call={call_index}: {exc}"
            )

    calls_per_size = (
        task.warmup_iters
        + task.iters
        + (1 if task.hccl_has_check_call else 0)
    )
    expected_kernel_count = len(task.sizes) * calls_per_size
    expected_samples = len(task.sizes) * task.iters
    samples: list[Sample] = []
    kernel_windows: dict[int, tuple[Decimal, Decimal]] = {}
    anomaly_count = 0
    if len(calls) == expected_kernel_count:
        for size_index, data_size in enumerate(task.sizes):
            base = size_index * calls_per_size
            first_call = calls[base]
            last_call = calls[base + calls_per_size - 1]
            if wall_offset_us is not None:
                kernel_windows[data_size] = (
                    first_call[4].start + wall_offset_us,
                    last_call[4].end + wall_offset_us,
                )
            for measured_index in range(task.iters):
                call_index = task.warmup_iters + measured_index
                absolute_index = base + call_index
                op_info, begin, end, task_count, kernel = calls[
                    absolute_index
                ]
                if op_info.dtype != profile.dtype:
                    anomaly_count += 1
                    diagnostics.append(
                        f"HCCL device={profile.device_id}, size={data_size}, "
                        f"iteration={measured_index + 1}: hcom dtype "
                        f"{op_info.dtype} != profile dtype {profile.dtype}"
                    )
                    continue
                next_start = (
                    calls[absolute_index + 1][4].start
                    if absolute_index + 1 < len(calls)
                    else kernel.end
                )
                samples.append(
                    Sample(
                        path_type="hccl",
                        profile_path=relative_display_path(
                            profile.raw_profile_root or profile.json_path
                        ),
                        operator=profile.operator,
                        dtype=profile.dtype,
                        data_size=data_size,
                        ranks=task.ranks,
                        device_id=profile.device_id,
                        size_index=size_index,
                        call_index=call_index,
                        measured_iteration=measured_index + 1,
                        kernel_start=kernel.start,
                        first_boundary_start=begin,
                        first_condition_end=None,
                        first_communication_start=begin,
                        last_boundary_end=end,
                        kernel_or_next_start=next_start,
                        communication_task_count=task_count,
                        condition_count=0,
                        kernel_start_wall_us=(
                            kernel.start + wall_offset_us
                            if wall_offset_us is not None
                            else None
                        ),
                        hccl_communication_us=end - begin,
                    )
                )
    else:
        anomaly_count = expected_samples
        diagnostics.append(
            f"HCCL device={profile.device_id} hcom kernel count {len(calls)} "
            f"!= expected {expected_kernel_count}; all samples from this "
            "profile are skipped"
        )

    status = (
        "PASS"
        if len(calls) == expected_kernel_count
        and len(samples) == expected_samples
        and anomaly_count == 0
        else "FAIL"
    )
    audit = Audit(
        path_type="hccl",
        operator=profile.operator,
        dtype=profile.dtype,
        device_id=profile.device_id,
        profile_path=relative_display_path(
            profile.raw_profile_root or profile.json_path
        ),
        kernel_count=len(calls),
        expected_kernel_count=expected_kernel_count,
        valid_samples=len(samples),
        expected_samples=expected_samples,
        anomaly_count=anomaly_count,
        status=status,
    )
    return ProfileParseResult(
        profile_index=task.profile_index,
        profile=profile,
        samples=samples,
        kernel_windows=kernel_windows,
        audit=audit,
        retained_event_count=len(stars_events),
        complete_event_count=complete_event_count,
        load_seconds=0.0,
        phase_parse_seconds=0.0,
        elapsed_seconds=0.0,
        diagnostics=diagnostics,
    )


def parse_raw_profile_task(task: ProfileParseTask) -> ProfileParseResult:
    started = time.monotonic()
    profile_root = task.profile.raw_profile_root
    if profile_root is None:
        raise AnalysisError("raw profile task is missing raw_profile_root")
    device_dir, _device_id = raw_profile_device_dir(profile_root)
    load_started = time.monotonic()
    nodes, hccl_ops, flags = parse_raw_aicpu_records(device_dir)
    stars_events, complete_event_count, diagnostics = parse_raw_stars_events(
        device_dir
    )
    load_seconds = time.monotonic() - load_started
    try:
        wall_offset_us = raw_device_time_to_epoch_offset_us(
            profile_root, device_dir
        )
    except AnalysisError as exc:
        diagnostics.append(
            f"clock mapping unavailable; cross-rank start skew will be blank: "
            f"{exc}"
        )
        wall_offset_us = None

    phase_started = time.monotonic()
    if task.profile.path_type == "hccl":
        result = parse_raw_hccl_profile(
            task,
            nodes,
            hccl_ops,
            flags,
            stars_events,
            complete_event_count,
            diagnostics,
            wall_offset_us,
        )
    else:
        result = parse_raw_api_profile(
            task,
            nodes,
            stars_events,
            complete_event_count,
            diagnostics,
            wall_offset_us,
        )
    result.load_seconds = load_seconds
    result.phase_parse_seconds = time.monotonic() - phase_started
    result.elapsed_seconds = time.monotonic() - started
    return result


def parse_profile_task(task: ProfileParseTask) -> ProfileParseResult:
    if task.profile.raw_profile_root is not None:
        return parse_raw_profile_task(task)
    started = time.monotonic()
    load_started = time.monotonic()
    trace = load_trace(task.profile.json_path)
    load_seconds = time.monotonic() - load_started
    phase_started = time.monotonic()
    samples, kernel_windows, audit = parse_profile(
        task.profile,
        trace,
        task.profile.operator,
        task.profile.dtype,
        task.sizes,
        task.warmup_iters,
        task.iters,
        task.ranks,
        task.hccl_has_check_call,
    )
    phase_parse_seconds = time.monotonic() - phase_started
    return ProfileParseResult(
        profile_index=task.profile_index,
        profile=task.profile,
        samples=samples,
        kernel_windows=kernel_windows,
        audit=audit,
        retained_event_count=len(trace.events),
        complete_event_count=trace.complete_event_count,
        load_seconds=load_seconds,
        phase_parse_seconds=phase_parse_seconds,
        elapsed_seconds=time.monotonic() - started,
    )


def parse_profile_task_safe(task: ProfileParseTask) -> ProfileParseResult:
    try:
        return parse_profile_task(task)
    except Exception as exc:
        profile = task.profile
        calls_per_size = (
            task.warmup_iters
            + task.iters
            + (1 if task.hccl_has_check_call else 0)
            if profile.path_type == "hccl"
            else task.warmup_iters + task.iters
        )
        expected_kernel_count = len(task.sizes) * calls_per_size
        expected_samples = len(task.sizes) * task.iters
        display_path = relative_display_path(
            profile.raw_profile_root or profile.json_path
        )
        return ProfileParseResult(
            profile_index=task.profile_index,
            profile=profile,
            samples=[],
            kernel_windows={},
            audit=Audit(
                path_type=profile.path_type,
                operator=profile.operator,
                dtype=profile.dtype,
                device_id=profile.device_id,
                profile_path=display_path,
                kernel_count=0,
                expected_kernel_count=expected_kernel_count,
                valid_samples=0,
                expected_samples=expected_samples,
                anomaly_count=expected_samples,
                status="FAIL",
            ),
            retained_event_count=0,
            complete_event_count=0,
            load_seconds=0.0,
            phase_parse_seconds=0.0,
            elapsed_seconds=0.0,
            diagnostics=[
                f"{profile.path_type} {profile.operator}/"
                f"{profile.dtype or '<blank>'} device={profile.device_id} "
                f"profile parse failed: {type(exc).__name__}: {exc}"
            ],
        )


def sample_raw_row(sample: Sample) -> list[Any]:
    return [
        sample.path_type,
        sample.profile_path,
        sample.operator,
        sample.dtype,
        sample.data_size,
        sample.ranks,
        sample.device_id,
        sample.size_index,
        sample.call_index,
        sample.measured_iteration,
        timestamp_text(sample.kernel_start),
        timestamp_text(sample.first_boundary_start),
        timestamp_text(sample.first_condition_end),
        timestamp_text(sample.first_communication_start),
        timestamp_text(sample.last_boundary_end),
        timestamp_text(sample.kernel_or_next_start),
        sample.communication_task_count,
        sample.condition_count,
        numeric_time(sample.hccl_communication_us),
        numeric_time(sample.api_head_us),
        numeric_time(sample.api_expand_us),
        numeric_time(sample.api_communication_us),
        numeric_time(sample.api_tail_us),
        numeric_time(sample.api_kernel_us),
        numeric_time(sample.hccl_loopgroup_us),
        numeric_time(sample.api_loopgroup_us),
    ]


def algorithm_warning(profile: ProfileFile, message: str) -> None:
    process_id = profile_process_id(profile.json_path)
    log_message(
        "WARNING",
        f"{profile.path_type} algorithm metadata "
        f"operator={profile.operator}, dtype={profile.dtype}, "
        f"device={profile.device_id}, "
        f"pid={process_id if process_id is not None else 'unknown'}: "
        f"{message}",
    )


def infer_api_profile_algorithms(
    profile: ProfileFile,
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    algorithm_logs: AlgorithmLogCatalog,
    launch_mode: str = API_LAUNCH_MODE_ACLNN,
) -> dict[int, str | None]:
    empty = {data_size: None for data_size in sizes}
    process_id = profile_process_id(profile.json_path)
    if process_id is None:
        algorithm_warning(profile, "cannot identify the process PID")
        return empty

    records = [
        record
        for record in algorithm_records_for_process(
            algorithm_logs,
            profile.execution_scope,
            profile.node_key,
            process_id,
        )
        if record.operator == profile.operator
        and record.rank == profile.device_id
    ]
    if not records:
        algorithm_warning(profile, "no matching [MC2_ALG_INFO] record")
        return empty

    mismatched_dtypes = {
        record.src_dtype
        for record in records
        if record.src_dtype != profile.dtype
    }
    if mismatched_dtypes:
        algorithm_warning(
            profile,
            f"log source data types {sorted(mismatched_dtypes)} do not "
            f"match profile dtype {profile.dtype}",
        )
        return empty

    calls_per_size = 1 if launch_mode == API_LAUNCH_MODE_MC2_AICPU_DIRECT else warmup_iters + iters
    expected = len(sizes) * calls_per_size
    if len(records) != expected:
        # -s device：对齐轮（同算子 tiny case，repeatable executor 每 run 仅
        # 一次 GetWorkspaceSize）会额外产生一条 [MC2_ALG_INFO] 资源记录，位置
        # 在 case 1 的 warmup 记录之后（下标 warmup_iters）。确认 device 模式
        # 且数量恰为 expected+1 时剔除该记录后重试。
        if (
            resolved_sync_mode(profile) == "device"
            and calls_per_size == warmup_iters + iters
            and len(records) == expected + 1
            and 0 <= warmup_iters < len(records)
        ):
            trimmed = (
                list(records[:warmup_iters])
                + list(records[warmup_iters + 1 :])
            )
            records = trimmed
            log_message(
                "INFO",
                f"api device {profile.device_id}: dropped one align-op "
                f"[MC2_ALG_INFO] record at index {warmup_iters}",
            )
        if len(records) != expected:
            algorithm_warning(
                profile,
                f"[MC2_ALG_INFO] count {len(records)} != expected {expected}",
            )
            return empty

    result: dict[int, str | None] = {}
    for size_index, data_size in enumerate(sizes):
        begin = size_index * calls_per_size
        chunk = records[begin : begin + calls_per_size]
        if len(chunk) != calls_per_size:
            algorithm_warning(
                profile,
                f"data size {data_size} has {len(chunk)} "
                f"[MC2_ALG_INFO] records, expected {calls_per_size}",
            )
            result[data_size] = None
            continue

        groups = {record.group for record in chunk}
        algorithms = {record.algorithm for record in chunk}
        if len(groups) != 1 or len(algorithms) != 1:
            algorithm_warning(
                profile,
                f"data size {data_size} has communication groups "
                f"{sorted(groups)} and algorithms {sorted(algorithms)}",
            )
            result[data_size] = None
        else:
            result[data_size] = next(iter(algorithms))
    return result


def infer_profile_algorithms(
    profile: ProfileFile,
    kernel_windows: Mapping[int, tuple[Decimal, Decimal]],
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    algorithm_logs: AlgorithmLogCatalog,
    launch_mode: str = API_LAUNCH_MODE_ACLNN,
) -> dict[int, str | None]:
    if profile.path_type == "api":
        return infer_api_profile_algorithms(
            profile,
            sizes,
            warmup_iters,
            iters,
            algorithm_logs,
            launch_mode,
        )
    return {data_size: None for data_size in sizes}


def resolve_summary_algorithms(
    observations: Mapping[tuple[Any, ...], Mapping[int, str | None]],
    ranks: int,
) -> dict[tuple[Any, ...], str]:
    resolved: dict[tuple[Any, ...], str] = {}
    for key, by_device in observations.items():
        operator, dtype, path_type, data_size, _ = key
        algorithms = {
            algorithm
            for algorithm in by_device.values()
            if algorithm is not None
        }
        all_devices_present = (
            len(by_device) == ranks
            and all(algorithm is not None for algorithm in by_device.values())
        )
        if all_devices_present and len(algorithms) == 1:
            resolved[key] = next(iter(algorithms))
            continue
        log_message(
            "WARNING",
            f"{path_type} algorithm summary "
            f"operator={operator}, dtype={dtype}, data_size={data_size}: "
            f"rank values={dict(sorted(by_device.items()))}; "
            "summary cell is left blank",
        )
    return resolved


def add_sample_to_aggregates(
    sample: Sample,
    summary_aggregates: dict[tuple[Any, ...], MetricAccumulator],
    device_aggregates: dict[tuple[Any, ...], MetricAccumulator],
) -> None:
    summary_key = (
        sample.operator,
        sample.dtype,
        sample.path_type,
        sample.data_size,
        sample.ranks,
    )
    device_key = (
        sample.path_type,
        sample.operator,
        sample.dtype,
        sample.data_size,
        sample.ranks,
        sample.device_id,
    )
    summary_aggregates.setdefault(summary_key, MetricAccumulator()).add(sample)
    device_aggregates.setdefault(device_key, MetricAccumulator()).add(sample)


def collect_bench_inlier_statistics(root: Path) -> list[dict[str, Any]]:
    """Prefer per-case logs so their aggregate prof_api copies are not counted twice."""
    def collect(paths):
        records = []
        for path in paths:
            if benchmark_case_status(path, root) not in {None, "PASS"}:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as exc:
                log_message("WARNING", f"cannot read bench statistics from {path}: {exc}")
                continue
            for number, line in enumerate(lines, 1):
                if not line.startswith("[INLIER_STATISTICS] "):
                    continue
                try:
                    record = json.loads(line.partition(" ")[2])
                    if not isinstance(record, dict) or record.get("policy") != inlier_statistics.POLICY:
                        raise ValueError("unknown bench statistics policy")
                    # Reject NaN/Infinity before copying evidence into the audit.
                    json.dumps(record, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    log_message("WARNING", f"invalid bench statistics at {path}:{number}: {exc}")
                    continue
                records.append(dict(record, source_file=str(path), source_line=number))
        return records

    records = collect(sorted(root.rglob("stdout.log")))
    return records if records else collect(sorted(root.rglob("prof_api.txt")))


def write_inlier_statistics(output: Path, root: Path, groups) -> None:
    summaries = []
    for key, group in sorted(groups.items()):
        operator, dtype, path_type, data_size, ranks = key
        if path_type != "api":
            continue
        summaries.append(dict(
            operator=operator, dtype=dtype, requested_bytes=data_size, ranks=ranks,
            sample_scope="rank_x_iteration", metrics={
                name: group.inlier_summary(name) for name in INLIER_SUMMARY_FIELDS
            }))
    audit = dict(
        policy=inlier_statistics.POLICY,
        profiling=summaries,
        bench=collect_bench_inlier_statistics(root),
        hccl_reference="external bench mean retained; no per-iteration bench samples available",
    )
    (output / "inlier_statistics.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_device_rows(
    groups: Mapping[tuple[Any, ...], MetricAccumulator],
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for key in sorted(
        groups,
        key=lambda item: (
            SUPPORTED_OPERATORS.index(item[1]),
            item[2],
            0 if item[0] == "hccl" else 1,
            item[3],
            item[5],
        ),
    ):
        group = groups[key]
        rows.append(
            [
                *key,
                group.sample_count,
                group.mean("hccl_communication_us"),
                group.mean("api_head_us"),
                group.mean("api_expand_us"),
                group.mean("api_communication_us"),
                group.mean("api_tail_us"),
                group.mean("api_kernel_us"),
                group.mean("hccl_loopgroup_us"),
                group.mean("api_loopgroup_us"),
            ]
        )
    return rows


def collect_hccl_print_results(
    root: Path,
    operator_order: Sequence[str] | None,
) -> HcclPrintCatalog:
    paths = [
        path
        for path in sorted(root.rglob("prof_hccl.txt"))
        if benchmark_case_status(path, root) in {None, "PASS"}
    ]
    for stdout_path in sorted(root.rglob("stdout.log")):
        if benchmark_case_status(stdout_path, root) not in {None, "PASS"}:
            continue
        try:
            prefix = stdout_path.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            continue
        if "aveg_time(us)" in prefix and "HCCL" in prefix:
            paths.append(stdout_path)
    paths = sorted(set(paths))
    if not paths:
        return HcclPrintCatalog()
    if not operator_order:
        log_message(
            "ERROR",
            "found HCCL printed results but --ops was not supplied; HCCL "
            "printed "
            "time/bandwidth cannot be mapped to operators and will be left "
            "blank",
        )
        return HcclPrintCatalog()
    catalog: dict[tuple[str, str, int], tuple[float, float]] = {}
    check_call_by_group: dict[tuple[str, str], bool] = {}
    conflicted_check_groups: set[tuple[str, str]] = set()
    conflicted: set[tuple[str, str, int]] = set()
    for path in paths:
        try:
            lines = path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError as exc:
            log_message("ERROR", f"failed to read HCCL print file {path}: {exc}")
            continue
        current_dtype: str | None = None
        current_operator: str | None = None
        current_table: list[tuple[int, float, float, str]] | None = None
        tables_by_dtype: dict[
            str,
            list[tuple[str | None, list[tuple[int, float, float, str]]]],
        ] = defaultdict(list)
        for line_number, line in enumerate(lines, 1):
            section_match = HCCL_PRINT_SECTION_RE.match(line)
            if section_match is not None:
                current_dtype = normalize_dtype(section_match.group("dtype"))
                if current_dtype is None:
                    log_message(
                        "ERROR",
                        f"unsupported dtype heading at {path}:{line_number}: "
                        f"{line.strip()}",
                    )
                current_operator = None
                current_table = None
                continue
            operator_match = HCCL_PRINT_OPERATOR_RE.match(line)
            if operator_match is not None:
                current_operator = canonical_operator(
                    operator_match.group("operator")
                )
                current_table = None
                continue
            if "data_size(Bytes)" in line and "aveg_time(us)" in line:
                if current_dtype is None:
                    log_message(
                        "ERROR",
                        f"HCCL result table at {path}:{line_number} appears "
                        "before an HCCL dtype section",
                    )
                    current_table = None
                    continue
                current_table = []
                tables_by_dtype[current_dtype].append(
                    (current_operator, current_table)
                )
                continue
            result_match = HCCL_PRINT_RESULT_RE.match(line)
            if result_match is None or current_table is None:
                continue
            result_status = result_match.group("result").lower()
            if result_status not in {"success", "null"}:
                log_message(
                    "ERROR",
                    f"HCCL result at {path}:{line_number} is not success: "
                    f"{line.strip()}",
                )
                continue
            current_table.append(
                (
                    int(result_match.group("size")),
                    float(result_match.group("time")),
                    float(result_match.group("bandwidth")),
                    result_status,
                )
            )
        for dtype, tables in tables_by_dtype.items():
            has_operator_headings = any(
                operator is not None for operator, _ in tables
            )
            if not has_operator_headings and len(tables) != len(operator_order):
                log_message(
                    "ERROR",
                    f"{path} HCCL {dtype} contains {len(tables)} result "
                    f"tables, expected {len(operator_order)} from --ops="
                    f"{','.join(operator_order)}; available tables will still "
                    "be mapped by position",
                )
            for table_index, (heading_operator, rows) in enumerate(tables):
                if has_operator_headings:
                    if heading_operator is None:
                        log_message(
                            "ERROR",
                            f"{path} HCCL {dtype} table {table_index + 1} has "
                            "no operator heading and is skipped because other "
                            "tables use explicit headings",
                        )
                        continue
                    if heading_operator not in operator_order:
                        log_message(
                            "ERROR",
                            f"{path} HCCL {dtype} table {table_index + 1} is "
                            f"headed by {heading_operator}, which is absent "
                            "from --ops; the table is skipped",
                        )
                        continue
                    operator = heading_operator
                else:
                    if table_index >= len(operator_order):
                        break
                    operator = operator_order[table_index]
                if not rows:
                    log_message(
                        "ERROR",
                        f"{path} HCCL {dtype} table {table_index + 1} "
                        f"({operator}) has no successful result rows",
                    )
                    continue
                result_statuses = {row[3] for row in rows}
                group_key = (operator, dtype)
                if len(result_statuses) == 1:
                    has_check_call = result_statuses == {"success"}
                    previous_check = check_call_by_group.get(group_key)
                    if (
                        group_key not in conflicted_check_groups
                        and previous_check is not None
                        and previous_check != has_check_call
                    ):
                        log_message(
                            "ERROR",
                            f"conflicting HCCL check-result policies for "
                            f"{group_key}: checked={previous_check} versus "
                            f"checked={has_check_call} from {path}; the "
                            "conservative extra-check-call policy is used",
                        )
                        check_call_by_group.pop(group_key, None)
                        conflicted_check_groups.add(group_key)
                    elif group_key not in conflicted_check_groups:
                        check_call_by_group[group_key] = has_check_call
                    if not has_check_call:
                        log_message(
                            "WARNING",
                            f"{path} HCCL {operator}/{dtype} reports "
                            "check_result=NULL; timing values are retained "
                            "and no extra per-size validation call is "
                            "expected in Profiling",
                        )
                else:
                    log_message(
                        "ERROR",
                        f"{path} HCCL {operator}/{dtype} mixes check_result "
                        f"values {sorted(result_statuses)}; the conservative "
                        "extra-check-call policy is used",
                    )
                    check_call_by_group.pop(group_key, None)
                    conflicted_check_groups.add(group_key)
                for data_size, mean_time, bandwidth, _result_status in rows:
                    key = (operator, dtype, data_size)
                    value = (mean_time, bandwidth)
                    if key in conflicted:
                        continue
                    previous = catalog.get(key)
                    if previous is not None and previous != value:
                        log_message(
                            "ERROR",
                            f"conflicting HCCL print values for {key}: "
                            f"{previous} versus {value} from {path}; the "
                            "corresponding summary cells are left blank",
                        )
                        catalog.pop(key, None)
                        conflicted.add(key)
                        continue
                    catalog[key] = value
        print_progress(
            f"parsed HCCL print results from {path}: "
            f"entries={sum(len(rows) for tables in tables_by_dtype.values() for _, rows in tables)}"
        )
    return HcclPrintCatalog(
        values=catalog,
        check_call_by_group=check_call_by_group,
    )


def parse_hccl_print_results(
    root: Path,
    operator_order: Sequence[str] | None,
) -> dict[tuple[str, str, int], tuple[float, float]]:
    return collect_hccl_print_results(root, operator_order).values


def build_start_skews(
    observations: Mapping[
        tuple[str, str, str, str, int, int],
        Mapping[int, Mapping[str, Mapping[int, Decimal]]],
    ],
    ranks: int,
    iters: int,
) -> dict[tuple[str, str, str, int, int], StartSkewSummary]:
    """Build single-node skew or multi-node local skew and clock residuals.

    Multi-node Device timestamps are first mapped to each Host wall clock.
    A fixed Host clock offset must not be interpreted as launch skew, so the
    signed median offset for each node is learned across the complete logical
    MPI command (execution scope, path, operator and dtype).  Each iteration
    then reports both the worst within-node rank spread and the residual spread
    among node median starts after subtracting those fixed offsets.
    """

    def percentile_and_max(values: Sequence[Decimal]) -> tuple[float, float]:
        ordered = sorted(values)
        percentile_index = max(
            0, math.ceil(0.95 * len(ordered)) - 1
        )
        return (
            float(quantize_time(ordered[percentile_index])),
            float(quantize_time(ordered[-1])),
        )

    command_groups: dict[
        tuple[str, str, str, str, int],
        list[
            tuple[
                tuple[str, str, str, str, int, int],
                Mapping[int, Mapping[str, Mapping[int, Decimal]]],
            ]
        ],
    ] = defaultdict(list)
    for key, by_iteration in observations.items():
        execution_scope, operator, dtype, path_type, _data_size, key_ranks = key
        command_groups[
            (execution_scope, operator, dtype, path_type, key_ranks)
        ].append((key, by_iteration))

    result: dict[
        tuple[str, str, str, int, int], StartSkewSummary
    ] = {}
    conflicted: set[tuple[str, str, str, int, int]] = set()
    expected_all_ranks = list(range(ranks))

    for command_key, groups in command_groups.items():
        execution_scope, operator, dtype, path_type, command_ranks = command_key
        if command_ranks != ranks:
            log_message(
                "ERROR",
                f"cannot calculate {path_type} start skew for "
                f"{operator}/{dtype}: command ranks={command_ranks}, "
                f"expected={ranks}",
            )
            continue

        rank_nodes: dict[int, str] = {}
        membership_error = ""
        for _key, by_iteration in groups:
            for by_node in by_iteration.values():
                for node_key, by_rank in by_node.items():
                    for rank in by_rank:
                        previous = rank_nodes.get(rank)
                        if previous is not None and previous != node_key:
                            membership_error = (
                                f"rank {rank} maps to both {previous} and "
                                f"{node_key}"
                            )
                            break
                        rank_nodes[rank] = node_key
                    if membership_error:
                        break
                if membership_error:
                    break
            if membership_error:
                break
        if not membership_error and sorted(rank_nodes) != expected_all_ranks:
            membership_error = f"ranks={sorted(rank_nodes)}"
        if membership_error:
            log_message(
                "ERROR",
                f"cannot establish node membership for {path_type} "
                f"{operator}/{dtype} scope={execution_scope}: "
                f"{membership_error}",
            )
            continue

        node_ranks: dict[str, list[int]] = defaultdict(list)
        for rank, node_key in rank_nodes.items():
            node_ranks[node_key].append(rank)
        for node_key in node_ranks:
            node_ranks[node_key].sort()
        node_keys = sorted(node_ranks)
        reference_node = node_keys[0]

        complete_iterations: dict[
            tuple[str, str, str, str, int, int],
            list[tuple[int, dict[str, Decimal], dict[str, Decimal]]],
        ] = defaultdict(list)
        command_invalid = False
        for key, by_iteration in groups:
            data_size = key[4]
            missing: list[str] = []
            for iteration in range(1, iters + 1):
                by_node = by_iteration.get(iteration, {})
                flattened = sorted(
                    rank for by_rank in by_node.values() for rank in by_rank
                )
                node_membership = {
                    node_key: sorted(by_node.get(node_key, {}))
                    for node_key in node_keys
                }
                if (
                    flattened != expected_all_ranks
                    or set(by_node) != set(node_keys)
                    or any(
                        node_membership[node_key] != node_ranks[node_key]
                        for node_key in node_keys
                    )
                ):
                    missing.append(
                        f"iteration {iteration}: ranks={flattened}, "
                        f"nodes={node_membership}"
                    )
                    continue
                node_medians: dict[str, Decimal] = {}
                node_skews: dict[str, Decimal] = {}
                for node_key in node_keys:
                    starts = list(by_node[node_key].values())
                    node_medians[node_key] = statistics.median(starts)
                    node_skews[node_key] = max(starts) - min(starts)
                complete_iterations[key].append(
                    (iteration, node_medians, node_skews)
                )
            if missing or len(complete_iterations[key]) != iters:
                log_message(
                    "ERROR",
                    f"cannot calculate {path_type} start skew for "
                    f"{operator}/{dtype}/{data_size} scope={execution_scope}: "
                    + "; ".join(missing[:5]),
                )
                command_invalid = True
        if command_invalid:
            continue

        node_offset_samples: dict[str, list[Decimal]] = defaultdict(list)
        for entries in complete_iterations.values():
            for _iteration, node_medians, _node_skews in entries:
                reference_start = node_medians[reference_node]
                for node_key in node_keys:
                    node_offset_samples[node_key].append(
                        node_medians[node_key] - reference_start
                    )
        node_offsets = {
            node_key: statistics.median(node_offset_samples[node_key])
            for node_key in node_keys
        }
        if len(node_keys) > 1:
            log_message(
                "INFO",
                f"multi-node start baseline for {path_type} "
                f"{operator}/{dtype} scope={execution_scope}, "
                f"reference={reference_node}: "
                + ", ".join(
                    f"{node_key}={quantize_time(node_offsets[node_key])}us"
                    for node_key in node_keys
                ),
            )

        for key, entries in complete_iterations.items():
            _scope, key_operator, key_dtype, key_path, data_size, key_ranks = key
            node_local_skews: list[Decimal] = []
            cross_node_residuals: list[Decimal] = []
            for _iteration, node_medians, node_skews in entries:
                node_local_skews.append(max(node_skews.values()))
                if len(node_keys) > 1:
                    corrected_starts = [
                        node_medians[node_key] - node_offsets[node_key]
                        for node_key in node_keys
                    ]
                    cross_node_residuals.append(
                        max(corrected_starts) - min(corrected_starts)
                    )
            node_local_p95, node_local_max = percentile_and_max(
                node_local_skews
            )
            cross_p95: float | None = None
            cross_max: float | None = None
            if cross_node_residuals:
                cross_p95, cross_max = percentile_and_max(
                    cross_node_residuals
                )
            summary_key = (
                key_operator,
                key_dtype,
                key_path,
                data_size,
                key_ranks,
            )
            summary = StartSkewSummary(
                node_local_p95_us=node_local_p95,
                node_local_max_us=node_local_max,
                cross_node_residual_p95_us=cross_p95,
                cross_node_residual_max_us=cross_max,
            )
            previous = result.get(summary_key)
            if previous is not None and previous != summary:
                log_message(
                    "ERROR",
                    f"conflicting start-skew summaries for {summary_key}: "
                    f"{previous} versus {summary}",
                )
                result.pop(summary_key, None)
                conflicted.add(summary_key)
            elif summary_key not in conflicted:
                result[summary_key] = summary
    return result


def build_summary_rows(
    aggregates: Mapping[tuple[Any, ...], MetricAccumulator],
    algorithms: Mapping[tuple[Any, ...], str],
    hccl_print_results: Mapping[
        tuple[str, str, int], tuple[float, float]
    ],
    start_skews: Mapping[
        tuple[str, str, str, int, int], StartSkewSummary
    ],
    sizes: Sequence[int],
    operator: str,
    dtype: str,
    ranks: int,
    iters: int,
    multi_node: bool,
) -> list[list[Any]]:
    expected = ranks * iters
    rows: list[list[Any]] = []
    missing_hccl_print_sizes: list[int] = []
    for data_size in sizes:
        hccl_group = aggregates.get(
            (operator, dtype, "hccl", data_size, ranks)
        )
        api_group = aggregates.get(
            (operator, dtype, "api", data_size, ranks)
        )
        api_valid = api_group is not None and api_group.sample_count == expected
        hccl_print = hccl_print_results.get((operator, dtype, data_size))
        if (
            hccl_group is not None
            and hccl_print is None
            and hccl_print_results
        ):
            missing_hccl_print_sizes.append(data_size)
        hccl_communication = hccl_print[0] if hccl_print is not None else None
        hccl_bandwidth = hccl_print[1] if hccl_print is not None else None
        hccl_start_skew = start_skews.get(
            (operator, dtype, "hccl", data_size, ranks)
        )
        api_start_skew = start_skews.get(
            (operator, dtype, "api", data_size, ranks)
        )
        api_head = api_group.mean("api_head_us") if api_valid else None
        api_expand = api_group.mean("api_expand_us") if api_valid else None
        api_communication = (
            api_group.inlier_mean("api_communication_us") if api_valid else None
        )
        api_tail = api_group.mean("api_tail_us") if api_valid else None
        api_kernel = api_group.mean("api_kernel_us") if api_valid else None
        row = [
            operator,
            dtype,
            data_size,
            ranks,
            hccl_communication,
            hccl_bandwidth,
            hccl_start_skew.node_local_p95_us
            if hccl_start_skew is not None
            else None,
            hccl_start_skew.node_local_max_us
            if hccl_start_skew is not None
            else None,
        ]
        if multi_node:
            row.extend(
                [
                    hccl_start_skew.cross_node_residual_p95_us
                    if hccl_start_skew is not None
                    else None,
                    hccl_start_skew.cross_node_residual_max_us
                    if hccl_start_skew is not None
                    else None,
                ]
            )
        row.extend(
            [
                api_head,
                api_expand,
                api_communication,
                data_size / api_communication * 1e-3
                if api_communication
                else None,
                api_tail,
                api_kernel,
                api_start_skew.node_local_p95_us
                if api_start_skew is not None
                else None,
                api_start_skew.node_local_max_us
                if api_start_skew is not None
                else None,
            ]
        )
        if multi_node:
            row.extend(
                [
                    api_start_skew.cross_node_residual_p95_us
                    if api_start_skew is not None
                    else None,
                    api_start_skew.cross_node_residual_max_us
                    if api_start_skew is not None
                    else None,
                ]
            )
        row.append(
            algorithms.get((operator, dtype, "api", data_size, ranks))
        )
        rows.append(row)
    if missing_hccl_print_sizes:
        log_message(
            "ERROR",
            f"missing HCCL printed results for {operator}/{dtype} at "
            f"{len(missing_hccl_print_sizes)} data sizes "
            f"{missing_hccl_print_sizes}; corresponding communication time "
            "and bandwidth cells are left blank",
        )
    return rows


def write_csv_file(
    path: Path,
    headers: Sequence[str],
    rows: Iterable[Sequence[Any]],
) -> None:
    validate_existing_csv_header(path, headers)
    exists = path.exists()
    mode = "a" if exists else "w"
    encoding = "utf-8" if exists else "utf-8-sig"
    with path.open(mode, encoding=encoding, newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(headers)
        writer.writerows(rows)


def validate_existing_csv_header(
    path: Path, headers: Sequence[str]
) -> None:
    if not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            existing_header = next(csv.reader(handle), None)
    except (OSError, csv.Error) as exc:
        raise AnalysisError(
            f"failed to validate existing CSV {path}: {exc}"
        ) from exc
    if existing_header != list(headers):
        raise AnalysisError(
            f"existing CSV header mismatch for {path}: "
            f"found {existing_header}, expected {list(headers)}"
        )


def append_csv_part(
    destination: Path,
    part: Path,
    headers: Sequence[str],
) -> None:
    validate_existing_csv_header(destination, headers)
    if not destination.exists():
        part.replace(destination)
        return
    try:
        with part.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            part_header = next(reader, None)
            if part_header != list(headers):
                raise AnalysisError(
                    f"temporary CSV header mismatch for {part}: "
                    f"found {part_header}, expected {list(headers)}"
                )
            with destination.open(
                "a", encoding="utf-8", newline=""
            ) as target:
                csv.writer(target).writerows(reader)
    except (OSError, csv.Error) as exc:
        raise AnalysisError(
            f"failed to append {part} to {destination}: {exc}"
        ) from exc
    part.unlink()


def audit_csv_row(audit: Audit) -> list[Any]:
    return [
        audit.path_type,
        audit.operator,
        audit.dtype,
        audit.device_id,
        audit.profile_path,
        audit.kernel_count,
        audit.expected_kernel_count,
        audit.valid_samples,
        audit.expected_samples,
        audit.anomaly_count,
        audit.status,
    ]


def default_output_path(
    root: Path, operators: str | Iterable[str]
) -> Path:
    operator_set = {operators} if isinstance(operators, str) else set(operators)
    if len(operator_set) == 1:
        operator_label = next(iter(operator_set)).lower()
    else:
        operator_label = "multi_op"
    return root.parent / f"{root.name}_{operator_label}_timing_csv"


def iter_profile_parse_results(
    tasks: Sequence[ProfileParseTask], jobs: int
) -> Iterable[ProfileParseResult]:
    worker_count = min(jobs, len(tasks))
    if worker_count <= 1:
        for task in tasks:
            yield parse_profile_task_safe(task)
        return

    yielded_result = False
    try:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            for result in executor.map(
                parse_profile_task_safe, tasks, chunksize=1
            ):
                yielded_result = True
                yield result
    except AnalysisError:
        raise
    except PermissionError as exc:
        if yielded_result:
            raise AnalysisError(
                f"parallel profiling parse failed after producing results: "
                f"{exc}"
            ) from exc
        log_message(
            "WARNING",
            f"parallel workers are unavailable ({exc}); falling back to "
            "sequential parsing for this run",
        )
        for task in tasks:
            yield parse_profile_task_safe(task)
    except Exception as exc:
        raise AnalysisError(f"parallel profiling parse failed: {exc}") from exc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Parse single-node or rank-manifested multi-node "
            "HCCL/hccl_api_test AICPU profiling with "
            "Level-0-compatible boundaries and generate phase-timing CSV "
            "files with optional API algorithm metadata from co-located logs."
        )
    )
    parser.add_argument(
        "profiling_dir",
        type=Path,
        help=(
            "root recursively containing complete raw PROF_* directories, "
            "optional logs/run/plog/plog-*.log and optional prof_hccl.txt"
        ),
    )
    parser.add_argument(
        "--additional-root",
        type=Path,
        action="append",
        default=[],
        help=(
            "additional local root containing other nodes from the same "
            "multi-node run; repeat for multiple roots. Relative case paths "
            "must match the primary profiling_dir"
        ),
    )
    parser.add_argument(
        "-p",
        "--npus",
        type=int,
        required=True,
        help=(
            "number of NPUs/ranks; each operator/dtype/HCCL-or-API group "
            "must contain this many profiles"
        ),
    )
    parser.add_argument(
        "-b",
        "--minbytes",
        type=parse_size,
        required=True,
        help="minimum data size in bytes; K/M/G suffixes are accepted",
    )
    parser.add_argument(
        "-e",
        "--maxbytes",
        type=parse_size,
        required=True,
        help="maximum data size in bytes; K/M/G suffixes are accepted",
    )
    parser.add_argument(
        "-f",
        "--stepfactor",
        type=float32_value,
        required=True,
        help="multiplicative data-size factor, must be greater than 1",
    )
    parser.add_argument(
        "-d",
        "--datatype",
        choices=sorted(SUPPORTED_DTYPES),
        help=(
            "data type for single-dtype input; required for API profiles "
            "when matching [MC2_ALG_INFO] source data types are unavailable"
        ),
    )
    parser.add_argument(
        "-w",
        "--warmup-iters",
        type=int,
        default=DEFAULT_WARMUP_ITERS,
        help=f"warmup iterations per size (default: {DEFAULT_WARMUP_ITERS})",
    )
    parser.add_argument(
        "-n",
        "--iters",
        type=int,
        default=DEFAULT_ITERS,
        help=f"measured iterations per size (default: {DEFAULT_ITERS})",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=(
            "number of profiling directories parsed in parallel "
            f"(default: {DEFAULT_JOBS})"
        ),
    )
    parser.add_argument(
        "--ops",
        type=parse_operator_order,
        help=(
            "comma-separated HCCL operators to parse; explicit operator "
            "headings in prof_hccl.txt take precedence, while this order is "
            "used for legacy logs without headings, for example "
            "allgather,reducescatter,allreduce,alltoall,alltoallv; names are "
            "case-insensitive and subsets are supported"
        ),
    )
    parser.add_argument(
        "--api-launch-mode",
        choices=API_LAUNCH_MODES,
        default=API_LAUNCH_MODE_ACLNN,
        help=(
            "how the API profiles were produced: 'aclnn' for the custom "
            "operator path, where every call logs one [MC2_ALG_INFO] record, "
            "or 'mc2_aicpu_direct' for the Mc2AcquireCcResCtx/Mc2CcKernelLaunch "
            "path, where each data size logs exactly one record "
            f"(default: {API_LAUNCH_MODE_ACLNN})"
        ),
    )
    parser.add_argument(
        "--sync",
        choices=("device", "mpi", "auto"),
        default="auto",
        help=(
            "measured-loop rank sync mode of the collected API run: device "
            "adds one align-op kernel per iteration and one build-time "
            "[MC2_ALG_INFO] record per run, both of which are paired away "
            "during parsing. Explicit device/mpi applies globally; auto "
            "(default) reads the benchmark case_status.txt marker per case. "
            "HCCL baseline profiles are unaffected either way"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output directory for summary.csv, raw_samples.csv, "
            "device_summary.csv, parse_audit.csv and analysis.log"
        ),
    )
    args = parser.parse_args(argv)
    if args.npus <= 0:
        parser.error("-p/--npus must be greater than zero")
    if args.warmup_iters < 0:
        parser.error("-w/--warmup-iters must be non-negative")
    if args.iters <= 0:
        parser.error("-n/--iters must be greater than zero")
    if args.jobs <= 0:
        parser.error("-j/--jobs must be greater than zero")
    return args


def run_analysis(args: argparse.Namespace) -> tuple[Path, list[Audit]]:
    primary_root = args.profiling_dir.resolve()
    input_roots = validate_input_roots(primary_root, args.additional_root)
    merged_view: tempfile.TemporaryDirectory[str] | None = None
    root = primary_root

    output_path: Path | None = None
    if args.output is not None:
        output_path = args.output.resolve()
        if output_path.exists() and not output_path.is_dir():
            raise AnalysisError(f"--output must be a directory: {output_path}")
        output_path.mkdir(parents=True, exist_ok=True)
        open_run_log(output_path)

    if len(input_roots) > 1:
        merged_view = tempfile.TemporaryDirectory(
            prefix="hccl_api_prof_multiroot_"
        )
        root = Path(merged_view.name)
        diagnostics = build_multi_root_view(
            input_roots,
            root,
            args.npus,
            args.minbytes,
            args.maxbytes,
            args.stepfactor,
        )
        print_progress(
            f"created no-copy logical input view from {len(input_roots)} roots"
        )
        for diagnostic in diagnostics:
            log_message("WARNING", diagnostic)

    algorithm_logs = discover_algorithm_logs(root)
    all_profiles, group_keys = discover_raw_profiles(
        root,
        args.npus,
        args.datatype,
        algorithm_logs,
    )
    parse_source = "raw aicpu.data/stars_soc.data"
    if not all_profiles:
        all_profiles, group_keys = discover_profiles(
            root,
            args.npus,
            args.datatype,
            args.jobs,
            algorithm_logs,
        )
        parse_source = "exported profiling JSON"
    if not all_profiles or not group_keys:
        raise AnalysisError(
            f"no usable raw or exported profiling data found under {root}"
        )

    try:
        api_modes = {measurement.profile_mode(profile.raw_profile_root or profile.json_path)
                     for profile in all_profiles if profile.path_type == "api"}
        if len(api_modes) > 1:
            raise ValueError("cannot mix normal and comm_only API profiles")
        api_mode = next(iter(api_modes), "normal")
    except (ValueError, OSError) as exc:
        raise AnalysisError(str(exc)) from exc
    print_progress(f"API measurement_mode={api_mode}")

    node_keys = {profile.node_key for profile in all_profiles if profile.node_key}
    multi_node = len(node_keys) > 1
    summary_headers = (
        MULTI_NODE_SUMMARY_HEADERS if multi_node else SUMMARY_HEADERS
    )
    if multi_node:
        log_message(
            "WARNING",
            "multi-node profiling detected; the existing start-skew columns "
            "report the worst within-node Rank spread. Additional cross-node "
            "columns report residual node-median spread after subtracting a "
            "signed per-command median Host-clock baseline. Duration metrics "
            "do not depend on cross-node wall-clock synchronization.",
        )

    operators = {operator for operator, _, _ in group_keys}
    operator_dtypes = {
        (operator, dtype) for operator, dtype, _ in group_keys
    }
    print_progress(
        f"detected {len(group_keys)} operator/dtype/path groups: "
        + ", ".join(
            f"{operator}/{dtype or '<blank>'}/{path_type}"
            for operator, dtype, path_type in sorted(
                group_keys,
                key=lambda key: (
                    SUPPORTED_OPERATORS.index(key[0]),
                    key[1],
                    key[2],
                ),
            )
        )
    )
    sizes_by_operator = {
        operator: generate_data_sizes(
            args.minbytes,
            args.maxbytes,
            args.stepfactor,
            operator,
            args.npus,
        )
        for operator in operators
    }
    if any(not sizes for sizes in sizes_by_operator.values()):
        raise AnalysisError("no data sizes generated from the supplied range")

    if output_path is None:
        output_path = default_output_path(primary_root, operators)
        if output_path.exists() and not output_path.is_dir():
            raise AnalysisError(
                f"default output path must be a directory: {output_path}"
            )
        output_path.mkdir(parents=True, exist_ok=True)
        open_run_log(output_path)

    print_progress(
        f"analysis configuration: source={parse_source}, "
        f"npus={args.npus}, sizes={args.minbytes}..{args.maxbytes}, "
        f"factor={args.stepfactor}, warmup={args.warmup_iters}, "
        f"iters={args.iters}, jobs={args.jobs}, "
        f"ops={','.join(args.ops) if args.ops else '<not supplied>'}"
    )

    output_files = (
        ("summary.csv", summary_headers),
        ("raw_samples.csv", RAW_HEADERS),
        ("device_summary.csv", DEVICE_HEADERS),
        ("parse_audit.csv", AUDIT_HEADERS),
    )
    for filename, headers in output_files:
        validate_existing_csv_header(output_path / filename, headers)

    has_hccl_profiles = any(
        path_type == "hccl" for _, _, path_type in group_keys
    )
    hccl_print_catalog = collect_hccl_print_results(root, args.ops)
    hccl_print_results = hccl_print_catalog.values
    if has_hccl_profiles and not hccl_print_results:
        log_message(
            "ERROR",
            f"HCCL profiles were found under {primary_root}, but no complete "
            "prof_hccl.txt or per-case stdout.log results were found; HCCL "
            "communication time and bandwidth will be blank",
        )

    summary_aggregates: dict[tuple[Any, ...], MetricAccumulator] = {}
    device_aggregates: dict[tuple[Any, ...], MetricAccumulator] = {}
    algorithm_observations: dict[
        tuple[Any, ...], dict[int, str | None]
    ] = defaultdict(dict)
    start_observations_by_group: dict[
        tuple[str, str, str, str, int, int],
        dict[int, dict[str, dict[int, Decimal]]],
    ] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    audits: list[Audit] = []
    sample_count = 0
    profile_count = len(all_profiles)
    worker_count = min(args.jobs, profile_count)
    # forkserver worker 不继承父进程运行时模块状态：显式 --sync 随 profile
    # （task 的 pickle 载荷）下发——ProfileFile 为 frozen dataclass，用
    # replace 重建；auto 由 worker 按 case 标记逐 case 解析。
    explicit_sync = getattr(args, "sync", "auto")
    if explicit_sync in ("device", "mpi"):
        all_profiles = [
            dataclasses.replace(profile, sync_mode=explicit_sync)
            for profile in all_profiles
        ]
    parse_tasks = [
        ProfileParseTask(
            profile_index=index,
            profile=profile,
            sizes=entry_capture.profile_sizes(profile, sizes_by_operator[profile.operator]),
            warmup_iters=args.warmup_iters,
            iters=args.iters,
            ranks=args.npus,
            hccl_has_check_call=(
                hccl_print_catalog.check_call_by_group.get(
                    (profile.operator, profile.dtype),
                    True,
                )
                if profile.path_type == "hccl"
                else True
            ),
        )
        for index, profile in enumerate(all_profiles)
    ]
    raw_path = output_path / "raw_samples.csv"
    raw_temp_path = output_path / (
        f".raw_samples.csv.{os.getpid()}.part"
    )
    print_progress(
        f"parsing {profile_count} profiles from {parse_source} with "
        f"workers={worker_count}; streaming raw samples to {raw_path}"
    )
    if api_modes:
        try:
            measurement.ensure_output_mode(output_path, api_mode)
        except (ValueError, OSError) as exc:
            raise AnalysisError(str(exc)) from exc
    try:
        with raw_temp_path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as raw_handle:
            raw_writer = csv.writer(raw_handle)
            raw_writer.writerow(RAW_HEADERS)
            for result_index, result in enumerate(
                iter_profile_parse_results(parse_tasks, args.jobs), 1
            ):
                profile = result.profile
                write_started = time.monotonic()
                diagnostic_level = (
                    "ERROR" if result.audit.status != "PASS" else "WARNING"
                )
                for diagnostic in result.diagnostics:
                    log_message(diagnostic_level, diagnostic)
                for sample in result.samples:
                    raw_writer.writerow(measurement.mask_row(RAW_HEADERS, sample_raw_row(sample), api_mode))
                    add_sample_to_aggregates(
                        sample, summary_aggregates, device_aggregates
                    )
                    observation_key = (
                        profile.execution_scope or "<local>",
                        sample.operator,
                        sample.dtype,
                        sample.path_type,
                        sample.data_size,
                        sample.ranks,
                    )
                    start_observations = start_observations_by_group[
                        observation_key
                    ]
                    if sample.kernel_start_wall_us is not None:
                        start_wall_us = sample.kernel_start_wall_us
                        if sample.path_type == "hccl":
                            if sample.first_communication_start is None:
                                continue
                            start_wall_us += (
                                sample.first_communication_start
                                - sample.kernel_start
                            )
                        start_observations[
                            sample.measured_iteration
                        ][profile.node_key or "<local>"][
                            sample.device_id
                        ] = start_wall_us
                if profile.path_type == "api":
                    profile_algorithms = infer_profile_algorithms(
                        profile,
                        result.kernel_windows,
                        entry_capture.profile_sizes(profile, sizes_by_operator[profile.operator]),
                        args.warmup_iters,
                        args.iters,
                        algorithm_logs,
                        args.api_launch_mode,
                    )
                    for data_size, algorithm in profile_algorithms.items():
                        algorithm_key = (
                            profile.operator,
                            profile.dtype,
                            profile.path_type,
                            data_size,
                            args.npus,
                        )
                        algorithm_observations[algorithm_key][
                            profile.device_id
                        ] = algorithm
                write_seconds = time.monotonic() - write_started
                sample_count += len(result.samples)
                audits.append(result.audit)
                print_progress(
                    f"[{result_index}/{profile_count}] completed "
                    f"{profile.path_type} {profile.operator}/"
                    f"{profile.dtype or '<blank>'} "
                    f"profiling_level={profile.profiling_level} "
                    f"device={profile.device_id}: "
                    f"events={result.retained_event_count}/"
                    f"{result.complete_event_count} retained, "
                    f"samples={len(result.samples)}, "
                    f"status={result.audit.status}, "
                    f"load={result.load_seconds:.1f}s, "
                    f"phase={result.phase_parse_seconds:.1f}s, "
                    f"raw+aggregate={write_seconds:.3f}s, "
                    f"worker_total={result.elapsed_seconds:.1f}s"
                )
        append_csv_part(raw_path, raw_temp_path, RAW_HEADERS)
    except Exception:
        raw_temp_path.unlink(missing_ok=True)
        raise

    audits.sort(
        key=lambda audit: (
            SUPPORTED_OPERATORS.index(audit.operator),
            audit.dtype,
            0 if audit.path_type == "hccl" else 1,
            audit.device_id,
        )
    )
    device_rows = build_device_rows(device_aggregates)
    summary_algorithms = resolve_summary_algorithms(
        algorithm_observations,
        args.npus,
    )
    start_skews = build_start_skews(
        start_observations_by_group,
        args.npus,
        args.iters,
    )
    summary_rows: list[list[Any]] = []
    for operator, dtype in sorted(
        operator_dtypes,
        key=lambda key: (SUPPORTED_OPERATORS.index(key[0]), key[1]),
    ):
        summary_rows.extend(
            build_summary_rows(
                summary_aggregates,
                summary_algorithms,
                hccl_print_results,
                start_skews,
                sizes_by_operator[operator],
                operator,
                dtype,
                args.npus,
                args.iters,
                multi_node,
            )
        )

    started = time.monotonic()
    print_progress(
        f"writing CSV summaries: samples={sample_count}, output={output_path}"
    )
    write_csv_file(
        output_path / "summary.csv", summary_headers,
        (measurement.mask_row(summary_headers, row, api_mode) for row in summary_rows)
    )
    write_csv_file(
        output_path / "device_summary.csv", DEVICE_HEADERS,
        (measurement.mask_row(DEVICE_HEADERS, row, api_mode) for row in device_rows)
    )
    write_csv_file(
        output_path / "parse_audit.csv",
        AUDIT_HEADERS,
        (audit_csv_row(audit) for audit in audits),
    )
    write_inlier_statistics(output_path, root, summary_aggregates)
    print_progress(f"CSV summaries written in {time.monotonic() - started:.3f}s")
    return output_path, audits


def main(argv: Sequence[str] | None = None) -> int:
    global _RECOVERABLE_ERROR_COUNT
    _RECOVERABLE_ERROR_COUNT = 0
    try:
        args = parse_args(argv)
        output_path, audits = run_analysis(args)
    except AnalysisError as exc:
        log_message("FATAL", str(exc))
        return 2
    finally:
        close_run_log()

    failed = [audit for audit in audits if audit.status != "PASS"]
    print(f"output: {output_path}")
    print(
        f"profiles: {len(audits)}, pass: {len(audits) - len(failed)}, "
        f"fail: {len(failed)}"
    )
    return 1 if failed or _RECOVERABLE_ERROR_COUNT else 0


if __name__ == "__main__":
    raise SystemExit(main())
