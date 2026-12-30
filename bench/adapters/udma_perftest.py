"""UDMA perftest 适配器（外部进程，L2）。

本适配器**不写 device 代码**：直接驱动 shmem 仓已有的 `udma_perftest`，
把它的 CSV/stdout 归一化为本项目的 Measurement。

【事实】依据（shmem 仓，commit 见 Distribution/01-repo-baseline.md）：
- examples/shmem_perftest/udma_perftest/README.md:64-84    命令行参数与默认值
- examples/shmem_perftest/udma_perftest/README.md:92-102   bw/lat 计时窗口与带宽公式
- examples/shmem_perftest/udma_perftest/README.md:202-219  CSV 列定义
- examples/shmem_perftest/udma_perftest/run.sh:18-20       EXEC_BIN 与 LD_LIBRARY_PATH
- examples/shmem_perftest/udma_perftest/run.sh:275-292     每个 NPU 拉起一个进程（--pe-id idx）
- examples/shmem_perftest/udma_perftest/main.cpp:638-639   prof_pe 来自 SHMEM_CYCLE_PROF_PE
- examples/shmem_perftest/udma_perftest/main.cpp:641-670   CSV 表头、文件名；仅 prof PE 写 CSV
- examples/utils/utils.h:173-222                           write_csv 会创建目录
- examples/utils/perftest_common_types.h:15                PERFTEST_WARMUP_ITERS = 100（不可配）

【待上板验证】本适配器的命令构造与解析均按上述源码实现，但尚未在 Ascend 950 + CANN 9.1.0
环境实测；本地仅通过 mock 适配器（复用同一解析器）验证链路。
"""

from __future__ import annotations

import csv
import os
import subprocess
import time
from pathlib import Path

from ..cases import Case
from ..collect import Measurement
from ..sweep import size_to_exponent
from ..timing import (
    SCOPE_COMPLETE_ASYNC,
    SCOPE_COMPLETE_BATCHED,
    SCOPE_COMPLETE_SYNC,
    SCOPE_E2E_PROCESS,
    SCOPE_SUBMIT,
)
from .base import Adapter, Caps

# 上游固定 warmup 次数（不可通过 CLI 配置）
UPSTREAM_WARMUP_ITERS = 100
UPSTREAM_WARMUP_SOURCE = "shmem/examples/utils/perftest_common_types.h:15"

# 上游 CSV 表头（main.cpp:641-649）
BW_HEADER = [
    "DataSize/B", "Npus", "Blocks", "UBsize/KiB",
    "Bandwidth/GB/s(1000)", "Bandwidth/GiB/s(1024)",
    "CoreMaxTime/us", "SingleCoreTime/us",
]
LAT_HEADER = [
    "DataSize/B", "Npus", "Blocks", "UBsize/KiB",
    "PlainLat/us", "QpLat/us", "DeferLat/us", "SubmitLat/us",
]
LAT_VARIANTS = {
    "PlainLat/us": "plain",
    "QpLat/us": "qp",
    "DeferLat/us": "defer",
    "SubmitLat/us": "submit",
}

CLOCK_SOURCE = "upstream_device_cycle(shmem perftest built-in prof)"

SUPPORTED_OPS = frozenset(
    {"put", "bi_put", "get", "bi_get", "put_signal", "put_value", "put_reduce"}
)
DTYPE_BYTES = {
    "float": 4, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "uint8": 1, "uint16": 2, "uint32": 4, "uint64": 8, "char": 1,
}

SUPPORTED_DTYPES = frozenset(
    {"float", "int8", "int16", "int32", "int64",
     "uint8", "uint16", "uint32", "uint64", "char"}
)


def expected_csv_name(metric: str, op: str, dtype: str, qp_count: int, prof_pe: int) -> str:
    suffix = f"_qp{qp_count}" if qp_count > 1 else ""
    return f"udma_{metric}_{op}_{dtype}{suffix}_{prof_pe}.csv"


def build_argv(
    binary: str,
    case: Case,
    *,
    pe_id: int,
    ipport: str,
    gnpus: int,
    first_pe: int,
    first_npu: int,
    loop_count: int,
    ub_size_kib: int,
    metric: str,
    batch: int,
    shared_jetty: int,
) -> list[str]:
    """按 run.sh:280-284 的参数形态构造命令行（-e 语义：单 QP 数据量幂数）。"""
    exponent = size_to_exponent(case.size_bytes)
    return [
        binary,
        "--pes", str(case.ranks),
        "--pe-id", str(pe_id),
        "--ipport", ipport,
        "--gnpus", str(gnpus),
        "--fpe", str(first_pe),
        "--fnpu", str(first_npu),
        "-t", case.op,
        "-d", case.dtype,
        "--exponent-range", str(exponent), str(exponent),
        "--loop-count", str(loop_count),
        "--ub-size", str(ub_size_kib),
        "--metric", metric,
        "--batch", str(batch),
        "--block-size", str(case.qp_count),
        "--shared-jetty", str(shared_jetty),
    ]


def _to_float(cell: str) -> float | None:
    cell = (cell or "").strip()
    if cell in ("", "-", "N/A", "nan"):
        return None
    try:
        return float(cell)
    except ValueError:
        return None


def parse_udma_csv(
    csv_path: Path,
    case: Case,
    *,
    metric: str,
    batch: int,
    loop_count: int,
    correctness: str,
    evidence_uri: str,
    round_index: int,
) -> list[Measurement]:
    """把上游 CSV 归一化为 Measurement 列表。"""
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return []
    header = [h.strip() for h in rows[0]]
    out: list[Measurement] = []

    for raw in rows[1:]:
        if not raw or not any(cell.strip() for cell in raw):
            continue
        row = dict(zip(header, raw))
        size = int(float(row.get("DataSize/B", "0") or 0))
        blocks = int(float(row.get("Blocks", "1") or 1))
        payload = size * blocks  # UDMA：多 QP 总流量 = DataSize x Blocks

        if metric == "bw":
            core_max = _to_float(row.get("CoreMaxTime/us", ""))
            if core_max is None:
                continue
            scope = (
                SCOPE_COMPLETE_ASYNC if batch == 0
                else SCOPE_COMPLETE_SYNC if batch == 1
                else SCOPE_COMPLETE_BATCHED
            )
            upstream_bw = _to_float(row.get("Bandwidth/GB/s(1000)", ""))
            out.append(
                Measurement(
                    case_id=case.case_id,
                    path=case.path,
                    engine="UDMA",
                    op=case.op,
                    dtype=case.dtype,
                    size_bytes=size,
                    ranks=case.ranks,
                    topology=case.topology,
                    qp_count=blocks,
                    timing_scope=scope,
                    latency_unit="per_op",
                    latency_us=core_max,
                    payload_bytes=payload,
                    variant=f"bw_batch{batch}",
                    correctness=correctness,
                    clock_source=CLOCK_SOURCE,
                    evidence_uri=evidence_uri,
                    round_index=round_index,
                    inner_warmup_iters=UPSTREAM_WARMUP_ITERS,
                    inner_loop_count=loop_count,
                    notes=(
                        "latency=CoreMaxTime/us=window_us/loop_count；"
                        f"inner warmup 固定 {UPSTREAM_WARMUP_ITERS}（{UPSTREAM_WARMUP_SOURCE}）"
                    ),
                    extra={
                        "upstream_bandwidth_GBps": upstream_bw,
                        "ub_size_kib": _to_float(row.get("UBsize/KiB", "")),
                        "npus": _to_float(row.get("Npus", "")),
                        "clock_frequency_known": False,
                    },
                )
            )
        elif metric == "lat":
            for column, variant in LAT_VARIANTS.items():
                value = _to_float(row.get(column, ""))
                if value is None:
                    continue
                out.append(
                    Measurement(
                        case_id=case.case_id,
                        path=case.path,
                        engine="UDMA",
                        op=case.op,
                        dtype=case.dtype,
                        size_bytes=size,
                        ranks=case.ranks,
                        topology=case.topology,
                        qp_count=blocks,
                        timing_scope=SCOPE_SUBMIT,
                        latency_unit="per_op",
                        latency_us=value,
                        payload_bytes=payload,
                        variant=variant,
                        correctness=correctness,
                        clock_source=CLOCK_SOURCE,
                        evidence_uri=evidence_uri,
                        round_index=round_index,
                        inner_warmup_iters=UPSTREAM_WARMUP_ITERS,
                        inner_loop_count=loop_count,
                        notes="接口下发时延，quiet 在窗口外（README.md:115-119）",
                        extra={
                            "ub_size_kib": _to_float(row.get("UBsize/KiB", "")),
                            "npus": _to_float(row.get("Npus", "")),
                            "clock_frequency_known": False,
                        },
                    )
                )
        else:
            raise ValueError(f"unknown metric {metric!r}")
    return out


def detect_correctness(stdout_texts: list[str]) -> str:
    """从 stdout 判定校验结果；未出现校验行则 unknown（不臆造）。"""
    joined = "\n".join(stdout_texts)
    if "[Verification] FAILED" in joined or "ERROR" in joined:
        return "fail"
    if "[Verification] SUCCESS" in joined:
        return "pass"
    return "unknown"


class UdmaPerftestAdapter(Adapter):
    """驱动 shmem `udma_perftest` 的外部进程适配器。"""

    name = "udma_perftest"

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})
        self.project_root = Path(self.options.get("project_root", ""))
        self.binary = str(
            self.options.get("binary")
            or (self.project_root / "build" / "bin" / "udma_perftest")
        )
        self.ipport = self.options.get("ipport", "tcp://127.0.0.1:8768")
        self.gnpus = int(self.options.get("gnpus", 2))
        self.first_npu = int(self.options.get("first_npu", 0))
        self.first_pe = int(self.options.get("first_pe", 0))
        self.prof_pe = int(self.options.get("prof_pe", 0))
        self.loop_count = int(self.options.get("loop_count", 40))
        self.ub_size_kib = int(self.options.get("ub_size_kib", 16))
        self.shared_jetty = int(self.options.get("shared_jetty", 0))
        self.timeout_s = int(self.options.get("timeout_s", 1800))

    def caps(self) -> Caps:
        return Caps(
            path="UDMA",
            supported_ops=SUPPORTED_OPS,
            supported_dtypes=SUPPORTED_DTYPES,
            max_size_bytes=256 * 1024 * 1024,   # 单次 256 MiB（README.md:197）
            min_size_bytes=8,                    # -e 最小 3 → 8 B
            require_power_of_two=True,           # 只接受 2^e
            max_qp=56,                           # -b 范围 [1,56]（run.sh:244）
            notes=(
                "仅 Ascend 950PR&950DT + CANN >= 9.1.0（README.md:33）",
                "不支持 D2H / HOST_SIDE(DRAM)，仅 HBM（README.md:88,240）",
                "lat 模式仅支持 put/put_value/put_reduce 且单 QP（run.sh:199-202,253-256）",
                "put_signal/put_value/put_reduce 仅单 QP（run.sh:248-252）",
            ),
        )

    def reject(self, case: Case) -> str | None:
        """caps() + 上游 run.sh 的模式级约束（【事实】，行号见注释）。"""
        caps = self.caps()
        if case.op == "put_value":
            # put_value 固定传 sizeof(T)，忽略 -e（README.md:72），
            # 因此豁免 caps 的 min/max size 与 2^k 约束，但仍需 dtype/QP 合法。
            if case.dtype == "char":
                return "put_value 不支持 char（run.sh:189-192）"
            if case.dtype not in caps.supported_dtypes:
                return f"dtype {case.dtype} not supported"
            if case.qp_count != 1:
                return "put_signal/put_value/put_reduce 仅单 QP（run.sh:248-252）"
            if case.size_bytes != DTYPE_BYTES.get(case.dtype):
                return "put_value 固定为 sizeof(T)，忽略 -e（README.md:72）"
            metric = str(case.mode.get("metric", "bw"))
            if metric == "lat" and int(case.mode.get("batch", 0)):
                return "lat 模式下 batch 仅对 put 生效（run.sh:222）"
            return None

        reason = caps.reject(case)
        if reason:
            return reason
        metric = str(case.mode.get("metric", "bw"))
        batch = int(case.mode.get("batch", 0))
        if metric == "lat":
            if case.op not in ("put", "put_value", "put_reduce"):
                return "metric lat 仅支持 put/put_value/put_reduce（run.sh:199-202）"
            if case.qp_count != 1:
                return "metric lat 不支持多 QP（run.sh:253-256）"
            if batch and case.op != "put":
                return "lat 模式下 batch 仅对 put 生效（run.sh:222）"
        if case.op in ("put_signal", "put_value", "put_reduce") and case.qp_count != 1:
            return "put_signal/put_value/put_reduce 仅单 QP（run.sh:248-252）"
        if case.op == "put_reduce" and case.dtype not in ("float", "int8", "int16", "int32", "uint32"):
            return "put_reduce 仅支持 float/int8/int16/int32/uint32（run.sh:171-188）"
        return None

    def _env(self) -> dict:
        env = dict(os.environ)
        lib_paths = []
        if self.project_root:
            lib_paths.append(str(self.project_root / "build" / "lib"))
        ascend_home = self.options.get("ascend_home") or env.get("ASCEND_HOME_PATH")
        if ascend_home:
            lib_paths.append(str(Path(ascend_home) / "lib64"))
        if env.get("LD_LIBRARY_PATH"):
            lib_paths.append(env["LD_LIBRARY_PATH"])
        if lib_paths:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_paths)
        env["SHMEM_CYCLE_PROF_PE"] = str(self.prof_pe)
        env.update(self.options.get("env") or {})
        return env

    def measure(self, case: Case, case_dir: Path, round_index: int) -> list[Measurement]:
        metric = str(case.mode.get("metric", "bw"))
        batch = int(case.mode.get("batch", 0))
        case_dir.mkdir(parents=True, exist_ok=True)
        env = self._env()
        procs = []
        stdout_texts: list[str] = []
        started = time.perf_counter()
        try:
            for pe_id in range(self.gnpus):
                argv = build_argv(
                    self.binary, case,
                    pe_id=pe_id,
                    ipport=self.ipport,
                    gnpus=self.gnpus,
                    first_pe=self.first_pe,
                    first_npu=self.first_npu,
                    loop_count=self.loop_count,
                    ub_size_kib=self.ub_size_kib,
                    metric=metric,
                    batch=batch,
                    shared_jetty=self.shared_jetty,
                )
                log_path = case_dir / f"pe{pe_id}_round{round_index}.log"
                handle = log_path.open("w", encoding="utf-8")
                procs.append(
                    (subprocess.Popen(argv, cwd=str(case_dir), env=env,
                                      stdout=handle, stderr=subprocess.STDOUT),
                     handle, log_path)
                )
            for proc, handle, _ in procs:
                proc.wait(timeout=self.timeout_s)
        finally:
            for proc, handle, _ in procs:
                if proc.poll() is None:
                    proc.kill()
                handle.close()
            for _, _, log_path in procs:
                try:
                    stdout_texts.append(log_path.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    pass
        wall_us = (time.perf_counter() - started) * 1e6

        correctness = detect_correctness(stdout_texts)
        csv_name = expected_csv_name(metric, case.op, case.dtype, case.qp_count, self.prof_pe)
        csv_path = case_dir / "output" / csv_name
        if not csv_path.exists():
            candidates = sorted((case_dir / "output").glob(f"udma_{metric}_{case.op}_{case.dtype}*.csv")) \
                if (case_dir / "output").exists() else []
            if not candidates:
                raise FileNotFoundError(
                    f"perftest CSV not found: {csv_path} (correctness={correctness})"
                )
            csv_path = candidates[0]

        measurements = parse_udma_csv(
            csv_path, case,
            metric=metric,
            batch=batch,
            loop_count=self.loop_count,
            correctness=correctness,
            evidence_uri=str(csv_path),
            round_index=round_index,
        )
        # 第三口径：整进程墙钟（含 init/建链/warmup/全部数据点）
        measurements.append(
            Measurement(
                case_id=case.case_id,
                path=case.path,
                engine="UDMA",
                op=case.op,
                dtype=case.dtype,
                size_bytes=case.size_bytes,
                ranks=case.ranks,
                topology=case.topology,
                qp_count=case.qp_count,
                timing_scope=SCOPE_E2E_PROCESS,
                latency_unit="process",
                latency_us=wall_us,
                payload_bytes=0,
                variant="process",
                correctness=correctness,
                clock_source="host_monotonic(perf_counter)",
                evidence_uri=str(case_dir),
                round_index=round_index,
                inner_warmup_iters=UPSTREAM_WARMUP_ITERS,
                inner_loop_count=self.loop_count,
                notes="整进程墙钟；含初始化/建链/warmup/全部数据点，不可与 per-op 口径横比",
            )
        )
        return measurements