"""Mock UDMA 适配器（本地链路验证用）。

作用：在没有 Ascend 硬件的机器上验证「编排 → 适配 → 采集 → 审计 → 分析 → 报告」全链路。
实现方式：**生成与上游同格式的 CSV 与 stdout**，再复用真实适配器的解析器
（`udma_perftest.parse_udma_csv` / `detect_correctness`），从而同时验证解析逻辑。

【重要】mock 产出的数值是合成模型，**不是性能结论**；记录中 `clock_source` 标为
`mock_synthetic`，报告必须据此排除。
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from ..cases import Case
from ..collect import Measurement
from ..timing import SCOPE_E2E_PROCESS
from .base import Adapter, Caps
from .udma_perftest import (
    BW_HEADER,
    LAT_HEADER,
    UPSTREAM_WARMUP_ITERS,
    detect_correctness,
    expected_csv_name,
    parse_udma_csv,
)

CLOCK_SOURCE = "mock_synthetic"
MOCK_BW_GBPS = 20.0     # 合成模型参数（十进制 GB/s）
MOCK_BASE_SUBMIT_US = 1.8
MOCK_FIXED_COMPLETE_US = 3.0


def _jitter(case_id: str, round_index: int, salt: str) -> float:
    digest = hashlib.sha256(f"{case_id}|{round_index}|{salt}".encode()).hexdigest()
    return (int(digest[:8], 16) / 0xFFFFFFFF - 0.5) * 0.04  # ±2%


class MockUdmaAdapter(Adapter):
    name = "mock"

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})
        self.loop_count = int(self.options.get("loop_count", 40))
        self.ub_size_kib = int(self.options.get("ub_size_kib", 16))
        self.prof_pe = int(self.options.get("prof_pe", 0))

    def caps(self) -> Caps:
        return Caps(
            path="UDMA",
            supported_ops=frozenset({"put", "bi_put", "get", "bi_get"}),
            supported_dtypes=frozenset({"float", "int32"}),
            max_size_bytes=256 * 1024 * 1024,
            min_size_bytes=8,
            require_power_of_two=True,
            max_qp=56,
            notes=("mock：合成时延模型，仅用于链路验证",),
        )

    def measure(self, case: Case, case_dir: Path, round_index: int) -> list[Measurement]:
        metric = str(case.mode.get("metric", "bw"))
        batch = int(case.mode.get("batch", 0))
        out_dir = case_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        size = case.size_bytes
        blocks = case.qp_count
        payload = size * blocks
        # 合成模型：per-op 完成时延 = 固定开销 + payload / 带宽
        complete_us = MOCK_FIXED_COMPLETE_US + payload / (MOCK_BW_GBPS * 1e3)
        complete_us *= 1 + _jitter(case.case_id, round_index, "bw")
        submit_us = MOCK_BASE_SUBMIT_US * (1 + _jitter(case.case_id, round_index, "lat"))

        if metric == "bw":
            window_us = complete_us * self.loop_count
            bw_gbps = payload * self.loop_count / (window_us * 1000)
            row = [
                str(size), str(case.ranks), str(blocks), str(self.ub_size_kib),
                f"{bw_gbps:.6f}", f"{bw_gbps * 1000 / 1024:.6f}",
                f"{complete_us:.6f}", f"{complete_us:.6f}",
            ]
            header = BW_HEADER
        else:
            row = [
                str(size), str(case.ranks), str(blocks), str(self.ub_size_kib),
                f"{submit_us:.6f}", f"{submit_us * 1.1:.6f}",
                f"{submit_us * 0.4:.6f}", f"{submit_us * 1.2:.6f}",
            ]
            header = LAT_HEADER

        csv_path = out_dir / expected_csv_name(metric, case.op, case.dtype, blocks, self.prof_pe)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(",".join(header) + "\n")
            handle.write(",".join(row) + "\n")

        log_path = case_dir / f"mock_pe0_round{round_index}.log"
        log_path.write_text(
            "[INFO] mock udma_perftest start\n"
            "[INFO] [Verification] put: checking...\n"
            "[INFO] [Verification] SUCCESS\n",
            encoding="utf-8",
        )

        started = time.perf_counter()
        time.sleep(0.001)  # 模拟进程开销
        wall_us = (time.perf_counter() - started) * 1e6 + 1000.0

        measurements = parse_udma_csv(
            csv_path, case,
            metric=metric,
            batch=batch,
            loop_count=self.loop_count,
            correctness=detect_correctness([log_path.read_text(encoding="utf-8")]),
            evidence_uri=str(csv_path),
            round_index=round_index,
        )
        for m in measurements:
            m.clock_source = CLOCK_SOURCE
            m.notes = (m.notes + " | mock 合成数据，非性能结论").strip()
        measurements.append(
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
                timing_scope=SCOPE_E2E_PROCESS,
                latency_unit="process",
                latency_us=wall_us,
                payload_bytes=0,
                variant="process",
                correctness="pass",
                clock_source=CLOCK_SOURCE,
                evidence_uri=str(case_dir),
                round_index=round_index,
                inner_warmup_iters=UPSTREAM_WARMUP_ITERS,
                inner_loop_count=self.loop_count,
                notes="mock 整进程墙钟；非性能结论",
            )
        )
        return measurements