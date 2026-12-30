"""适配层接口（L2）。

设计依据：Distribution/cross-repo/04-benchmark-architecture.md §3 L2。
caps() 来自各通信方式的硬约束表（Distribution/cross-repo/01-capability-matrix.md），
供编排层裁剪非法组合并生成边界用例。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from ..cases import Case
from ..collect import Measurement


@dataclass(frozen=True)
class Caps:
    path: str
    supported_ops: frozenset[str]
    supported_dtypes: frozenset[str]
    max_size_bytes: int | None = None
    min_size_bytes: int | None = None
    require_power_of_two: bool = False
    max_qp: int | None = None
    notes: tuple[str, ...] = ()

    def reject(self, case: Case) -> str | None:
        """返回拒绝原因；None 表示支持。"""
        if case.op not in self.supported_ops:
            return f"op {case.op} not supported"
        if case.dtype not in self.supported_dtypes:
            return f"dtype {case.dtype} not supported"
        if self.max_size_bytes is not None and case.size_bytes > self.max_size_bytes:
            return f"size {case.size_bytes} > max {self.max_size_bytes}"
        if self.min_size_bytes is not None and case.size_bytes < self.min_size_bytes:
            return f"size {case.size_bytes} < min {self.min_size_bytes}"
        if self.require_power_of_two and case.size_bytes & (case.size_bytes - 1):
            return f"size {case.size_bytes} is not a power of two"
        if self.max_qp is not None and case.qp_count > self.max_qp:
            return f"qp_count {case.qp_count} > max {self.max_qp}"
        return None


class Adapter(ABC):
    name: str = "base"

    @abstractmethod
    def caps(self) -> Caps: ...

    def prepare(self, run_dir: Path) -> None:
        """run 级准备（可选）。"""

    def reject(self, case: Case) -> str | None:
        """默认用 caps() 判定；适配器可覆盖以加入模式级约束。"""
        return self.caps().reject(case)

    @abstractmethod
    def measure(self, case: Case, case_dir: Path, round_index: int) -> list[Measurement]:
        """执行一个 case 的一轮测量，返回若干条 Measurement。"""

    def finalize(self) -> None:
        """run 级收尾（可选）。"""


_REGISTRY: dict[str, str] = {
    "mock": "bench.adapters.mock:MockUdmaAdapter",
    "udma_perftest": "bench.adapters.udma_perftest:UdmaPerftestAdapter",
}


def get_adapter(name: str, options: dict | None = None) -> Adapter:
    if name not in _REGISTRY:
        raise KeyError(f"unknown adapter {name!r}; available={sorted(_REGISTRY)}")
    module_name, attr = _REGISTRY[name].split(":")
    module = __import__(module_name, fromlist=[attr])
    cls = getattr(module, attr)
    return cls(options or {})