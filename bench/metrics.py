"""指标定义（L5）。

公式与表来源（【事实】，唯一标准）：
- shmem/.agents/skills/shmem-ops-performance-eval/references/timing-and-metrics-standard.md
  §4.1 logical_payload_bytes（:173-182）
  §4.2 algo_bandwidth（:184-194）
  §4.3 bus_factor 唯一表（:196-215）
  §4.4 bandwidth_utilization + peak 决策表（:217-232）
"""

from __future__ import annotations

BUS_FACTOR_SOURCE = (
    "shmem/.agents/skills/shmem-ops-performance-eval/references/"
    "timing-and-metrics-standard.md:196-215"
)
PEAK_SOURCE = (
    "shmem/.agents/skills/shmem-ops-performance-eval/references/"
    "timing-and-metrics-standard.md:217-232"
)

# peak 决策表（GB/s）
PEAK_GBPS = {
    "p2p": 28.0,                # 单条 HCCS 链路单向
    "collective_8pe": 196.0,    # 8PE full-mesh 聚合 = 7 x 28
    "dispatch_combine": 28.0,   # 稀疏路由，按 P2P 口径
}

# bus_factor 唯一表
_APPROX = "(近似，均匀路由假设；路由不均匀时按实际远端搬运量推导)"

BUS_FACTOR_ASSUMED_OPS = frozenset({"AllToAllV", "AllToAllVWrite"})


def bus_factor(op: str, n_pes: int) -> float:
    """按算子与 PE 数返回 bus_factor；未知算子抛错（禁止自行定义）。"""
    if n_pes <= 0:
        raise ValueError("n_pes must be positive")
    if op == "AllReduce":
        return 2 * (n_pes - 1) / n_pes
    if op in ("ReduceScatter", "AllGather", "AllToAll", "Shuffle", "dispatch", "combine"):
        return (n_pes - 1) / n_pes
    if op in ("AllToAllV", "AllToAllVWrite"):
        # 唯一表未单列 AllToAllV；本项目按 AllToAll 规则处理（【推理/假设】，需在报告标注）
        return (n_pes - 1) / n_pes
    if op in ("Broadcast", "P2P"):
        return 1.0
    raise KeyError(f"bus_factor undefined for op={op!r}; see {BUS_FACTOR_SOURCE}")


HCCS_LINK_GBPS = 28.0


def collective_peak_gbps(n_pes: int) -> float:
    """集合通信聚合峰值 = (n_pes - 1) x 单链路 28 GB/s。

    依据 timing-and-metrics-standard.md:228（8PE = 196 = 7 x 28）按 PE 数线性外推；
    非 8PE 时不得直接使用表中 196 GB/s。
    """
    if n_pes < 2:
        raise ValueError("collective peak requires n_pes >= 2")
    return (n_pes - 1) * HCCS_LINK_GBPS


def peak_bandwidth_gbps(mode: str) -> float:
    if mode not in PEAK_GBPS:
        raise KeyError(f"unknown peak mode {mode!r}; see {PEAK_SOURCE}")
    return PEAK_GBPS[mode]


def algo_bandwidth_gbps(payload_bytes: int, latency_us: float) -> float:
    """algo_bandwidth_GBps = logical_payload_bytes / latency_s / 1e9。"""
    if latency_us <= 0:
        raise ValueError("latency must be positive")
    return payload_bytes / (latency_us * 1e-6) / 1e9


def bus_bandwidth_gbps(algo_gbps: float, factor: float) -> float:
    return algo_gbps * factor


def utilization_pct(bus_gbps: float, peak_gbps: float) -> float:
    if peak_gbps <= 0:
        raise ValueError("peak must be positive")
    return bus_gbps / peak_gbps * 100


def ops_per_s(ops: int, latency_us: float) -> float:
    if latency_us <= 0:
        raise ValueError("latency must be positive")
    return ops / (latency_us * 1e-6)


def logical_payload_bytes(
    op: str,
    *,
    n_pes: int = 1,
    shard_elems: int = 0,
    dtype_size: int = 0,
    local_tokens: int = 0,
    hidden: int = 0,
    p2p_bytes: int = 0,
) -> int:
    """按 §4.1 口径计算单 PE 语义数据量；口径必须在输出中标注。"""
    if op in ("AllToAll", "ReduceScatter"):
        return n_pes * shard_elems * dtype_size
    if op in ("dispatch", "combine"):
        return local_tokens * hidden * 2  # sizeof(half)
    if op == "P2P":
        return p2p_bytes
    if op in ("AllGather", "AllReduce", "Broadcast"):
        # 集合通信单 PE 输入量；AllReduce/AllGather 的口径需在报告中标注
        return n_pes * shard_elems * dtype_size
    raise KeyError(f"payload definition undefined for op={op!r}")