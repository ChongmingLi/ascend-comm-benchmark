"""分析层（L5）：聚合、指标、拐点与饱和点。

口径（【规范】）：
- 带宽用内点均值时延（与 hccl `data_bytes / inlier_mean * 1e-3` 一致）；
- 分位用 nearest-rank；
- 多 PE：上游 perftest 只由 prof PE 写 CSV，本层不做跨 PE 聚合；
- 拐点/饱和点为启发式（【设计建议（推理）】），必须在报告中标注定义。
"""

from __future__ import annotations

from collections import defaultdict

from .timing import SCOPE_FAMILY
from .metrics import (
    BUS_FACTOR_ASSUMED_OPS,
    algo_bandwidth_gbps,
    bus_bandwidth_gbps,
    bus_factor,
    collective_peak_gbps,
    peak_bandwidth_gbps,
    utilization_pct,
)
from .stats import summarize_latency

COLLECTIVE_OPS = frozenset(
    {"AllReduce", "ReduceScatter", "AllGather", "AllToAll", "AllToAllV",
     "AllToAllVWrite", "Shuffle", "Broadcast", "dispatch", "combine"}
)

# 饱和点容差：algbw 达到最大值 (1 - SATURATION_TOL) 的最小档位
SATURATION_TOL = 0.05
# 时延拐点：时延首次达到最小值 LATENCY_KNEE_FACTOR 倍的档位
LATENCY_KNEE_FACTOR = 2.0


def op_family(op: str) -> str:
    """把具体 op 映射到 bus_factor 表中的算子族；非集合通信一律按 P2P。"""
    return op if op in COLLECTIVE_OPS else "P2P"


def peak_mode(op: str) -> str:
    return "p2p" if op_family(op) == "P2P" else "collective_8pe"


def peak_gbps(op: str, n_pes: int) -> tuple[float, str]:
    """返回 (peak GB/s, 来源说明)。集合通信按 (n-1) x 28 折算，不用表中 8PE 的 196。"""
    if op_family(op) == "P2P":
        return peak_bandwidth_gbps("p2p"), "p2p: 单条 HCCS 链路单向 28 GB/s"
    return collective_peak_gbps(n_pes), f"collective: (n-1) x 28 GB/s, n={n_pes}"


def group_key(record: dict) -> tuple:
    return (
        record["path"], record["engine"], record["op"], record["dtype"],
        record["ranks"], record["topology"], record["qp_count"],
        record["timing_scope"], record["variant"], record["size_bytes"],
    )


def aggregate(records: list[dict], *, outer_warmup_rounds: int = 0) -> list[dict]:
    """按 (路径, 算子, dtype, ranks, qp, 口径, 变体, size) 聚合。"""
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        if int(record.get("round_index", 0)) < outer_warmup_rounds:
            continue
        buckets[group_key(record)].append(record)

    rows: list[dict] = []
    for key, group in sorted(buckets.items()):
        (path, engine, op, dtype, ranks, topology, qp, scope, variant, size) = key
        samples = [float(r["latency_us"]) for r in group]
        payload = int(group[0]["payload_bytes"])
        stats = summarize_latency(samples)
        inlier_mean = stats["inlier"]["mean"]

        row = {
            "path": path, "engine": engine, "op": op, "dtype": dtype,
            "ranks": ranks, "topology": topology, "qp_count": qp,
            "timing_scope": scope, "variant": variant, "size_bytes": size,
            "latency_unit": group[0]["latency_unit"],
            "rounds": len(group),
            "latency_min_us": stats["min"],
            "latency_median_us": stats["median"],
            "latency_p95_us": stats["p95"],
            "latency_p99_us": stats["p99"],
            "latency_inlier_mean_us": inlier_mean,
            "inlier_excluded": stats["inlier"]["excluded_count"],
            "inlier_reason": stats["inlier"]["reason"],
            "payload_bytes": payload,
            "clock_source": group[0]["clock_source"],
            "correctness": sorted({r["correctness"] for r in group}),
        }

        scope_family = SCOPE_FAMILY[scope]
        if (
            group[0]["latency_unit"] == "per_op"
            and inlier_mean
            and scope_family in ("complete", "submit")
            and payload > 0
        ):
            algo = algo_bandwidth_gbps(payload, inlier_mean)
            factor = bus_factor(op_family(op), ranks)
            factor_source = (
                "assumed:按 AllToAll 规则(表中未单列)" if op in BUS_FACTOR_ASSUMED_OPS
                else "table:timing-and-metrics-standard.md:204-213"
            )
            peak, peak_source = peak_gbps(op, ranks)
            bus = bus_bandwidth_gbps(algo, factor)
            row.update({
                "algo_bandwidth_GBps": algo,
                "bus_factor": factor,
                "bus_factor_source": factor_source,
                "bus_bandwidth_GBps": bus,
                "peak_bandwidth_GBps": peak,
                "peak_source": peak_source,
                "bandwidth_utilization_pct": utilization_pct(bus, peak),
                "ops_per_s": 1e6 / inlier_mean,
            })
        else:
            row.update({
                "algo_bandwidth_GBps": None,
                "bus_factor": None,
                "bus_factor_source": None,
                "bus_bandwidth_GBps": None,
                "peak_bandwidth_GBps": None,
                "peak_source": None,
                "bandwidth_utilization_pct": None,
                "ops_per_s": None,
            })
        rows.append(row)
    return rows


def detect_knee(points: list[dict]) -> dict:
    """规模曲线特征点（启发式）。

    - latency_knee_bytes：时延首次 >= LATENCY_KNEE_FACTOR x 最小值 的档位
    - saturation_bytes  ：algbw 首次 >= (1 - SATURATION_TOL) x 最大值 的档位
    """
    usable = [
        p for p in points
        if p.get("latency_unit") == "per_op"
        and SCOPE_FAMILY.get(p.get("timing_scope"), "") in ("complete", "submit")
    ]
    if len(usable) < 2:
        return {"latency_knee_bytes": None, "saturation_bytes": None, "note": "点数不足"}

    usable = sorted(usable, key=lambda p: p["size_bytes"])
    min_latency = min(p["latency_inlier_mean_us"] for p in usable)
    knee = next(
        (p["size_bytes"] for p in usable
         if p["latency_inlier_mean_us"] >= LATENCY_KNEE_FACTOR * min_latency),
        None,
    )
    algbws = [(p["size_bytes"], p["algo_bandwidth_GBps"]) for p in usable
              if p.get("algo_bandwidth_GBps")]
    if algbws:
        max_bw = max(bw for _, bw in algbws)
        saturation = next(
            (size for size, bw in algbws if bw >= (1 - SATURATION_TOL) * max_bw),
            None,
        )
    else:
        saturation = None
    return {
        "latency_knee_bytes": knee,
        "saturation_bytes": saturation,
        "max_algo_bandwidth_GBps": max((bw for _, bw in algbws), default=None),
        "definitions": {
            "latency_knee": f"时延首次 >= {LATENCY_KNEE_FACTOR}x 最小值",
            "saturation": f"algbw 首次 >= {(1 - SATURATION_TOL):.0%} 最大值",
            "status": "启发式【设计建议（推理）】，需人工确认",
        },
    }