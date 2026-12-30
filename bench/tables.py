"""报告表格打印（便于人工分析与结论撰写）。"""

from __future__ import annotations

import csv
from pathlib import Path


def _rows(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "report.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _f(value, digits=2):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def collective_table(run_dir: Path) -> str:
    rows = [r for r in _rows(run_dir) if r["timing_scope"] == "complete_collective"]
    rows.sort(key=lambda r: (r["path"], r["op"], r["dtype"], int(r["size_bytes"])))
    lines = ["path,op,dtype,ranks,size,lat_us,algbw_GBps,bus_factor,busbw_GBps,peak_GBps,util_pct"]
    for r in rows:
        lines.append(",".join([
            r["path"], r["op"], r["dtype"], r["ranks"], r["size_bytes"],
            _f(r["latency_inlier_mean_us"], 3), _f(r["algo_bandwidth_GBps"], 3),
            _f(r["bus_factor"], 4), _f(r["bus_bandwidth_GBps"], 3),
            _f(r["peak_bandwidth_GBps"], 1), _f(r["bandwidth_utilization_pct"], 2),
        ]))
    return "\n".join(lines)


def startup_table(run_dir: Path) -> str:
    rows = [r for r in _rows(run_dir) if r["timing_scope"] == "startup_segment"]
    rows.sort(key=lambda r: (r["op"], int(r["size_bytes"]), r["variant"]))
    lines = ["op,dtype,ranks,size,variant,segment_us"]
    for r in rows:
        lines.append(",".join([
            r["op"], r["dtype"], r["ranks"], r["size_bytes"], r["variant"],
            _f(r["latency_inlier_mean_us"], 3),
        ]))
    return "\n".join(lines)


def startup_summary(run_dir: Path) -> str:
    """按 (op, variant) 汇总分段时延的最小/最大/均值，用于启动开销结论。"""
    rows = [r for r in _rows(run_dir) if r["timing_scope"] == "startup_segment"]
    buckets: dict[tuple, list[float]] = {}
    for r in rows:
        key = (r["op"], r["variant"])
        buckets.setdefault(key, []).append(float(r["latency_inlier_mean_us"]))
    lines = ["op,variant,points,min_us,max_us,mean_us"]
    for (op, variant), values in sorted(buckets.items()):
        lines.append(",".join([
            op, variant, str(len(values)),
            _f(min(values), 3), _f(max(values), 3),
            _f(sum(values) / len(values), 3),
        ]))
    return "\n".join(lines)

def compact_summary(run_dir: Path) -> str:
    """每个 (path, op) 一行：关键规模的时延与最大规模带宽 + 拐点/饱和点。"""
    import json

    rows = [r for r in _rows(run_dir) if r["timing_scope"] == "complete_collective"]
    summary_path = Path(run_dir) / "summary.json"
    curves = []
    if summary_path.exists():
        curves = json.loads(summary_path.read_text(encoding="utf-8")).get("curves", [])
    knee_by_key = {
        (c["path"], c["op"], c["timing_scope"], c["variant"]): c
        for c in curves
    }

    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["path"], r["op"], r["dtype"], r["timing_scope"], r["variant"]), []).append(r)

    lines = ["path,op,dtype,scope,variant,size_min,lat_min_us,size_max,lat_max_us,"
             "algbw_max_GBps,busbw_max_GBps,util_max_pct,knee_bytes,saturation_bytes"]
    for key, items in sorted(groups.items()):
        items.sort(key=lambda r: int(r["size_bytes"]))
        first, last = items[0], items[-1]
        curve = knee_by_key.get((key[0], key[1], key[3], key[4]), {})
        lines.append(",".join([
            key[0], key[1], key[2], key[3], key[4],
            first["size_bytes"], _f(first["latency_inlier_mean_us"], 3),
            last["size_bytes"], _f(last["latency_inlier_mean_us"], 3),
            _f(last["algo_bandwidth_GBps"], 3),
            _f(last["bus_bandwidth_GBps"], 3),
            _f(last["bandwidth_utilization_pct"], 2),
            str(curve.get("latency_knee_bytes")),
            str(curve.get("saturation_bytes")),
        ]))
    return "\n".join(lines)


def compare_paths(run_dir: Path, base: str = "HCCL", sizes: set[int] | None = None) -> str:
    """同一 (op, dtype, size) 下，API 路径与基线路径的时延/带宽对比。"""
    rows = [r for r in _rows(run_dir) if r["timing_scope"] == "complete_collective"]
    index: dict[tuple, dict] = {}
    for r in rows:
        index[(r["path"], r["op"], r["dtype"], int(r["size_bytes"]))] = r

    paths = sorted({r["path"] for r in rows})
    others = [p for p in paths if p != base]
    lines = ["op,dtype,size,base_path,base_lat_us,other_path,other_lat_us,"
             "lat_ratio_other_over_base,base_algbw,other_algbw"]
    for (path, op, dtype, size), row in sorted(index.items()):
        if path != base:
            continue
        if sizes and size not in sizes:
            continue
        for other in others:
            counterpart = index.get((other, op, dtype, size))
            if not counterpart:
                continue
            base_lat = float(row["latency_inlier_mean_us"])
            other_lat = float(counterpart["latency_inlier_mean_us"])
            lines.append(",".join([
                op, dtype, str(size), base, _f(base_lat, 3), other, _f(other_lat, 3),
                _f(other_lat / base_lat, 3) if base_lat else "-",
                _f(row["algo_bandwidth_GBps"], 3),
                _f(counterpart["algo_bandwidth_GBps"], 3),
            ]))
    return "\n".join(lines)