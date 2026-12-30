"""hccl_api_test 上板结果摄取（把上游 benchmark 产物归一化为本项目记录）。

上游产物结构（【事实】，远程 /home/benchmark/hccl_api_test/benchmark_*/）：
- run_metadata.json：launcher / engine / mode / ranks / min_bytes / max_bytes / step_factor / sync ...
- analysis/summary.csv（合并解析结果）或调用目录下的 benchmark_<时间戳>.csv（BOM + 中文表头）
- analysis/{api,summary_initial.csv,run_overview.json,measurement_mode.json}、report/、retries/、benchmark.log

CSV 列（【事实】，取自远程 benchmark_20261224_203609.csv 表头）：
算子类型,数据类型,数据量,卡数,
hccl通信耗时(us),hccl通信带宽(GB/s),hccl首通信任务启动偏差p95(us),hccl首通信任务启动偏差max(us),
api头开销(us),api展开耗时(us),api通信耗时(us),api通信带宽(GB/s),api尾开销(us),api kernel耗时(us),
api kernel启动偏差p95(us),api kernel启动偏差max(us),api算法...

口径映射：
- api通信耗时 / hccl通信耗时  -> timing_scope=complete_collective
- api头开销/展开/尾开销/kernel -> timing_scope=startup_segment（各段一个 variant）
- 启动偏差 p95/max            -> 放入 extra（离散度指标，不是时延口径）

【重要】上游 CSV 已是聚合结果（上游自行应用 median_5x_min5_v1），因此本层每组只有 1 个样本，
记录中 stats_policy 标注为 upstream:median_5x_min5_v1，避免误认为本层重新统计。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .audit import audit_records, audit_summary
from .collect import Manifest, Measurement, RecordWriter
from .provenance import collect_provenance
from .report import write_report
from .timing import SCOPE_COMPLETE_COLLECTIVE, SCOPE_STARTUP_SEGMENT

COL_OP = "算子类型"
COL_DTYPE = "数据类型"
COL_SIZE = "数据量"
COL_RANKS = "卡数"

COL_API_COMM = "api通信耗时(us)"
COL_API_BW = "api通信带宽(GB/s)"
COL_API_HEAD = "api头开销(us)"
COL_API_EXPAND = "api展开耗时(us)"
COL_API_TAIL = "api尾开销(us)"
COL_API_KERNEL = "api kernel耗时(us)"
COL_API_SKEW_P95 = "api kernel启动偏差p95(us)"
COL_API_SKEW_MAX = "api kernel启动偏差max(us)"

COL_HCCL_COMM = "hccl通信耗时(us)"
COL_HCCL_BW = "hccl通信带宽(GB/s)"
COL_HCCL_SKEW_P95 = "hccl首通信任务启动偏差p95(us)"
COL_HCCL_SKEW_MAX = "hccl首通信任务启动偏差max(us)"

SEGMENTS = {
    COL_API_HEAD: "api_head",
    COL_API_EXPAND: "api_expand",
    COL_API_TAIL: "api_tail",
    COL_API_KERNEL: "api_kernel",
}

UPSTREAM_STATS_POLICY = "upstream:median_5x_min5_v1"


def _num(value):
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", "-", "N/A", "nan"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def read_csv_rows(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def find_summary_csv(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    candidates = [
        run_dir / "analysis" / "summary.csv",
        run_dir / f"{run_dir.name}.csv",
        *sorted(run_dir.glob("*.csv")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no summary CSV under {run_dir}")


def to_measurements(
    rows: list[dict],
    *,
    engine: str,
    path_label: str,
    evidence_uri: str,
    round_index: int = 0,
) -> list[Measurement]:
    out: list[Measurement] = []
    for row in rows:
        op = (row.get(COL_OP) or "").strip()
        dtype = (row.get(COL_DTYPE) or "").strip()
        size = _num(row.get(COL_SIZE))
        ranks = _num(row.get(COL_RANKS))
        if not op or size is None or ranks is None:
            continue
        size = int(size)
        ranks = int(ranks)
        case_id = f"{path_label}-{op}-{dtype}-r{ranks}-s{size}"

        api_comm = _num(row.get(COL_API_COMM))
        if api_comm is not None:
            out.append(
                Measurement(
                    case_id=case_id, path=path_label, engine=engine, op=op, dtype=dtype,
                    size_bytes=size, ranks=ranks, topology="collective",
                    qp_count=1, timing_scope=SCOPE_COMPLETE_COLLECTIVE,
                    latency_unit="per_op", latency_us=api_comm, payload_bytes=size,
                    variant="api_comm", correctness="pass",
                    clock_source="upstream_profiling(us)",
                    evidence_uri=evidence_uri, round_index=round_index,
                    notes="上游聚合值；带宽口径为上游 data_bytes（AllGather 取输出、其余取输入）",
                    extra={
                        "upstream_bandwidth_GBps": _num(row.get(COL_API_BW)),
                        "api_kernel_skew_p95_us": _num(row.get(COL_API_SKEW_P95)),
                        "api_kernel_skew_max_us": _num(row.get(COL_API_SKEW_MAX)),
                        "upstream_aggregated": True,
                        "upstream_algorithm": (row.get("api算法") or "").strip() or None,
                    },
                )
            )

        for column, variant in SEGMENTS.items():
            value = _num(row.get(column))
            if value is None:
                continue
            out.append(
                Measurement(
                    case_id=case_id, path=path_label, engine=engine, op=op, dtype=dtype,
                    size_bytes=size, ranks=ranks, topology="collective",
                    qp_count=1, timing_scope=SCOPE_STARTUP_SEGMENT,
                    latency_unit="per_op", latency_us=value, payload_bytes=0,
                    variant=variant, correctness="pass",
                    clock_source="upstream_profiling(us)",
                    evidence_uri=evidence_uri, round_index=round_index,
                    notes="启动/框架开销分段，非端到端时延",
                    extra={"upstream_aggregated": True},
                )
            )

        hccl_comm = _num(row.get(COL_HCCL_COMM))
        if hccl_comm is not None:
            out.append(
                Measurement(
                    case_id=f"HCCL-{op}-{dtype}-r{ranks}-s{size}",
                    path="HCCL", engine="HCCL", op=op, dtype=dtype,
                    size_bytes=size, ranks=ranks, topology="collective",
                    qp_count=1, timing_scope=SCOPE_COMPLETE_COLLECTIVE,
                    latency_unit="per_op", latency_us=hccl_comm, payload_bytes=size,
                    variant="hccl_comm", correctness="pass",
                    clock_source="upstream_profiling(us)",
                    evidence_uri=evidence_uri, round_index=round_index,
                    notes="HCCL 基线；上游聚合值",
                    extra={
                        "upstream_bandwidth_GBps": _num(row.get(COL_HCCL_BW)),
                        "hccl_skew_p95_us": _num(row.get(COL_HCCL_SKEW_P95)),
                        "hccl_skew_max_us": _num(row.get(COL_HCCL_SKEW_MAX)),
                        "upstream_aggregated": True,
                    },
                )
            )
    return out


def ingest(
    run_dir: Path,
    out_dir: Path,
    *,
    run_id: str | None = None,
    engine: str | None = None,
    path_label: str | None = None,
) -> dict:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    meta_path = run_dir / "run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    engine = engine or meta.get("engine") or "unknown_engine"
    path_label = path_label or f"MC2-{engine}"
    run_id = run_id or f"ingest-{run_dir.name}"

    csv_path = find_summary_csv(run_dir)
    rows = read_csv_rows(csv_path)
    measurements = to_measurements(
        rows, engine=engine, path_label=path_label, evidence_uri=str(csv_path)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    if records_path.exists():
        records_path.unlink()
    records = []
    with RecordWriter(records_path) as writer:
        for measurement in measurements:
            record = measurement.to_record(run_id)
            record["stats_policy"] = UPSTREAM_STATS_POLICY
            writer.write(record)
            records.append(record)

    provenance = collect_provenance()
    provenance["upstream_run_metadata"] = meta
    provenance["upstream_csv"] = str(csv_path)

    manifest = Manifest(
        run_id=run_id,
        created_at=provenance["created_at"],
        config={"source": "hccl_api_test", "run_dir": str(run_dir), "engine": engine},
        provenance=provenance,
        policies={
            "stats_policy": UPSTREAM_STATS_POLICY,
            "percentile_policy": "not_recomputed_upstream_aggregated",
            "note": "上游 CSV 已聚合；本层不重新统计分位",
        },
        planned_cases=sorted({r["case_id"] for r in records}),
        case_status={},
        notes=[
            f"摄取自上游 run：{run_dir}",
            f"上游 engine={engine}，path_label={path_label}",
        ],
    )
    manifest.write(out_dir / "manifest.json")

    violations = audit_records(records, manifest.planned_cases, {})
    (out_dir / "audit.json").write_text(
        json.dumps({"violations": violations, "summary": audit_summary(records)},
                   ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary = write_report(out_dir, manifest, records)
    summary["violations"] = violations
    return summary